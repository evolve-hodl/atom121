"""New construction model: learns from image pairs in which people marked changes (OSCD).

It is based on the land cover model. It sees both images and compares its internal features instead of individual colours.
So that it does not mistake seasons for construction, it also learns from image pairs of the same place within a single year (target: nothing built).

  new_construction_training.py cross    choose settings, only with the 12 training cities (3 groups in turn)
  new_construction_training.py final    train with all 12 cities, then measure ONCE on the 9 test cities
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

W = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(W / "training"))
import evaluate  # noqa: E402
from land_cover_training import DEVICE, STOP, WC, new_net, scale_reflectance, random_tweak  # noqa: E402


class NewConstruction(nn.Module):
    """Shared network for both images, small head for the comparison."""

    def __init__(self):
        super().__init__()
        self.net = new_net(None)
        self.head = nn.Sequential(nn.Conv2d(96 + 12, 48, 3, padding=1), nn.GroupNorm(8, 48), nn.ReLU(), nn.Dropout2d(0.1), nn.Conv2d(48, 1, 1))

    def features_of(self, x):
        f = self.net.decoder(self.net.encoder(x))
        return f, self.net.segmentation_head(f)

    def forward(self, a, b):
        (fa, la), (fb, lb) = self.features_of(a), self.features_of(b)
        return self.head(torch.cat([(fa - fb).abs(), fa, fb, la.softmax(1), lb.softmax(1)], 1))[:, 0]


def load_cities(names):
    output = []
    for n in names:
        d = evaluate.load(n)
        if d:
            output.append((d["b1"], d["b2"], d["mask"].astype(np.float32), evaluate.valid(d)))
    return output


def predictions(net, b1, b2) -> np.ndarray:
    """Probability of new construction, averaged over four rotations."""
    h, w = b1.shape[1:]
    p = (0, (-w) % 32, 0, (-h) % 32)
    a, b = (F.pad(torch.from_numpy(scale_reflectance(x))[None], p, mode="reflect").to(DEVICE) for x in (b1, b2))
    s = 0
    with torch.no_grad():
        for k in range(4):
            s = s + torch.rot90(net(torch.rot90(a, k, (2, 3)), torch.rot90(b, k, (2, 3))).sigmoid(), -k, (1, 2))
    return (s / 4)[0, :h, :w].cpu().numpy()


def train_model(cities, steps, calm, seeds=0):
    torch.manual_seed(seeds)
    net = NewConstruction()
    net.net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(W / "models/land_cover_sentinel2.pt", map_location="cpu").items()})
    net.to(DEVICE).train()
    for m in net.modules():  # few examples: keep the statistics from pretraining
        if isinstance(m, nn.BatchNorm2d):
            m.eval()
    opt = torch.optim.AdamW([{"params": net.net.parameters(), "lr": 5e-5}, {"params": net.head.parameters(), "lr": 1e-3}], weight_decay=0.02)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, [5e-5, 1e-3], steps, pct_start=0.1)
    size_px = np.array([s[2].size for s in cities], float) ** 0.5
    size_px /= size_px.sum()

    def fetch(i):
        z = np.random.default_rng(seeds * 10**6 + i)
        A, B, Y, G = [], [], [], []
        while len(A) < 10:
            if calm and len(A) >= 7:
                d = np.load(calm[z.integers(len(calm))])
                k = [k for k in d.files if k.startswith("sentinel2_") and k[-1].isdigit()]
                if len(k) < 2:
                    continue
                k = z.choice(k, 2, replace=False)
                b1, b2 = (d[x].astype(np.float32) for x in k)
                m, g = np.zeros(b1.shape[1:], np.float32), ~(np.isnan(b1).any(0) | np.isnan(b2).any(0))
            else:
                b1, b2, m, g = cities[z.choice(len(cities), p=size_px)]
            n = 224
            if m.shape[0] < n or m.shape[1] < n:
                continue
            for _ in range(4):  # prefer crops with changes
                y, x = z.integers(0, m.shape[0] - n + 1), z.integers(0, m.shape[1] - n + 1)
                if m[y:y + n, x:x + n].sum() > 80:
                    break
            t = [scale_reflectance(b1[:, y:y + n, x:x + n]), scale_reflectance(b2[:, y:y + n, x:x + n]), m[y:y + n, x:x + n], g[y:y + n, x:x + n]]
            r, sp = z.integers(4), z.random() < 0.5
            t = [np.rot90(v, r, (-2, -1)) for v in t]
            t = [(v[..., ::-1] if sp else v).copy() for v in t]
            for l, v in zip((A, B, Y, G), t):
                l.append(v)
        return [torch.from_numpy(np.stack(v)) for v in (A, B, Y, G)]
    with ThreadPoolExecutor(4) as p:
        wait = [p.submit(fetch, i) for i in range(8)]
        for i in range(steps):
            if i % 50 == 0 and STOP.exists():
                print("stopped, this partial run will start again later", flush=True)
                sys.exit(3)
            a, b, y, g = (v.to(DEVICE) for v in wait.pop(0).result())
            wait.append(p.submit(fetch, i + 8))
            o = net(random_tweak(a), random_tweak(b))
            g = g.float()
            bce = (F.binary_cross_entropy_with_logits(o, y, reduction="none", pos_weight=torch.tensor(3.0, device=DEVICE)) * g).sum() / g.sum()
            q = o.sigmoid() * g
            v = bce + 1 - (2 * (q * y).sum() + 1) / (q.sum() + (y * g).sum() + 1)
            opt.zero_grad()
            v.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            plan.step()
    return net.eval()


def curve(pairs) -> dict:
    """F1 per threshold over all cities together."""
    output = {}
    for s in [0.03, 0.05, 0.08, 0.1, 0.12, 0.15, *np.round(np.arange(0.2, 0.86, 0.05), 2)]:
        z = np.zeros(3)
        for p, m, g in pairs:
            predicted = (p > s) & g
            z += [(predicted & (m > 0)).sum(), (predicted & (m == 0)).sum(), (~predicted & (m > 0) & g).sum()]
        output[float(s)] = evaluate.numbers(*z)
    return output


if __name__ == "__main__":
    calm = sorted(WC.glob("*.npz"))
    names = [n for n in evaluate.TRAIN if (evaluate.O / f"{n}.npz").exists()]
    once = W / "data/training/runs/new_construction_settings.json"
    if sys.argv[1] == "cross":
        better = {}
        for steps in (600, 1500):
            pairs, t0 = [], time.time()
            for f in range(3):
                part = W / f"data/training/runs/cross_{steps}_{f}.npz"  # remember every partial run (about 10 minutes each)
                if part.exists():
                    d = np.load(part)
                    pairs += [(d[f"p{i}"], d[f"m{i}"], d[f"g{i}"]) for i in range(len(d.files) // 3)]
                    continue
                net = train_model(load_cities([n for i, n in enumerate(names) if i % 3 != f]), steps, calm, f)
                new = [(predictions(net, a, b), m, g) for a, b, m, g in load_cities([n for i, n in enumerate(names) if i % 3 == f])]
                np.savez(part, **{f"{k}{i}": v for i, t in enumerate(new) for k, v in zip("pmg", t)})
                pairs += new
            k = curve(pairs)
            s = max(k, key=lambda x: k[x]["f1"])
            better[steps] = (k[s]["f1"], s)
            print(steps, f"{time.time() - t0:.0f}s best threshold {s}", {a: round(b, 3) for a, b in k[s].items()}, flush=True)
        n = max(better, key=lambda x: better[x][0])
        once.write_text(json.dumps({"steps": n, "threshold": better[n][1]}))
        print("chosen", once.read_text())
    else:
        # determine the threshold from the stored partial runs, i.e. only with training cities
        better = {}
        for steps in (600, 1500):
            pairs = []
            for f in range(3):
                d = np.load(W / f"data/training/runs/cross_{steps}_{f}.npz")
                pairs += [(d[f"p{i}"], d[f"m{i}"], d[f"g{i}"]) for i in range(len(d.files) // 3)]
            k = curve(pairs)
            s = max(k, key=lambda x: k[x]["f1"])
            better[steps] = (k[s]["f1"], s)
            print("Selection", steps, s, {a: round(float(b), 3) for a, b in k[s].items()}, flush=True)
        # The longer training must be clearly better. Otherwise the shorter one, its threshold is not at the outermost edge.
        n = 1500 if better[1500][0] > better[600][0] + 0.01 else 600
        e = {"steps": n, "threshold": better[n][1], "selection_f1": round(float(better[n][0]), 3)}
        once.write_text(json.dumps(e))
        net = train_model(load_cities(names), e["steps"], calm, 11)
        torch.save({k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in net.state_dict().items()}, W / "models/new_construction_sentinel2.pt")
        print("TEST, 9 unseen cities, threshold", e["threshold"])
        r = evaluate.assess(lambda d: predictions(net, d["b1"], d["b2"]) > e["threshold"])
        print("Total", {k: round(float(v), 3) for k, v in r.items()})
        (W / "models/new_construction.json").write_text(json.dumps({**e, "test": {k: round(float(v), 3) for k, v in r.items()}}))
