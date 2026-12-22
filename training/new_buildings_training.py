"""Find new construction between two dates on Sentinel-2 images, with radar as additional input.   new_buildings_training.py [steps] [hours]

Both optical images go through the land cover network (TerraMind tiny with decoder), a small network reads the radar images of both dates.
Radar is left out in a third of the training samples, so the model also works where there is none. In some samples parts of one optical
image are covered, so that it learns to rely on radar under clouds.
Data: new_buildings_data.py. Tested in countries that the model never sees (TEST_COUNTRIES), with and without radar.
No OSCD data is used for training, so the labels allow commercial use.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
from backbone_comparison import N, W, construct, prepare  # noqa: E402
from loop import DEVICE, full, half, train  # noqa: E402
from split import held_out  # noqa: E402

D = W / "data/training/new_buildings_2"
START = W / "models/land_cover_sentinel2_v2.pt"
BATCH = 8


def block(a, b, s=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, s, 1), nn.GroupNorm(8, b), nn.GELU(), nn.Conv2d(b, b, 3, 1, 1), nn.GroupNorm(8, b), nn.GELU())


class NewBuildings(nn.Module):
    """optical: (batch, 12, 224, 224), six bands before and after. radar: (batch, 5, 224, 224), VV and VH before and after plus 1 where there is radar."""

    def __init__(self, land_cover):
        super().__init__()
        self.net = land_cover
        self.r1, self.r2, self.r4 = block(5, 32), block(32, 48, 2), block(48, 64, 2)
        self.u2, self.u1 = block(64 + 48, 48), block(48 + 32, 32)
        self.head = nn.Sequential(block(32 * 3 + 12 + 32, 64), nn.Dropout2d(0.1), block(64, 32), nn.Conv2d(32, 1, 1))

    def look(self, x):
        """Features right before the last layer of the land cover network, and its result."""
        n, h = self.net, x.shape[-1] // 16
        o = n.backbone(x)
        g = []
        for i, e in zip(n.layers, n.proj_in):
            t = o[i][:, -h * h:]
            g.append(e(t.transpose(1, 2).reshape(x.shape[0], -1, h, h)))
        a = n.fine1(x)
        b = n.fine2(a)
        c = n.fine4(b)
        d = n.fine8(c)
        up = lambda v, like: torch.cat([F.interpolate(v, size=like.shape[-2:], mode="bilinear"), like], 1)
        v = n.mix(torch.cat(g, 1))
        f = n.up1(up(n.up2(up(n.up4(up(n.up8(up(v, d)), c)), b)), a))
        return f, n.output(f)

    def forward(self, optical, radar):
        k = optical.shape[0]
        f, o = self.look(torch.cat([optical[:, :6], optical[:, 6:]]))
        (fa, fb), (oa, ob) = (f[:k], f[k:]), (o[:k].softmax(1), o[k:].softmax(1))
        r1 = self.r1(radar)
        r2 = self.r2(r1)
        r4 = self.r4(r2)
        up = lambda v, like: torch.cat([F.interpolate(v, size=like.shape[-2:], mode="bilinear"), like], 1)
        r = self.u1(up(self.u2(up(r4, r2)), r1))
        return self.head(torch.cat([fa - fb, fa, fb, oa, ob, r], 1))[:, 0]


def new_net():
    net, stats = construct("terramind_tiny")
    warm = START.exists()
    if warm:
        net.load_state_dict(full(torch.load(START, map_location="cpu")))
    return NewBuildings(net), stats, warm


def read(p):
    d = np.load(p)
    target = d["target"].copy()
    a, b = d["before"].astype(np.float32), d["after"].astype(np.float32)
    target[np.isnan(a[0]) | np.isnan(b[0])] = 255
    r = d["radar"]
    return a, b, (r.astype(np.float32).reshape(4, *target.shape) if r.size else None), target


def about_test(paths) -> str:
    """Says what the test consists of, taken from the files themselves."""
    d = [np.load(p) for p in paths]
    countries, quiet = sorted({str(e["country"]) for e in d}), sum((e["target"] == 1).sum() < 30 for e in d)
    return f"{len(d)} windows in {len(countries)} countries ({', '.join(countries)}), not used for training, {quiet} of them without new construction"


def radar_input(r, shape) -> np.ndarray:
    """Decibels -> roughly -2 to 2, order: VV before, VH before, VV after, VH after. The fifth layer says whether there is radar."""
    if r is None:
        return np.zeros((5, *shape), np.float32)
    x = (r - np.array([-9, -16, -9, -16], np.float32)[:, None, None]) / 4
    return np.concatenate([np.nan_to_num(x, nan=0.0), np.ones((1, *shape), np.float32)])


def predict(net, a, b, r, m, s) -> np.ndarray:
    h, w = a.shape[1:]
    x, q = np.concatenate([prepare(a, m, s), prepare(b, m, s)]), radar_input(r, (h, w))
    out, count = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    starts = lambda n: sorted({*range(0, n - N, 144), n - N})
    corners = [(i, j) for i in starts(h) for j in starts(w)]
    with torch.no_grad():
        for k in range(0, len(corners), 8):
            c = corners[k:k + 8]
            o = net(*(torch.from_numpy(np.stack([v[:, i:i + N, j:j + N] for i, j in c])).to(DEVICE) for v in (x, q))).sigmoid().cpu().numpy()
            for (i, j), v in zip(c, o):
                out[i:i + N, j:j + N] += v
                count[i:i + N, j:j + N] += 1
    return out / count


def best_f1(pairs) -> dict:
    """Threshold with the best F1 over all windows together. pairs: [(probability, target)]"""
    best = {"f1": -1.0}
    for t in np.round(np.arange(0.1, 0.91, 0.05), 2):
        best = max(best, at(pairs, float(t)), key=lambda e: e["f1"])
    return best


def at(pairs, t: float) -> dict:
    tp = sum(((p > t) & (y == 1)).sum() for p, y in pairs)
    fp, fn = sum(((p > t) & (y == 0)).sum() for p, y in pairs), sum(((p <= t) & (y == 1)).sum() for p, y in pairs)
    return {"threshold": t, "precision": round(float(tp / max(tp + fp, 1)), 3), "recall": round(float(tp / max(tp + fn, 1)), 3), "f1": round(float(2 * tp / max(2 * tp + fp + fn, 1)), 3)}


def main():
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 14000
    hours = float(sys.argv[2]) if len(sys.argv) > 2 else 1e9
    torch.manual_seed(0)
    net, (m, s), warm = new_net()
    m, s = (np.array(v, np.float32)[:, None, None] for v in (m, s))
    files = sorted((D / "train").glob("*.npz"))
    cell = lambda p: tuple(int(float(v) // 3) for v in p.stem.split("_"))  # neighbouring windows never end up on both sides
    held = held_out(map(cell, files), 8)
    val, files = [p for p in files if cell(p) in held], [p for p in files if cell(p) not in held]
    test = sorted((D / "test").glob("*.npz"))
    with_radar = sum(np.load(p)["radar"].size > 0 for p in files)
    print(f"{DEVICE}: {len(files)} windows for training ({with_radar} with radar), {len(val)} for validation, {len(test)} for the test, {steps} steps,",
          "starting from the land cover model" if warm else "starting from TerraMind only", flush=True)

    def fetch(i):
        z = np.random.default_rng(i)
        O, R, Y = [], [], []
        for _ in range(BATCH):
            a, b, r, y = read(files[z.integers(len(files))])
            for _ in range(5):  # prefer crops with new buildings
                i0, j0 = z.integers(0, y.shape[0] - N + 1), z.integers(0, y.shape[1] - N + 1)
                if (y[i0:i0 + N, j0:j0 + N] == 1).sum() > 60:
                    break
            cut = lambda v: v[..., i0:i0 + N, j0:j0 + N]
            a, b, y, r = cut(a), cut(b), cut(y).copy(), None if r is None else cut(r)
            if z.random() < 0.15:  # the other way round nothing new was built, only old buildings may have disappeared
                a, b, r = b, a, None if r is None else r[[2, 3, 0, 1]]
                y[y == 1] = 0
            light = lambda v: v * (1 + 0.1 * z.standard_normal() + 0.04 * z.standard_normal((6, 1, 1))) + 0.01 * z.standard_normal()
            a, b = prepare(light(a), m, s), prepare(light(b), m, s)
            q = radar_input(None if r is None or z.random() < 0.33 else r + z.normal(0, 0.4, (4, 1, 1)).astype(np.float32), y.shape)
            if q[4, 0, 0] and z.random() < 0.3:  # a cloud over one of the images
                h, w = z.integers(40, 180, 2)
                i1, j1 = z.integers(0, N - h), z.integers(0, N - w)
                (a if z.random() < 0.5 else b)[:, i1:i1 + h, j1:j1 + w] = 0
            k, flip = z.integers(4), z.random() < 0.5
            o = np.concatenate([a, b])
            o, q, y = (np.rot90(v, k, (-2, -1)) for v in (o, q, y))
            o, q, y = ((v[..., ::-1] if flip else v).copy() for v in (o, q, y))
            O.append(o)
            R.append(q)
            Y.append(y)
        return torch.from_numpy(np.stack(O).astype(np.float32)), torch.from_numpy(np.stack(R).astype(np.float32)), torch.from_numpy(np.stack(Y)).long()

    def loss_of(o, y):
        g = (y != 255).float()
        t = (y == 1).float()
        bce = (F.binary_cross_entropy_with_logits(o, t, reduction="none", pos_weight=torch.tensor(3.0, device=o.device)) * g).sum() / g.sum().clamp(min=1)
        p = o.sigmoid() * g
        return bce + 1 - (2 * (p * t).sum() + 1) / (p.sum() + (t * g).sum() + 1)

    def pairs(n, paths, radar=True):
        out = []
        for p in paths:
            a, b, r, y = read(p)
            out.append((predict(n, a, b, r if radar else None, m, s), y))
        return out

    def check(n):
        return {"score": best_f1(pairs(n, val))["f1"]}

    backbone = [p for n, p in net.named_parameters() if n.startswith("net.backbone.")]
    decoder = [p for n, p in net.named_parameters() if n.startswith("net.") and not n.startswith("net.backbone.")]
    rest = [p for n, p in net.named_parameters() if not n.startswith("net.")]
    best_net, best = train("new_buildings_2", net, [(rest, 6e-4), (decoder, 1e-4), (backbone, 3e-5)], fetch, loss_of, check, steps, hours)
    threshold = best_f1(pairs(best_net, val))["threshold"]  # chosen on the validation part, never on the test
    # What radar adds shows only on the same windows, so those that have radar are measured both ways
    radar_test = [p for p in test if np.load(p)["radar"].size]
    result = {"without_radar": at(pairs(best_net, test, False), threshold), "windows": len(test), "windows_with_radar": len(radar_test)}
    if radar_test:
        result |= {"with_radar": at(pairs(best_net, radar_test), threshold), "without_radar_same_windows": at(pairs(best_net, radar_test, False), threshold)}
    (W / "models").mkdir(exist_ok=True)
    torch.save(half(best_net.state_dict()), W / "models/new_buildings_sentinel2.pt")
    (W / "models/new_buildings_sentinel2.json").write_text(json.dumps({
        "backbone": "terramind_tiny", "started_from_land_cover": warm, "steps": steps, "best_step": best["step"], "threshold": threshold,
        "validation": about_test(test), "test": result, "history": best["history"],
        "mean": m.ravel().tolist(), "std": s.ravel().tolist(), "trained_on": os.environ.get("ATOM_TRAINED_ON", "own computer"),
        "data": "Open Buildings 2.5D Temporal (Google, CC BY 4.0), Sentinel-1 and Sentinel-2 (Copernicus)", "starting_weights": "TerraMind 1.0 (Apache 2.0)"}, indent=1))
    print("TEST", result, flush=True)


if __name__ == "__main__":
    main()
