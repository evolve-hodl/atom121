"""One worldwide model of construction with three outputs per pixel: new building, newly developed land, cleared land.

  world_change_training.py [steps] [hours]
      ATOM_EXTRA=light           also gives the model the sun's elevation and azimuth of both images and the time of year ("1" means the same)
      ATOM_EXTRA=evidence        also gives it the night light of both years and the change that AlphaEarth saw
      ATOM_EXTRA=light,evidence  both. This version won the first comparison at the worldwide test
      ATOM_ANSWERS=agreed        learns newly developed land only where the land cover map and the combined model of the app agree
      ATOM_START=FILE.pt         goes on from an earlier model with the same extra inputs instead of the land cover model, with half the learning rates

Data: world_change_data.py. Network: the one of new_buildings_training.py (TerraMind tiny, started from the land cover model),
with three outputs instead of one. Each output learns only where its source knows the answer (255 = unknown).

Answers are checked first: "developed" and "cleared" come from two yearly land cover maps, and at the 116 places checked by eye only 46 % of
the pixels called newly developed really were new. Where AlphaEarth saw no change (world_change_evidence.py), such an answer is now unknown:
73 % are right then. "building" stays as it is, because single houses are too small for the 40 m pixels of that check.
The validation uses the same checked answers. AlphaEarth is part of them, so the validation makes ATOM_EXTRA=evidence look too good.
Only the worldwide test can tell whether the extra layers help. They are left out at random while training, so the model also works without.
Training stops after `hours` and continues from its checkpoint when started again (loop.train), so it can run in stages.
Validation: about one in eight map cells of 0.3 degrees, chosen by the cell alone (split.py), so it stays the same between stages.
The real test is the worldwide test on the Mac (world_change_evaluate.py); its places are kept out of the data.

ATOM_ANSWERS=agreed (world_change_answers.py): with the checked map alone the network also learned the map's mistakes, and it never saw that solar parks
are new. The answers confirmed twice count cleared land and solar parks as newly developed too, so the output "cleared" is not trained then.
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
from backbone_comparison import N, W, prepare  # noqa: E402
from loop import DEVICE, full, half, train  # noqa: E402
from new_buildings_training import NewBuildings, at, best_f1, block, new_net, radar_input  # noqa: E402
from split import held_out  # noqa: E402
from world_change_layers import LAYERS, backwards, check_answers, evidence_input, extra_layers, leave_out, load_answers, load_evidence  # noqa: E402

D = W / "data/training/world_change"
OUTPUTS = ("building", "developed", "cleared")
EXTRA = extra_layers(os.environ.get("ATOM_EXTRA", ""))
EVIDENCE = load_evidence(D / "evidence.npz")
BUILDINGS = load_answers(D / "buildings.npz", "building")
AGREED = load_answers(D / "developed.npz", "developed") if os.environ.get("ATOM_ANSWERS") == "agreed" else None
BATCH = 8


class WorldChange(NewBuildings):
    """As NewBuildings, but three outputs, and optionally more input layers next to the radar (extra: names of the groups in LAYERS)."""

    def __init__(self, land_cover, extra: tuple[str, ...]):
        super().__init__(land_cover)
        self.extra = extra
        if extra:
            self.r1 = block(5 + sum(LAYERS[k] for k in extra), 32)
        self.head[-1] = nn.Conv2d(32, len(OUTPUTS), 1)

    def forward(self, optical, radar):
        k = optical.shape[0]
        f, o = self.look(torch.cat([optical[:, :6], optical[:, 6:]]))
        (fa, fb), (oa, ob) = (f[:k], f[k:]), (o[:k].softmax(1), o[k:].softmax(1))
        r1 = self.r1(radar)
        r2 = self.r2(r1)
        r4 = self.r4(r2)
        up = lambda v, like: torch.cat([F.interpolate(v, size=like.shape[-2:], mode="bilinear"), like], 1)
        r = self.u1(up(self.u2(up(r4, r2)), r1))
        x = self.first(fa, fb, torch.cat([oa, ob, r], 1))
        for layer in (*self.head[0][1:], *self.head[1:]):
            x = layer(x)
        return x

    def first(self, fa, fb, others):
        """The first layer of the head on (fa - fb, fa, fb, others). It is the most expensive one of the network. With the difference
        moved into the weights the result is the same, but a quarter of its input is gone: about 8 % less time per step on a CPU."""
        c, n = self.head[0][0], fa.shape[1]
        change, a, b, w = c.weight.split([n, n, n, others.shape[1]], 1)
        return F.conv2d(torch.cat([fa, fb, others], 1), torch.cat([a + change, b - change, w], 1), c.bias, padding=c.padding)


def light_input(sun0, sun1, day0, day1, shape) -> np.ndarray:
    """Six constant layers: sun elevation of both images, their azimuth difference and the time of year of both, as sin/cos."""
    e0, e1 = np.radians(sun0[0]), np.radians(sun1[0])
    v = [np.sin(e0), np.sin(e1), np.cos(np.radians(sun1[1] - sun0[1])), np.sin(2 * np.pi * day0 / 365.25), np.cos(2 * np.pi * day0 / 365.25),
         np.cos(2 * np.pi * (day1 - day0) / 365.25)]
    return np.nan_to_num(np.array(v, np.float32))[:, None, None] * np.ones((1, *shape), np.float32)


def day_of_year(d: str) -> int:
    import datetime
    return datetime.date.fromisoformat(str(d)).timetuple().tm_yday


def read(p, z=None):
    """One image per year (a random one of the stored ones while training, the first otherwise), radar, extra layers and the checked answers."""
    d = np.load(p)
    i = 0 if z is None else z.integers(len(d["before"]))
    j = 0 if z is None else z.integers(len(d["after"]))
    a, b = d["before"][i].astype(np.float32), d["after"][j].astype(np.float32)
    y = np.stack([d[k] for k in OUTPUTS]).copy()
    y[0] = BUILDINGS.get(Path(p).name, y[0])  # read again from all files of the map
    y[:, np.isnan(a[0]) | np.isnan(b[0])] = 255
    evidence = EVIDENCE.get(Path(p).name)
    y = check_answers(y, evidence)
    if AGREED is not None:
        y[1], y[2] = AGREED.get(Path(p).name, np.uint8(255)), 255
        y[:, np.isnan(a[0]) | np.isnan(b[0])] = 255
    r = d["radar"]
    suns, days = (d["sun_before"][i], d["sun_after"][j]), (day_of_year(d["dates_before"][i]), day_of_year(d["dates_after"][j]))
    e = {"light": light_input(*suns, *days, y.shape[1:]), "evidence": evidence_input(evidence, float(d["lat"]), y.shape[1:])}
    return a, b, (r.astype(np.float32).reshape(4, *y.shape[1:]) if r.size else None), e, y, suns, days


def side_input(r, e: dict, shape, extra=EXTRA):
    """Radar and the chosen extra layers. What is missing in e stays 0, which means unknown."""
    return np.concatenate([radar_input(r, shape), *(e.get(k, np.zeros((LAYERS[k], *shape), np.float32)) for k in extra)])


def predict(net, a, b, q, m, s) -> np.ndarray:
    """Probabilities (3, h, w); q = side input as side_input() makes it."""
    h, w = a.shape[1:]
    x = np.concatenate([prepare(a, m, s), prepare(b, m, s)])
    out, count = np.zeros((len(OUTPUTS), h, w), np.float32), np.zeros((h, w), np.float32)
    starts = lambda n: sorted({*range(0, n - N, 144), n - N})
    corners = [(i, j) for i in starts(h) for j in starts(w)]
    with torch.no_grad():
        for k in range(0, len(corners), 8):
            c = corners[k:k + 8]
            o = net(*(torch.from_numpy(np.stack([v[:, i:i + N, j:j + N] for i, j in c])).to(DEVICE) for v in (x, q))).sigmoid().cpu().numpy()
            for (i, j), v in zip(c, o):
                out[:, i:i + N, j:j + N] += v
                count[i:i + N, j:j + N] += 1
    return out / count


def main():
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 12000
    hours = float(sys.argv[2]) if len(sys.argv) > 2 else 1e9
    torch.manual_seed(0)
    land_cover, (m, s), warm = new_net()
    net = WorldChange(land_cover.net, EXTRA)
    begin = Path(os.environ["ATOM_START"]) if os.environ.get("ATOM_START") else None
    if begin:
        net.load_state_dict(full(torch.load(begin, map_location="cpu", weights_only=True)))
    m, s = (np.array(v, np.float32)[:, None, None] for v in (m, s))
    files = sorted((D / "train").glob("*.npz"))
    cell = lambda p: tuple(int(float(v) // 0.3) for v in p.stem.split("_"))  # neighbouring windows never end up on both sides
    held = held_out(map(cell, files), 8)
    val, files = [p for p in files if cell(p) in held], [p for p in files if cell(p) not in held]
    name = "_".join(["world_change", *EXTRA, *([] if AGREED is None else ["agreed"])])
    checked = sum(p.name in EVIDENCE for p in files + val)
    print(f"{DEVICE}: {len(files)} windows for training, {len(val)} for validation, {steps} steps, extra inputs: {', '.join(EXTRA) or 'none'},",
          f"going on from {begin.stem}" if begin else "starting from the land cover model" if warm else "starting from TerraMind only", flush=True)
    print(f"answers checked with AlphaEarth: {checked} of {len(files) + len(val)} windows" if checked else f"{D / 'evidence.npz'} is missing: answers are used unchecked", flush=True)
    completed = sum(p.name in BUILDINGS for p in files + val)
    print(f"building answers completed: {completed} windows" if completed else f"{D / 'buildings.npz'} is missing: building answers have holes", flush=True)
    if "evidence" in EXTRA and not checked:
        sys.exit("ATOM_EXTRA=evidence needs that file, see world_change_evidence.py")
    if AGREED is not None:
        print(f"newly developed land only where map and combined model agree: {sum(p.name in AGREED for p in files + val)} windows", flush=True)
        if not AGREED:
            sys.exit(f"ATOM_ANSWERS=agreed needs {D / 'developed.npz'}, see world_change_answers.py")

    def fetch(i):
        z = np.random.default_rng(i)
        O, R, Y = [], [], []
        for _ in range(BATCH):
            a, b, r, e, y, light_of, days = read(files[z.integers(len(files))], z)
            for _ in range(5):  # prefer crops with something new
                i0, j0 = z.integers(0, y.shape[1] - N + 1), z.integers(0, y.shape[2] - N + 1)
                if (y[:, i0:i0 + N, j0:j0 + N] == 1).sum() > 60:
                    break
            cut = lambda v: v[..., i0:i0 + N, j0:j0 + N]
            a, b, y, e, r = cut(a), cut(b), cut(y).copy(), {k: cut(v) for k, v in e.items()}, None if r is None else cut(r)
            if z.random() < 0.15:  # the other way round nothing was built or cleared
                a, b, r = b, a, None if r is None else r[[2, 3, 0, 1]]
                y[1:][y[1:] == 0] = 255  # may hide the opposite change (bare to green, built to bare), which now runs forwards
                y[y == 1] = 0
                e = {"light": light_input(*light_of[::-1], *days[::-1], y.shape[1:]), "evidence": backwards(e["evidence"])}
            light = lambda v: v * (1 + 0.1 * z.standard_normal() + 0.04 * z.standard_normal((6, 1, 1))) + 0.01 * z.standard_normal()
            a, b = prepare(light(a), m, s), prepare(light(b), m, s)
            e["evidence"] = leave_out(e["evidence"], np.random.default_rng([i, len(O)]))  # own dice, so that all runs see the same crops
            q = side_input(None if r is None or z.random() < 0.33 else r + z.normal(0, 0.4, (4, 1, 1)).astype(np.float32), e, y.shape[1:])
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
        total = 0
        for c in range(len(OUTPUTS)):
            oc, yc = o[:, c], y[:, c]
            g, t = (yc != 255).float(), (yc == 1).float()
            bce = (F.binary_cross_entropy_with_logits(oc, t, reduction="none", pos_weight=torch.tensor(3.0, device=o.device)) * g).sum() / g.sum().clamp(min=1)
            p = oc.sigmoid() * g
            total = total + bce + 1 - (2 * (p * t).sum() + 1) / (p.sum() + (t * g).sum() + 1)
        return total

    def pairs(n, paths, without=(), middle=False):
        """middle: only the 224 x 224 pixels in the middle of each window. One tile instead of four that overlap."""
        out = []
        for p in paths:
            a, b, r, e, y, *_ = read(p)
            q = side_input(r, {k: v for k, v in e.items() if k not in without}, y.shape[1:])
            if middle:
                i = (y.shape[1] - N) // 2
                a, b, q, y = (v[..., i:i + N, i:i + N] for v in (a, b, q, y))
            out.append((predict(n, a, b, q, m, s), y))
        return out

    def per_output(found):
        return {k: best_f1([(p[c], y[c]) for p, y in found]) for c, k in enumerate(OUTPUTS)}

    def check(n):
        f1 = {k: v["f1"] for k, v in per_output(pairs(n, val, middle=True)).items()}  # quick, it only picks the best step
        return {"score": (f1["building"] + f1["developed"]) / 2, **f1}  # cleared is too rare to decide which step is best

    backbone = [p for n, p in net.named_parameters() if n.startswith("net.backbone.")]
    decoder = [p for n, p in net.named_parameters() if n.startswith("net.") and not n.startswith("net.backbone.")]
    rest = [p for n, p in net.named_parameters() if not n.startswith("net.")]
    speed = 0.5 if begin else 1  # a trained model needs smaller steps
    best_net, best = train(name, net, [(rest, 6e-4 * speed), (decoder, 1e-4 * speed), (backbone, 3e-5 * speed)], fetch, loss_of, check, steps, hours)
    val_scores = per_output(pairs(best_net, val))  # whole windows. Thresholds chosen on the validation part; the test is world_change_evaluate.py
    alone = per_output(pairs(best_net, val, ("evidence",))) if "evidence" in EXTRA else None  # for the running year, which has no evidence yet
    (W / "models").mkdir(exist_ok=True)
    torch.save(half(best_net.state_dict()), W / f"models/{name}_sentinel2.pt")
    (W / f"models/{name}_sentinel2.json").write_text(json.dumps({
        "backbone": "terramind_tiny", "outputs": list(OUTPUTS), "extra_inputs": list(EXTRA), "started_from_land_cover": warm, "went_on_from": begin.stem if begin else None, "steps": steps, "best_step": best["step"],
        "thresholds": {k: v["threshold"] for k, v in val_scores.items()}, "validation": val_scores, "validation_windows": len(val), "history": best["history"],
        "answers": "checked map" if AGREED is None else "checked map and combined model agree", "windows_with_checked_answers": checked, "validation_without_evidence_layers": alone,
        "mean": m.ravel().tolist(), "std": s.ravel().tolist(), "trained_on": os.environ.get("ATOM_TRAINED_ON", "own computer"),
        "data": "Open Buildings 2.5D Temporal (Google, CC BY 4.0), Impact Observatory annual land cover (CC BY 4.0), Sentinel-1 and Sentinel-2 (Copernicus)"
                + (", AlphaEarth Foundations Satellite Embedding (Google and Google DeepMind, CC BY 4.0)" if checked else "")
                + (", VIIRS night light (World Bank Light Every Night, CC BY 4.0)" if "evidence" in EXTRA else "")
                + (", Global Renewables Watch (Microsoft, MIT), and the sources of the combined model of the app" if AGREED else ""),
        "starting_weights": "TerraMind 1.0 (Apache 2.0)"}, indent=1))
    print("VALIDATION", val_scores, flush=True)


if __name__ == "__main__":
    main()
