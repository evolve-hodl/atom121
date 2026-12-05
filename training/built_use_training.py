"""Separate residential from commercial and industrial areas on Sentinel-2 images.   built_use_training.py [steps] [hours]

Same network as the land cover model (TerraMind tiny with a decoder). If models/land_cover_sentinel2_v2.pt exists, training starts from it.
Output: 3 classes per pixel: no buildings, residential, commercial and industrial. Data: built_use_data.py.
Tested in two regions that the model never sees. The target is an EU map that was itself derived from images, so a perfect score is not possible.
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

D = W / "data/training/built_use"
START = W / "models/land_cover_sentinel2_v2.pt"
CLASSES = ["No buildings", "Residential", "Commercial and industrial"]
BATCH = 16


def new_net():
    net, stats = construct("terramind_tiny")
    warm = START.exists()
    if warm:
        net.load_state_dict(full(torch.load(START, map_location="cpu")))
    net.output = nn.Conv2d(32, len(CLASSES), 1)
    return net, stats, warm


def read(p):
    d = np.load(p)
    b, y = d["image"], d["label"].copy()
    y[(y > 2) | np.isnan(b[0])] = 255
    return b, y


def matrix(net, paths, m, s) -> np.ndarray:
    n = len(CLASSES)
    k, start = np.zeros((n, n)), [0, 144, 288]
    with torch.no_grad():
        for q in paths:
            b, y = read(q)
            x, p = prepare(b, m, s), np.zeros((n, *y.shape), np.float32)
            o = net(torch.from_numpy(np.stack([x[:, i:i + N, j:j + N] for i in start for j in start])).to(DEVICE)).softmax(1).cpu().numpy()
            for (i, j), v in zip([(i, j) for i in start for j in start], o):
                p[:, i:i + N, j:j + N] += v
            ok = y != 255
            k += np.bincount(y[ok].astype(int) * n + p.argmax(0)[ok], minlength=n * n).reshape(n, n)
    return k


def evaluate(k) -> dict:
    tp = np.diag(k)
    f1 = 2 * tp / np.maximum(k.sum(0) + k.sum(1), 1)
    inner = k[1:, 1:]  # only where both the map and the model see buildings
    return {"f1": {c: round(float(v), 3) for c, v in zip(CLASSES, f1)}, "use_correct_where_built": round(float(np.diag(inner).sum() / max(inner.sum(), 1)), 3),
            "commercial_precision": round(float(tp[2] / max(k[:, 2].sum(), 1)), 3), "commercial_recall": round(float(tp[2] / max(k[2].sum(), 1)), 3)}


def main():
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
    hours = float(sys.argv[2]) if len(sys.argv) > 2 else 1e9
    torch.manual_seed(0)
    net, (m, s), warm = new_net()
    m, s = (np.array(v, np.float32)[:, None, None] for v in (m, s))
    files = sorted((D / "train").glob("*.npz"))
    # validation: squares of 2 degrees, so that neighbouring windows never end up on both sides
    cell = lambda p: tuple(int(float(v) // 2) for v in p.stem.split("_"))
    cells = sorted({cell(p) for p in files})
    held = {cells[i] for i in np.random.default_rng(0).choice(len(cells), max(1, len(cells) // 8), replace=False)}
    val, files = [p for p in files if cell(p) in held], [p for p in files if cell(p) not in held]
    test = sorted((D / "test").glob("*.npz"))
    work = np.array([(np.load(p)["label"][::4, ::4] == 2).mean() for p in files])
    wgt = 0.1 + np.sqrt(work)
    wgt /= wgt.sum()
    print(f"{DEVICE}: {len(files)} windows for training, {len(val)} for validation, {len(test)} for the test, {steps} steps,", "starting from the land cover model" if warm else "starting from TerraMind only", flush=True)

    def fetch(i):
        z = np.random.default_rng(i)
        X, Y = [], []
        for _ in range(BATCH):
            b, y = read(files[z.choice(len(files), p=wgt)])
            i0, j0, k = z.integers(0, b.shape[1] - N), z.integers(0, b.shape[2] - N), z.integers(4)
            b, y = np.rot90(b[:, i0:i0 + N, j0:j0 + N], k, (1, 2)), np.rot90(y[i0:i0 + N, j0:j0 + N], k)
            if z.random() < 0.5:
                b, y = b[:, :, ::-1], y[:, ::-1]
            b = b.astype(np.float32) * (1 + 0.1 * z.standard_normal() + 0.04 * z.standard_normal((6, 1, 1))) + 0.01 * z.standard_normal()
            X.append(prepare(b, m, s))
            Y.append(y.copy())
        return torch.from_numpy(np.stack(X).astype(np.float32)), torch.from_numpy(np.stack(Y)).long()

    weight = torch.tensor([1.0, 1.0, 2.0], device=DEVICE)

    def check(n):
        e = evaluate(matrix(n, val, m, s))
        return {"score": (e["f1"][CLASSES[1]] + e["f1"][CLASSES[2]]) / 2, "residential_f1": e["f1"][CLASSES[1]], "commercial_f1": e["f1"][CLASSES[2]]}

    backbone = [p for n, p in net.named_parameters() if n.startswith("backbone.")]
    rest = [p for n, p in net.named_parameters() if not n.startswith("backbone.")]
    best_net, best = train("built_use", net, [(rest, 3e-4 if warm else 6e-4), (backbone, 4e-5 if warm else 8e-5)], fetch,
                           lambda o, y: F.cross_entropy(o, y, weight=weight, ignore_index=255, label_smoothing=0.05), check, steps, hours)
    e = evaluate(matrix(best_net, test, m, s))
    (W / "models").mkdir(exist_ok=True)
    torch.save(half(best_net.state_dict()), W / "models/built_use_sentinel2.pt")
    (W / "models/built_use_sentinel2.json").write_text(json.dumps({
        "backbone": "terramind_tiny", "started_from_land_cover": warm, "classes": CLASSES, "steps": steps, "best_step": best["step"],
        "validation": f"{len(test)} windows in Spain and Southeast Asia, not used for training", **e, "history": best["history"],
        "mean": m.ravel().tolist(), "std": s.ravel().tolist(), "trained_on": os.environ.get("ATOM_TRAINED_ON", "own computer"),
        "data": "GHSL BUILT-C 2018 (European Union, CC BY 4.0), Sentinel-2 (Copernicus)", "starting_weights": "TerraMind 1.0 (Apache 2.0)"}, indent=1))
    print("TEST", e, flush=True)


if __name__ == "__main__":
    main()
