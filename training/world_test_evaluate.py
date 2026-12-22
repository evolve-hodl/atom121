"""Measure every new construction model on the worldwide test (world_test.py), split by source and kind of place.

  .venv-train/bin/python training/world_test_evaluate.py      results also go to models/world_test.json

Each model is scored against both answers: new buildings and newly developed land. Pixels marked 255 do not count.
New buildings on land that was already built up (2, Netherlands) are scored twice: once as new ("building") and once
left out ("building, without replacements"). Radar is not there everywhere, so "sites with radar" scores all models on
the same sites; only that group compares the model with and without radar fairly.
The first (best) image of each year is used, as in the app. Precision, recall and F1 are summed over all sites of a group,
so large sites do not count more than their pixels.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

W = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(W / "training"), str(W)]
import new_buildings_training as nb  # noqa: E402
from loop import full, DEVICE  # noqa: E402
from atom import model  # noqa: E402

D = W / "data/world_test"
THRESHOLD_OLD = json.loads((W / "models/new_construction.json").read_text())["threshold"]
THRESHOLD_NEW = json.loads((W / "models/new_buildings_sentinel2.json").read_text())["threshold"]


def load_new():
    net, (m, s), _ = nb.new_net()
    net.load_state_dict(full(torch.load(W / "models/new_buildings_sentinel2.pt", map_location="cpu", weights_only=True)))
    return net.to(DEVICE).eval(), np.asarray(m, np.float32)[:, None, None], np.asarray(s, np.float32)[:, None, None]


def predictions(net, m, s, d) -> dict:
    a, b = d["before"][0].astype(np.float32), d["after"][0].astype(np.float32)
    bands = lambda x: {"bands": dict(zip(model.BANDS, x))}
    out = {"new construction model": model.new_construction(bands(a), bands(b)) > THRESHOLD_OLD,
           "new roofs model": nb.predict(net, a, b, None, m, s) > THRESHOLD_NEW}
    r = d["radar"]
    if r.size:
        out["new roofs model with radar"] = nb.predict(net, a, b, r.astype(np.float32).reshape(4, *a.shape[1:]), m, s) > THRESHOLD_NEW
    ok = ~np.isnan(a).any(0) & ~np.isnan(b).any(0)
    return {k: (v, ok) for k, v in out.items()}


def scores(z) -> dict:
    tp, fp, fn = z
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(2 * tp / max(2 * tp + fp + fn, 1), 3), "new_pixels": int(tp + fn)}


def objects(pred, y, ok) -> np.ndarray:
    """Per place, counted in areas rather than pixels (the hand-drawn outlines are coarse):
    labelled areas, how many of them the model touches, and predicted areas that touch nothing labelled new or unknown."""
    n, parts = cv2.connectedComponents(((y == 1) & ok).astype(np.uint8), connectivity=8)
    found = sum(bool(pred[parts == k].any()) for k in range(1, n))
    m, guess, stats, _ = cv2.connectedComponentsWithStats((pred & ok).astype(np.uint8), connectivity=8)
    false = sum(stats[k, cv2.CC_STAT_AREA] >= 5 and not ((y[guess == k] == 1) | (y[guess == k] == 255)).any() for k in range(1, m))
    return np.array([n - 1, found, false, 1], float)


def main():
    net, m, s = load_new()
    near = set(json.loads((D / "overlap.json").read_text())["near"]) if (D / "overlap.json").exists() else set()
    totals, areas = {}, {}
    files = sorted(D.glob("*/*.npz"))
    for i, p in enumerate(files):
        d = np.load(p)
        source, kind = str(d["source"]), str(d["kind"])
        for name, (pred, ok) in predictions(net, m, s, d).items():
            for target, y in (("building", np.where(d["building"] == 2, 1, d["building"])), ("building, without replacements", np.where(d["building"] == 2, 255, d["building"])),
                              ("developed", d["developed"])):
                use = ok & (y != 255)
                if not use.any():
                    continue
                z = np.array([(pred & (y == 1) & use).sum(), (pred & (y == 0) & use).sum(), (~pred & (y == 1) & use).sum()], float)
                groups = ["all", source, f"{source} / {kind}"] + (["sites with radar"] if d["radar"].size else [])
                # sites near a place a model may have been trained on (training/world_test_overlap.py) are also shown apart
                groups += [f"{source}, far from training"] if f"{p.parent.name}/{p.name}" not in near else []
                a = objects(pred, y, ok)
                for group in groups:
                    totals.setdefault((target, group, name), np.zeros(3))
                    totals[(target, group, name)] += z
                    areas.setdefault((target, group, name), np.zeros(4))
                    areas[(target, group, name)] += a
        if i % 25 == 0:
            print(f"{i + 1}/{len(files)}", flush=True)
    result = {}
    for (target, group, name), z in sorted(totals.items()):
        o = areas[(target, group, name)]
        result.setdefault(target, {}).setdefault(group, {})[name] = scores(z) | {
            "areas": int(o[0]), "areas_found": round(o[1] / max(o[0], 1), 3), "false_areas_per_site": round(o[2] / o[3], 2), "sites": int(o[3])}
    counts = {}
    for p in files:
        counts[p.parent.name] = counts.get(p.parent.name, 0) + 1
    out = {"sites": counts, "thresholds": {"new construction model": THRESHOLD_OLD, "new roofs model": THRESHOLD_NEW}, "results": result}
    (W / "models/world_test.json").write_text(json.dumps(out, indent=1))
    for target, groups in result.items():
        print(f"\n== {target}")
        for group, models in groups.items():
            print(f"  {group:40s} " + " | ".join(f"{n}: F1 {v['f1']:.2f} (P {v['precision']:.2f}, R {v['recall']:.2f}), areas found {v['areas_found']:.2f} of {v['areas']}, false {v['false_areas_per_site']:.1f}/site"
                                                  for n, v in models.items()))


if __name__ == "__main__":
    main()
