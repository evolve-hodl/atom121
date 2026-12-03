"""Measure tank detection in ports that no model saw during training, and compare methods.

The threshold is chosen on the validation strip of Antwerp and Hamburg, never on the test ports.
Comparison with OpenStreetMap: whatever is missing there counts as a false alarm here. The precision is therefore probably understated.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import rasterio

W = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(W), str(W / "training")]
import tank_data as t  # noqa: E402
from atom import tanks  # noqa: E402

PIXEL = 0.6


def iou(a, b) -> float:
    o = np.floor(np.minimum(a.min(0), b.min(0))) - 2
    n = np.ceil(np.maximum(a.max(0), b.max(0)) - o).astype(int) + 3
    m = [cv2.fillPoly(np.zeros(n[::-1], np.uint8), [np.round(u - o).astype(np.int32)], 1) for u in (a, b)]
    return (m[0] & m[1]).sum() / max((m[0] | m[1]).sum(), 1)


def compare(findings, target, bound=0.5) -> dict:
    free, hits, pairs = set(range(len(target))), 0, []
    centers = np.array([s.mean(0) for s in target]).reshape(-1, 2)
    missing = []
    for f in sorted(findings, key=lambda x: -x["confidence"]):
        near = [i for i in np.argsort(np.abs(centers - f["outline"].mean(0)).sum(1))[:4] if i in free] if len(target) else []
        w = [(iou(f["outline"], target[i]), i) for i in near]
        if w and max(w)[0] >= bound:
            q, i = max(w)
            free.remove(i)
            hits += 1
            d = [np.sqrt(4 * cv2.contourArea(u.astype(np.float32)) / np.pi) * PIXEL for u in (f["outline"], target[i])]
            pairs.append((q, abs(d[0] - d[1])))
        else:
            missing.append(f)
    return {"hits": hits, "false_alarm": len(findings) - hits, "missed": len(free), "pairs": pairs, "missing_list": missing}


def grip(e: list[dict]) -> dict:
    tp, fp, fn = (sum(x[k] for x in e) for k in ("hits", "false_alarm", "missed"))
    p = [q for x in e for q in x["pairs"]]
    a, b = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"precision": round(a, 3), "recall": round(b, 3), "f1": round(2 * a * b / max(a + b, 1e-9), 3),
            "coverage_iou": round(float(np.mean([q for q, _ in p])), 3) if p else 0, "diameter_error_m": round(float(np.median([d for _, d in p])), 2) if p else 0, "tanks": tp + fn}


def visible(u, image) -> bool:
    x, y = np.round(u.mean(0)).astype(int)
    return 40 < x < image.shape[1] - 40 and 40 < y < image.shape[0] - 40 and (image[y - 30:y + 30, x - 30:x + 30] > 0).mean() > 0.95


if __name__ == "__main__":
    val = [(cv2.imread(str(p), 0), [np.array(z.split()[1:], float).reshape(-1, 2) * 640 for z in (t.Z / f"yolo/labels/val/{p.stem}.txt").read_text().splitlines()])
           for p in sorted((t.Z / "yolo/images/val").glob("*.png"))]
    result = {}
    for v in tanks.METHOD_OF:
        findings = [[{"confidence": c, "outline": u} for c, _, u in tanks.METHOD_OF[v](b, 0.1)] for b, _ in val]
        curve = {s: grip([compare([f for f in fs if f["confidence"] >= s], so) for fs, (_, so) in zip(findings, val)]) for s in np.round(np.arange(0.15, 0.9, 0.05), 2)}
        s = max(curve, key=lambda k: curve[k]["f1"])
        print(v, "threshold", s, "validation strip", curve[s], flush=True)
        result[v] = {"threshold": float(s), "validation_strip": curve[s], "test": {}}
    every = {v: [] for v in result}
    for port in t.TEST:
        part = {v: [] for v in result}
        for p in sorted(t.Z.glob(f"{port}_*.tif")):
            with rasterio.open(p) as q:
                image = tanks.stretch(q.read(1))
                target = [u for u in t.tanks(port, q) if visible(u, image)]
            for v in result:
                findings = [f for f in tanks.find(image, v, result[v]["threshold"]) if np.sqrt(4 * cv2.contourArea(f["outline"].astype(np.float32)) / np.pi) * PIXEL >= t.MIN_DIAMETER and visible(f["outline"], image)]
                r = compare(findings, target)
                part[v].append(r)
                if v == "combined":
                    np.save(t.Z / f"missing_{p.stem}.npy", np.array([f["outline"].mean(0) for f in r["missing_list"]]))
        for v in result:
            result[v]["test"][port] = grip(part[v])
            every[v] += part[v]
            print("TEST", port, v, result[v]["test"][port], flush=True)
    for v in result:
        result[v]["overall"] = grip(every[v])
        print("TEST total", v, result[v]["overall"], flush=True)
    (W / "models/tanks.json").write_text(json.dumps(result, indent=1))
