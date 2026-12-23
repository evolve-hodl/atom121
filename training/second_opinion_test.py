"""What the second opinion (atom/second_opinion.py) is worth: false alarms and hits of the existing models, with and without it.

  python training/second_opinion_test.py [folder] [evidence.npz]      results go to models/second_opinion.json

Needs no graphics card and no model, only the stored predictions of the worldwide test: data/world_test_predictions/<source>/<place>.npz with
p_old and p_roofs (probability x 200, uint8), ok, building, developed, lat, lon, source, years, and meta.json with both thresholds and the list
"near" (places close to a training place, left out here). The change of the embeddings comes from evidence.npz (world_change_evidence.py), or is
loaded place by place as in the app.

The limit is chosen on four fifths of the places checked by eye and applied to the last fifth, in turns, so no place judges a limit it helped to
choose. The other sources (official and open building data) play no part in the choice.
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

W = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(W))
from atom import second_opinion as so  # noqa: E402

D = Path(sys.argv[1]) if len(sys.argv) > 1 else W / "data/world_test_predictions"
MODELS = {"new construction model": ("p_old", "threshold_old"), "new roofs model": ("p_roofs", "threshold_roofs")}
EVIDENCE = Path(sys.argv[2]) if len(sys.argv) > 2 else None
LIMITS = np.round(np.arange(0, 0.41, 0.01), 2)
KEEP = 0.98  # share of the hits that the chosen limit has to keep on the places it is chosen on
RADIUS = 1.28


def areas(pred, y, ok, c):
    """One place: labelled areas, their pixels, and every predicted area with its change, size, whether it touches something new or unknown,
    the labelled areas it finds, and its right and wrong pixels."""
    n, label = cv2.connectedComponents(((y == 1) & ok).astype(np.uint8), connectivity=8)
    m, number, stats, _ = cv2.connectedComponentsWithStats((pred & ok).astype(np.uint8), connectivity=8)
    out = []
    for k in range(1, m):
        here = number == k
        v = c[here & np.isfinite(c)]
        found = set(np.unique(label[here]).tolist()) - {0}
        out.append((float(np.quantile(v, so.SHARE)) if len(v) else -1.0, int(stats[k, cv2.CC_STAT_AREA]), bool(((y[here] == 1) | (y[here] == 255)).any()), found,
                    int((y[here] == 1).sum()), int((y[here] == 0).sum())))
    return n - 1, int(((y == 1) & ok).sum()), out


def count(place, limit):
    """Labelled areas, found, false areas of at least 5 pixels, right pixels, wrong pixels, new pixels."""
    n, new, found = place
    kept = [a for a in found if limit == 0 or a[0] > limit]
    return np.array([n, len(set().union(*(a[3] for a in kept))) if kept else 0, sum(a[1] >= 5 and not a[2] for a in kept), sum(a[4] for a in kept), sum(a[5] for a in kept), new], float)


def summary(z) -> dict:
    n, f, false, tp, fp, new = z.sum(0)
    return {"areas_found": round(f / max(n, 1), 3), "false_areas_per_place": round(false / len(z), 2), "pixel_f1": round(2 * tp / max(tp + fp + new, 1), 3),
            "km2_error_per_place": round(float(np.abs(z[:, 3] + z[:, 4] - z[:, 5]).mean()) * 1e-4, 3), "areas": int(n), "places": len(z)}


def stored_changes() -> dict:
    if EVIDENCE is None:
        return {}
    with np.load(EVIDENCE) as d:
        return {str(n): np.where(c == 255, np.nan, c / 200) for n, c in zip(d["names"], d["change"])}


def load(path, stored):
    d = np.load(path, allow_pickle=False)
    c = stored.get(path.name)
    if c is None:
        c = so.change(float(d["lat"]), float(d["lon"]), RADIUS, *(int(v) for v in d["years"]))
    return path, {k: d[k] for k in d.files}, None if c is None else so.to_grid(c, d["ok"].shape)


def main():
    meta = json.loads(next(D.rglob("meta.json")).read_text())
    near = set(meta["near"])
    files = [p for p in sorted(D.rglob("*.npz")) if f"{p.parent.name}/{p.name}" not in near]
    stored = stored_changes()
    with ThreadPoolExecutor(6) as pool:
        places = [p for p in pool.map(lambda f: load(f, stored), files) if p[2] is not None and np.isfinite(p[2]).any()]
    print(len(places), "of", len(files), "places with embeddings", flush=True)
    result = {"limit": so.LIMIT, "metres": so.METRES, "keep": KEEP, "results": {}}
    for name, (key, threshold) in MODELS.items():
        for source in sorted({str(d["source"]) for _, d, _ in places}):
            group = [(d, c) for _, d, c in places if str(d["source"]) == source and key in d]
            for target in ("building", "developed"):
                truth = [np.where(d[target] == 2, 1, d[target]) for d, _ in group]
                if not any((t == 1).any() for t in truth):
                    continue
                table = [areas(d[key] > meta[threshold] * 200, t, d["ok"], c) for (d, c), t in zip(group, truth)]
                counts = np.stack([[count(p, q) for p in table] for q in LIMITS])  # limit, place, 6
                r = {"without": summary(counts[0]), "with": summary(counts[np.abs(LIMITS - so.LIMIT).argmin()])}
                if source == "visual" and target == "building":  # honest estimate: limit chosen on other places
                    runs = []
                    for seed in range(20):
                        fold = np.random.default_rng(seed).permutation(len(table)) % 5
                        pick = np.zeros(len(table), int)
                        for k in range(5):
                            z = counts[:, fold != k].sum(1)
                            pick[fold == k] = np.flatnonzero(z[:, 1] >= KEEP * z[0, 1]).max()
                        runs.append(summary(counts[pick, np.arange(len(table))]))
                    r["limit_chosen_on_other_places"] = {k: round(float(np.mean([v[k] for v in runs])), 3) for k in ("areas_found", "false_areas_per_place", "pixel_f1", "km2_error_per_place")}
                    z = counts.sum(1)
                    r["limit_from_all_places"] = float(LIMITS[np.flatnonzero(z[:, 1] >= KEEP * z[0, 1]).max()])
                result["results"].setdefault(name, {})[f"{source}, {target}"] = r
                print(f"{name:24s} {source + ', ' + target:28s}", " | ".join(f"{k}: {v}" for k, v in r.items()), flush=True)
    (W / "models/second_opinion.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
