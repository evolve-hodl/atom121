"""Measures the small combined model (atom/combined.py) on the worldwide test and chooses its thresholds.

  combined_test.py [PLACES] [EVIDENCE.npz] [RUNNING.npz] [OLD]      results go to models/new_construction_combined.json

PLACES    data/world_test/<source>/*.npz (world_test.py and the places checked by eye): up to three images per year and the answers
EVIDENCE  the same places in the file of world_change_evidence.py
RUNNING   the same places as if the last year was still running: embeddings only until the year before, night light only until two years before
          ("lat_lon.npz 2018 2022 2021" in the list for world_change_evidence.py)
OLD       data/world_test_predictions, the stored results of the two existing models, for comparison (second_opinion_test.py explains the format)

How the thresholds are chosen at the 116 places checked by eye and judged fairly: place_scores.py. The other sources play no part in the choice.
The counts of every place are kept in data/world_test_counts, so that world_change_evaluate.py can compare the large models with this one.
No place lies within 10 km of a training window of this model. For the comparison only places count that are far from the training of the old models too.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

W = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(W), str(W / "training")]
from atom import combined as c, model  # noqa: E402
from place_scores import COUNTS, THRESHOLDS, answers, average, choose, counts, fair, keep, summary, sun  # noqa: E402
from second_opinion_test import MODELS as OLD_MODELS  # noqa: E402
from world_change_layers import load_evidence  # noqa: E402

DEFAULT = [W / "data" / p for p in ("world_test", "world_test/evidence.npz", "world_test/evidence_running_year.npz", "world_test_predictions")]
PLACES, EVIDENCE, RUNNING, OLD = [Path(a) for a in sys.argv[1:5]] + DEFAULT[len(sys.argv[1:5]):]
WAYS = {"all data": (), "running year": (), "without change": ("change",), "Sentinel-2 only": ("change", "night")}  # what is taken away


def place(job):
    path, evidence, running, old, limits = job
    d = np.load(path)
    lat, lon, n = float(d["lat"]), float(d["lon"]), min(len(d["before"]), len(d["after"]))
    before, after = d["before"].astype(np.float32), d["after"].astype(np.float32)
    shape = before.shape[2:]

    def pairs_with(moved, night, centre):
        changes, nights = c.change(moved, shape), c.night(night, centre, lat, shape)
        return [c.layers(before[k], after[k], c.light(sun(d, "before", k), sun(d, "after", k), str(d["dates_before"][k]), str(d["dates_after"][k]), lat), nights, changes) for k in range(n)]
    pairs = pairs_with(*evidence)
    valid = [~np.isnan(before[k]).any(0) & ~np.isnan(after[k]).any(0) for k in range(n)]
    ok, (building, developed) = valid[0], answers(d)
    edges = dict(zip(c.GROUPS, np.cumsum([0, *c.GROUPS.values()])))
    out = {"running year": counts(c.running_year(pairs_with(*running), valid), building, developed, ok)}
    for name, without in WAYS.items():
        if name in out:
            continue
        for group in without:
            for x in pairs:
                x[edges[group]:edges[group] + c.GROUPS[group]] = np.nan
        out[name] = counts(c.probability(pairs, valid), building, developed, ok)
    if old:
        with np.load(old) as o:
            out |= {name: counts(o[key] / 200, building, developed, ok, [limits[limit]]) for name, (key, limit) in OLD_MODELS.items() if key in o.files}
    return str(d["source"]), f"{path.parent.name}/{path.name}", out


def main():
    evidence, running = load_evidence(EVIDENCE), load_evidence(RUNNING)
    meta = json.loads(next(OLD.rglob("meta.json")).read_text()) if OLD.exists() else {"near": []}
    old = {f"{p.parent.name}/{p.name}": p for p in OLD.rglob("*.npz")} if OLD.exists() else {}
    jobs = []
    for p in sorted(PLACES.glob("*/*.npz")):
        with np.load(p) as d:
            key = next((k for k in (p.name, f"{float(d['lat']):.4f}_{float(d['lon']):.4f}.npz") if k in evidence and k in running), None)
        if key:
            jobs.append((p, evidence[key], running[key], old.get(f"{p.parent.name}/{p.name}"), meta))
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(place, jobs, chunksize=2))
    keep(COUNTS / f"{c.NAME}.npz", [r[1] for r in results], {way: [r[2][way] for r in results] for way in WAYS})
    eye = [r for r in results if r[0] == "visual"]
    far = np.array([key not in meta["near"] for _, key, _ in eye])
    report = {"thresholds": {}, "checked by eye": {}, "other sources": {}}
    for way in WAYS:
        z = np.stack([r[2][way] for r in eye])
        report["thresholds"][way] = float(THRESHOLDS[choose(z)])
        runs = fair(z)
        for name, group in (("all places", slice(None)), ("far from the training of the old models", far)):
            report["checked by eye"].setdefault(name, {})[way] = average(runs, group)
    for name in OLD_MODELS:
        if all(name in r[2] for r in eye):
            z = np.stack([r[2][name][0] for r in eye])
            report["checked by eye"]["all places"][name], report["checked by eye"]["far from the training of the old models"][name] = summary(z), summary(z[far])
    for source in sorted({r[0] for r in results} - {"visual"}):
        group = [r for r in results if r[0] == source]
        report["other sources"][source] = {way: summary(np.stack([r[2][way][int(np.abs(THRESHOLDS - report["thresholds"][way]).argmin())] for r in group])) for way in WAYS}
        both = [r for r in group if all(m in r[2] for m in OLD_MODELS)]
        report["other sources"][source] |= {name: summary(np.stack([r[2][name][0] for r in both])) for name in OLD_MODELS if both}
    (model.FOLDER / f"{c.NAME}.json").write_text(json.dumps({
        "threshold": report["thresholds"]["all data"], "threshold_running_year": report["thresholds"]["running year"],
        "threshold_without_change": report["thresholds"]["without change"], "test": report,
        "inputs": list(c.GROUPS), "models": len(c._trees()), "training_windows": 928, "years": [2018, 2023], "trained_on": "CPU, not on Kaggle",
        "data": "Sentinel-2 (Copernicus), Impact Observatory annual land cover (CC BY 4.0), Global Forest Change (Hansen/UMD, CC BY 4.0), Global Renewables Watch (Microsoft, MIT), "
                "AlphaEarth Foundations Satellite Embedding (Google and Google DeepMind, CC BY 4.0), VIIRS night light (World Bank Light Every Night, CC BY 4.0)"}, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
