"""Compares the worldwide models (world_change_training.py) with each other and with the small combined model at the places of the worldwide test.

  .venv-train/bin/python training/world_change_evaluate.py [MODEL.pt ...]      without names: every models/world_change*_sentinel2.pt
  results: models/world_change_evaluation.json, and the counts of every place in data/world_test_counts

This decides which training goes on, and later whether the result replaces the model in the app. The rules, fixed before the runs they judge:
  a change of the training stays only if the F1 for newly developed land rises and the 95 % range of the difference lies above 0 at the places checked by eye
  the long run follows only if the short one is, alone, at least as good as the combined model there (far from the training of the old models: F1 0.765)

Every model is used as the app would use it: without radar, averaged over up to three image pairs of the same season, and a little blurred like the
combined model. A place counts as new where the output "building" or the output "developed" says so. The output "cleared" is left out: it never learned
anything (F1 0.01), and counting it changes nothing. Ways of use that are compared:
  all data            everything the model was trained for
  running year        the embeddings end a year before the last image and the night light two years before (atom/combined.py, running_year)
  one image pair      shows what averaging is worth
"..._with_combined" is the mean of the model and the combined model of the app.

Needs data/world_test (places), data/world_test/evidence.npz and evidence_running_year.npz (made by world_change_evidence.py), and the combined model.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

W = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(W / "training"), str(W)]
from atom import combined  # noqa: E402
from loop import DEVICE, full  # noqa: E402
from new_buildings_training import new_net  # noqa: E402
from place_scores import COUNTS, THRESHOLDS, answers, average, choose, combined_layers, counts, difference, fair, keep, seen, summary, sun  # noqa: E402
from world_change_layers import evidence_input, load_evidence  # noqa: E402
from world_change_training import WorldChange, day_of_year, light_input, predict, side_input  # noqa: E402

D = W / "data/world_test"
EVIDENCE, RUNNING = D / "evidence.npz", D / "evidence_running_year.npz"
OUT = W / "models/world_change_evaluation.json"


def load(path: Path):
    info = json.loads(path.with_suffix(".json").read_text())
    land_cover, _, _ = new_net()
    net = WorldChange(land_cover.net, tuple(info["extra_inputs"]))
    net.load_state_dict(full(torch.load(path, map_location="cpu", weights_only=True)))
    return net.to(DEVICE).eval(), *(np.array(info[k], np.float32)[:, None, None] for k in ("mean", "std")), info


def place(model, d, evidence, running) -> tuple[dict, dict]:
    """Way of use -> counts() of one place, for the model alone and for its mean with the combined model."""
    net, m, s, info = model
    extra, lat = tuple(info["extra_inputs"]), float(d["lat"])
    before, after = d["before"].astype(np.float32), d["after"].astype(np.float32)
    shape, valid = before.shape[2:], np.stack(seen(d))

    def new(layers, pairs=len(valid)):
        """Probability of new construction, averaged over the image pairs that show a pixel."""
        total = np.zeros(shape, np.float32)
        for k in range(pairs):
            light = light_input(sun(d, "before", k), sun(d, "after", k), day_of_year(d["dates_before"][k]), day_of_year(d["dates_after"][k]), shape)
            building, developed, _ = predict(net, before[k], after[k], side_input(None, {"light": light, "evidence": layers}, shape, extra), m, s)
            total += np.where(valid[k], np.maximum(building, developed), 0)
        return combined.smooth(total / np.maximum(valid[:pairs].sum(0), 1), valid[:pairs].any(0))
    ways = {"all data": new(evidence_input(evidence, lat, shape)), "one image pair": new(evidence_input(evidence, lat, shape), 1)}
    if "evidence" in extra:
        old = evidence_input(running, lat, shape)
        images_only = old.copy()
        images_only[4:] = 0  # the change of the embeddings, 0 = unknown
        ways["running year"] = np.maximum(new(old), new(images_only))
    else:
        ways["running year"] = ways["all data"]
    both = {"all data": combined.probability(combined_layers(d, evidence), valid), "running year": combined.running_year(combined_layers(d, running), valid)}
    building, developed = answers(d)
    count = lambda p: counts(p, building, developed, valid[0])
    return {way: count(p) for way, p in ways.items()}, {way: count((p + ways[way]) / 2) for way, p in both.items()}


def measure(path: Path):
    """Counts for all places, kept in COUNTS. Done again only if the model is newer."""
    targets = COUNTS / f"{path.stem}.npz", COUNTS / f"{path.stem}_with_combined.npz"
    if all(t.exists() and t.stat().st_mtime > path.stat().st_mtime for t in targets):
        return
    model, evidence, running = load(path), load_evidence(EVIDENCE), load_evidence(RUNNING)
    if not evidence:
        sys.exit(f"{EVIDENCE} is missing, see world_change_evidence.py")
    names, ways, files = [], ({}, {}), sorted(D.glob("*/*.npz"))
    for i, p in enumerate(files, 1):
        d = np.load(p)
        key = next((k for k in (p.name, f"{float(d['lat']):.4f}_{float(d['lon']):.4f}.npz") if k in evidence and k in running), None)
        if key:
            names.append(f"{p.parent.name}/{p.name}")
            for all_places, here in zip(ways, place(model, d, evidence[key], running[key])):
                for way, z in here.items():
                    all_places.setdefault(way, []).append(z)
        if i % 50 == 0:
            print(f"{path.stem}: {i}/{len(files)}", flush=True)
    for target, w in zip(targets, ways):
        keep(target, names, w)


def compare() -> dict:
    """All models in COUNTS at the places that every one of them has seen."""
    stored = {p.stem: dict(np.load(p)) for p in sorted(COUNTS.glob("*.npz"))}
    names = sorted(set.intersection(*(set(map(str, v["names"])) for v in stored.values())))
    rows = {k: [list(map(str, v["names"])).index(n) for n in names] for k, v in stored.items()}
    source = np.array([n.split("/")[0] for n in names])
    near = set(json.loads((D / "overlap.json").read_text())["near"]) if (D / "overlap.json").exists() else set()
    far = np.array([n not in near for n in names])[source == "visual"]
    out, runs = {"places": {s: int((source == s).sum()) for s in np.unique(source)}, "models": {}, "differences": {}}, {}
    for name, v in stored.items():
        for way in ("all data", "running year", "one image pair"):
            if way not in v:
                continue
            z = v[way][rows[name]].astype(float)
            runs[name, way] = fair(z[source == "visual"])
            t = choose(z[source == "visual"])
            out["models"].setdefault(name, {})[way] = {"threshold": float(THRESHOLDS[t]), "checked by eye": average(runs[name, way]), "far from the training of the old models": average(runs[name, way], far),
                                                       **{s: summary(z[source == s][:, t]) for s in np.unique(source) if s != "visual"}}
    for way in ("all data", "running year"):
        here = [n for n, w in runs if w == way]
        out["differences"][way] = {f"{a} minus {b}": difference(runs[a, way], runs[b, way]) for i, a in enumerate(here) for b in here[:i]}
    return out


def main():
    paths = [Path(a) for a in sys.argv[1:]] or sorted((W / "models").glob("world_change*_sentinel2.pt"))
    if not paths:
        sys.exit("There is no models/world_change*_sentinel2.pt yet.")
    for p in paths:
        measure(p)
    out = compare()
    OUT.write_text(json.dumps(out, indent=1))
    line = lambda v: f"found {v['areas_found']:.2f}, false {v['false_areas_per_place']:5.1f}/place, F1 {v['f1']:.3f}"
    for name, ways in out["models"].items():
        for way, v in ways.items():
            print(f"{name:42s} {way:15s} " + " | ".join(f"{k}: {line(e)}" for k, e in v.items() if isinstance(e, dict)))
    for way, pairs in out["differences"].items():
        for name, v in pairs.items():
            print(f"{way}: {name}: " + ", ".join(f"{k} {a:+.3f} [{b:+.3f} to {c:+.3f}]" for k, (a, b, c) in v.items()))


if __name__ == "__main__":
    main()
