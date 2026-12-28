"""Chooses the thresholds of the worldwide network in the app and measures it at the places checked by eye, alone and together with the trees.

  .venv-train/bin/python training/construction_network_test.py [PLACES] [EVIDENCE.npz] [RUNNING.npz]      the same files as for combined_test.py

Needs the exported network (export_for_app.py) and the finished trees (combined_test.py). The results fit exactly these two and go to
models/new_construction_network.json. Before that the app does not use the network. Everything is measured with the code of the app.

What the thresholds are for is explained in atom/construction_network.py. How they are chosen:
  trees      the one they have in the app
  developed  like that of the trees, see place_scores.py
  building   the lowest one that marks no more false areas per place than the trees do. Newly developed land cannot be the measure, because this output
             does not know roads, building sites and solar parks
  together   like that of the trees
For a fair verdict every place gets all of them from the other places.

In a way of use where both together do worse than the trees alone (F1 more than 0.01 lower, its 95 % range entirely below 0, or more than one more false
area per place), the network gets no thresholds and has no say in the app.

The other sources of the worldwide test play no part in the choice, like in combined_test.py. They are measured last, with the finished thresholds.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

W = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(W), str(W / "training")]
from atom import combined as c, construction_network as network, model  # noqa: E402
from place_scores import CLOSE, THRESHOLDS, answers, average, choose, combined_layers, counts, difference, fair, network_maps, seen, summary, world_places  # noqa: E402
from world_change_layers import load_evidence  # noqa: E402

DEFAULT = [W / "data" / p for p in ("world_test", "world_test/evidence.npz", "world_test/evidence_running_year.npz")]
PLACES, EVIDENCE, RUNNING = [Path(a) for a in sys.argv[1:4]] + DEFAULT[len(sys.argv[1:4]):]
WAYS = list(c.THRESHOLD)
JUDGES = ["trees", *network.OUTPUTS]
FALSE = 2  # column of counts() with the false areas


def known(way, now, before):
    """What there is besides the images. now and before: evidence at the time of the test, and as if the last year was still running."""
    return before if way == "running year" else (None, *now[1:]) if way == "without change" and now else now


def ask_trees(job) -> list[np.ndarray]:
    """What the trees say at a place, for every way of use."""
    path, *evidence = job
    c.THREADS = 1
    d = np.load(path)
    return [(c.running_year if way == "running year" else c.probability)(combined_layers(d, known(way, *evidence)), seen(d)) for way in WAYS]


def ask_network(job, ways=WAYS) -> list[list[np.ndarray]]:
    """Its two outputs at a place, for these ways of use."""
    path, *evidence = job
    d = np.load(path)
    return [network_maps(d, known(way, *evidence), way == "running year") for way in ways]


def alone(_, building, developed, thresholds) -> np.ndarray:
    return network.either(building, developed, thresholds)


def count(job) -> np.ndarray:
    p, building, developed, ok = job
    return counts(p, building, developed, ok)


def pick(z: list[np.ndarray], places=slice(None)) -> tuple[float, ...]:
    """Thresholds of the three judges, chosen at some of the places. z: counts of each judge, (places, thresholds, 9)."""
    trees, building, developed = (v[places] for v in z)
    too_many = np.flatnonzero(building[:, :, FALSE].mean(0) > trees[:, choose(trees), FALSE].mean())
    enough = min(too_many.max(initial=-1) + 1, len(THRESHOLDS) - 1)
    return tuple(float(THRESHOLDS[i]) for i in (choose(trees), enough, choose(developed)))


def fair_together(z: list[np.ndarray], joined, seeds: int = 20) -> list[np.ndarray]:
    """Like fair(), with the same splits, for the joint verdict. joined: thresholds of the three judges -> counts of all places."""
    runs, n = [], len(z[0])
    for seed in range(seeds):
        fold, run = np.random.default_rng(seed).permutation(n) % 5, np.zeros((n, z[0].shape[-1]))
        for k in range(5):
            here = fold == k
            v = joined(pick(z, ~here))
            run[here] = v[here, choose(v[~here])]
        runs.append(run)
    return runs


def other_sources(jobs: dict, judged, limits: dict) -> dict:
    """Both together where a register or a map of buildings is the answer. judged: what the trees say at each place, limits: the thresholds of every way of
    use in which the network has a say."""
    found = {}
    for (name, job), trees in zip(jobs.items(), judged):
        d, ways = np.load(job[0]), found.setdefault(name.split("/")[0], {way: [] for way in limits})
        for (way, t), maps in zip(limits.items(), ask_network(job, list(limits))):
            ways[way].append(counts(network.together(trees[WAYS.index(way)], *maps, t), *answers(d), seen(d)[0], [t["together"]])[0])
    return {source: {way: summary(np.stack(z)) for way, z in ways.items()} for source, ways in found.items()}


def main():
    info, evidence, running = network.info(), load_evidence(EVIDENCE), load_evidence(RUNNING)
    if not (c.available() and info and evidence):
        sys.exit("The exported network, the trees or the evidence files are missing, see above.")
    trees = json.loads((model.FOLDER / f"{c.NAME}.json").read_text())
    places = {name: (p, *e) for p, name, *e in world_places(PLACES, evidence, running)}
    jobs = {name: job for name, job in places.items() if name.startswith("visual/")}
    others = {name: job for name, job in places.items() if name not in jobs}
    groups = {"all places": slice(None)}
    if (PLACES / "overlap.json").exists():  # world_test_overlap.py
        near = json.loads((PLACES / "overlap.json").read_text())["near"]
        groups["far from the training of the old models"] = np.array([n not in near for n in jobs])
    test = {"thresholds": {}, "checked by eye": {g: {} for g in groups}, "network alone": {}, "more than the trees alone": {}}
    info |= {"trees": c.fingerprint(), "thresholds": {}, "test": test, "trained_on": "Kaggle, so what it says is for non-commercial use only"}
    with ProcessPoolExecutor() as pool:
        first, second, right = list(pool.map(ask_trees, jobs.values())), [], []
        for path, *e in jobs.values():
            d = np.load(path)
            right.append((*answers(d), seen(d)[0]))
            second.append(ask_network((path, *e)))
            if len(second) % 20 == 0:
                print(f"{len(second)} of {len(jobs)} places", flush=True)
        for w, way in enumerate(WAYS):
            judged = [(a[w], *b[w]) for a, b in zip(first, second)]
            z = [np.stack(list(pool.map(count, ((v[k], *r) for v, r in zip(judged, right)), chunksize=4))) for k in range(len(JUDGES))]

            @lru_cache(None)
            def joined(limits, join):
                t = dict(zip(JUDGES, limits))
                return np.stack(list(pool.map(count, ((join(*v, t), *r) for v, r in zip(judged, right)), chunksize=4)))
            t = dict(zip(JUDGES, pick(z))) | {"trees": trees[c.THRESHOLD[way]]}
            t["together"] = float(THRESHOLDS[choose(joined(tuple(t.values()), network.together))])
            both, before = fair_together(z, lambda limits: joined(limits, network.together)), fair(z[0])
            more = test["more than the trees alone"][way] = difference(both, before)
            helps = more["f1"][0] >= -CLOSE and more["f1"][2] >= 0 and more["false_areas_per_place"][0] <= 1
            if helps:
                info["thresholds"][way] = t
            test["thresholds"][way] = t["together" if helps else "trees"]
            for g, group in groups.items():
                test["checked by eye"][g][way] = average(both if helps else before, group)
            print(way, t, "" if helps else "the trees do better alone", "\n  trees  ", average(before), "\n  both   ", average(both), "\n  more   ", more, flush=True)
            if way == "all data":
                single = fair_together(z, lambda limits: joined(limits, alone))
                test["network alone"] = {g: average(single, group) for g, group in groups.items()}
                print("  network", average(single), "\n  network minus trees", difference(single, before), flush=True)
        test["other sources"] = other_sources(others, pool.map(ask_trees, others.values()), info["thresholds"])
        for source, ways in test["other sources"].items():
            print(source, ways, flush=True)
    test["two models"] = list(info["thresholds"])
    info.pop("construction sites", None)  # measured with other thresholds, construction_sites_test.py comes next
    for g in groups:  # the older models, measured at the same places
        test["checked by eye"][g] = trees["test"]["checked by eye"][g] | test["checked by eye"][g]
    for source, ways in test["other sources"].items():
        test["other sources"][source] = trees["test"]["other sources"].get(source, {}) | ways
    (model.FOLDER / f"{network.NAME}.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
