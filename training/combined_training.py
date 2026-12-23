"""Trains the small combined model of atom/combined.py: Sentinel-2, sun and season, night light and the change of the AlphaEarth embeddings.

  combined_training.py samples WINDOWS EVIDENCE.npz TABLE.npz      takes pixels out of all windows, with everything the model sees
  combined_training.py train TABLE.npz                             three models -> models/new_construction_combined.npz
Then training/combined_test.py measures it and writes models/new_construction_combined.json with the thresholds.

No graphics card, a few minutes. Needs catboost (Apache 2.0) for training only, the app reads the trees with NumPy.

WINDOWS    folder with windows as world_change_data.py builds them. Learned is "new" = developed or cleared against everything else.
           An optional layer "other" marks land that changed in another way (forest cut, new water, new fields): those pixels are taken more often,
           because they are the ones that are easily mistaken for construction.
EVIDENCE   made for the same windows by world_change_evidence.py
Answers are checked as in the large training: new without any change of the embeddings is not used (world_change_layers.NO_CHANGE).
Night light and change are left out at random, window by window, so the model also learns to do without them.

The model in use learned from 928 windows of 2018 and 2023 on all continents, read from the AWS copies of the same sources (Sentinel-2, Impact
Observatory land cover, Hansen forest loss, Global Renewables Watch solar parks). All places of the worldwide test are at least 10 km away.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

W = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(W), str(W / "training")]
from atom import combined as c, model  # noqa: E402
from world_change_layers import LEFT_OUT, NO_CHANGE, enlarge, load_evidence  # noqa: E402

TAKE = {"nothing": 260, "new": 260, "other": 200}  # pixels per window at most
MODELS = 3
SETTINGS = dict(iterations=700, depth=6, learning_rate=0.08, l2_leaf_reg=10, border_count=64, rsm=0.4, bootstrap_type="Bernoulli", subsample=0.6,
                eval_metric="PRAUC", early_stopping_rounds=60, verbose=False, allow_writing_files=False)


def sample(job):
    """Some pixels of one window: (pixels, features), answer 0 or 1, weight, and whether each new pixel is confirmed."""
    path, evidence = job
    d = np.load(path)
    if evidence is None:
        return None
    moved, night, centre = evidence
    before, after, lat, lon = d["before"][0].astype(np.float32), d["after"][0].astype(np.float32), float(d["lat"]), float(d["lon"])
    shape = before.shape[1:]
    ok = ~np.isnan(before).any(0) & ~np.isnan(after).any(0) & np.isfinite(enlarge(moved, shape))
    new, known = (d["developed"] == 1) | (d["cleared"] == 1), (d["developed"] != 255) & (d["cleared"] != 255)
    other = (d["other"] == 1) if "other" in d.files else np.zeros(shape, bool)
    kind = np.where(~ok | ~known, "", np.where(new, "new", np.where(other, "other", "nothing")))
    z = np.random.default_rng(abs(hash((round(lat, 4), round(lon, 4)))))
    at, weight = [], []
    for k, n in TAKE.items():
        found = np.flatnonzero(kind == k)
        if len(found):
            at.append(z.choice(found, min(len(found), n), False))
            weight += [len(found) / len(at[-1])] * len(at[-1])
    if not at:
        return None
    at = np.concatenate(at)
    x = c.layers(before, after, c.light(d["sun_before"][0], d["sun_after"][0], str(d["dates_before"][0]), str(d["dates_after"][0]), lat),
                 c.night(night, centre, lat, shape), c.change(moved, shape))
    return x.reshape(len(x), -1)[:, at].T, new.ravel()[at], np.array(weight, np.float32), enlarge(moved, shape).ravel()[at], (int(lat // 3), int(lon // 3))


def samples(windows, evidence, table):
    evidence, files = load_evidence(evidence), sorted(Path(windows).glob("*.npz"))
    with ProcessPoolExecutor() as pool:
        rows = [r for r in pool.map(sample, [(p, evidence.get(p.name)) for p in files], chunksize=8) if r]
    n = [len(r[0]) for r in rows]
    np.savez_compressed(table, x=np.concatenate([r[0] for r in rows]), new=np.concatenate([r[1] for r in rows]), weight=np.concatenate([r[2] for r in rows]),
                        moved=np.concatenate([r[3] for r in rows]), window=np.repeat(np.arange(len(n)), n), cell=np.array([r[4] for r in rows]))
    print(f"{len(n)} of {len(files)} windows, {sum(n)} pixels, {sum(int(r[1].sum()) for r in rows)} of them new", flush=True)


def trees_of(fitted) -> dict:
    """The trees of a CatBoost model as plain arrays: question k of tree t is "feature[t, k] > border[t, k]?", the answers are the bits of the leaf."""
    path = W / "models" / f".{c.NAME}.part.json"
    fitted.save_model(str(path), format="json")
    d = json.loads(path.read_text())
    path.unlink()
    column = {f["flat_feature_index"]: f["flat_feature_index"] for f in d["features_info"]["float_features"]}
    n, depth = len(d["oblivious_trees"]), max(len(t["splits"]) for t in d["oblivious_trees"])
    feature, border, leaf = np.zeros((n, depth), np.int16), np.full((n, depth), np.inf, np.float32), np.zeros((n, 1 << depth), np.float32)
    for i, t in enumerate(d["oblivious_trees"]):
        for k, s in enumerate(t["splits"]):
            feature[i, k], border[i, k] = column[s["float_feature_index"]], s["border"]
        leaf[i, :len(t["leaf_values"])] = t["leaf_values"]
    scale, bias = d["scale_and_bias"]
    return {"feature": feature, "border": border, "leaf": leaf * scale, "bias": np.float32(bias[0] if isinstance(bias, list) else bias)}


def train(table):
    from catboost import CatBoostClassifier, Pool
    d = np.load(table)
    x, new, weight, window, cell = d["x"], d["new"], np.sqrt(d["weight"]), d["window"], d["cell"]
    use = ~(new & (d["moved"] <= NO_CHANGE))
    edges = np.cumsum([0, *c.GROUPS.values()])
    column = {k: slice(a, b) for k, a, b in zip(c.GROUPS, edges, edges[1:])}
    cells = np.unique(cell, axis=0)
    out = {"models": MODELS}
    for seed in range(MODELS):
        z = np.random.default_rng(seed)
        held = cells[z.permutation(len(cells))[:len(cells) // 7]]  # cells of 3 degrees decide when to stop, neighbours never end up on both sides
        check = (cell[:, None] == held[None]).all(2).any(1)[window]
        seen = x.copy()
        for k in ("night", "change"):
            seen[(z.random(len(cell)) < LEFT_OUT)[window], column[k]] = np.nan
        part = lambda m: Pool(seen[m], new[m].astype(int), weight=weight[m])
        fitted = CatBoostClassifier(**SETTINGS, random_seed=seed).fit(part(use & ~check), eval_set=part(use & check))
        trees = trees_of(fitted)
        some = seen[:20000]
        assert np.abs(c.judge(some.T, trees) - fitted.predict_proba(some)[:, 1]).max() < 1e-4
        out |= {f"{k}_{seed}": v for k, v in trees.items()}
        print(f"model {seed}: {len(trees['leaf'])} trees, held-out average precision {fitted.get_best_score()['validation']['PRAUC']:.3f}", flush=True)
    np.savez_compressed(model.FOLDER / f"{c.NAME}.npz", **out)


if __name__ == "__main__":
    {"samples": samples, "train": train}[sys.argv[1]](*sys.argv[2:])
