"""Trains the small combined model of atom/combined.py: Sentinel-2, sun and season, night light and the change of the AlphaEarth embeddings.

  combined_training.py samples WINDOWS EVIDENCE.npz SOLAR.npz SITES.npz TABLE.npz [JUDGE.npz]   takes pixels out of all windows, with everything the model sees
  combined_training.py judge TABLE.npz JUDGE.npz                                               first round, only to find answers that are in doubt
  combined_training.py train TABLE.npz                                                         three models -> models/new_construction_combined.npz
In this order: samples, judge, samples with JUDGE.npz, train. Then training/combined_test.py measures the model and writes
models/new_construction_combined.json with the thresholds. No graphics card, about a quarter of an hour. Needs catboost (Apache 2.0) for training only, the
app reads the trees with NumPy.

WINDOWS    folder with one file per window ("lat_lon.npz"): up to three images per year, their dates and the sun as world_change_data.py stores them, and the
           Impact Observatory land cover of both years as io2018 and io2023. With io2024 as well, new land only counts if it is still there a year later.
EVIDENCE   made for the same windows by world_change_evidence.py
SOLAR      new solar parks, world_change_solar.py. The land cover map does not know them.
SITES      construction sites outlined by people, world_change_sites.py. The land cover map misses most of them.

What counts as new: developed or cleared in the land cover map, a new solar park, or the inside of an outlined site, each only where the embeddings changed
(world_change_layers.NO_CHANGE). Edges are left out, maps are off by a pixel there. Everything else is "nothing new" for the first round. The model that is
used leaves two more kinds of land out:
- Land that was built up in both years and changed. The map cannot tell what was rebuilt there. As long as it was taught as "nothing new", the model
  overlooked 70 % of the large construction sites on such land.
- Areas where the first round contradicts the map. 312 of them were checked by eye: where only the model saw something new, it was right in 26 % of the clear
  cases, and in 62 % in the windows with outlined sites. Where only the map did, the map was wrong in 69 %.
The first round judges every window with trees that never saw it or anything else in its cell of 3 degrees. It has to stay cautious: with a first round that
sees something new too easily, too many likely mistakes were left out, and the model marked more false patches.
Night light and change are left out at random, window by window, so the model also learns to do without them.

The model in use learned from 1,990 windows of 2018 and 2023, read from the AWS copies of the same sources: 928 on all continents and 1,062 with outlined
sites in 25 countries. All places of the worldwide test are at least 10 km away, and none lies in the countries of training/reserved_sites.json.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

W = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(W), str(W / "training")]
from atom import combined as c, model  # noqa: E402
from place_scores import combined_layers, seen  # noqa: E402
from world_change_layers import BARE, BUILT, LEFT_OUT, NO_CHANGE, enlarge, land_cover_answers, load_answers, load_evidence  # noqa: E402

NOTHING, OTHER, BUILT_TWICE, DEVELOPED, CLEARED, SOLAR, REBUILT, SITE, UNKNOWN = range(9)  # REBUILT: outlined by people on land that was built up before
WATER, TREES, CROPS, RANGELAND = 1, 2, 5, 11  # Impact Observatory land cover
TAKE, SURE, LIKELY_MISTAKES = 200, 110, 60  # pixels per window at most: of every kind, and of "nothing new" where the first round agrees and where it has doubts
IN_DOUBT, AREA = (0.2, 0.4), 30  # new for the map but below this for the first round, nothing new for the map but above this, on areas of so many pixels
WEIGHT = {SOLAR: 3}  # solar parks are rare and look like nothing else
SITES_WEIGHT = 0.5  # the windows with outlined sites show cities, and more of their pixels are taken
MODELS, FOLDS = 3, 4
SETTINGS = dict(iterations=700, depth=6, learning_rate=0.08, l2_leaf_reg=10, border_count=64, rsm=0.4, bootstrap_type="Bernoulli", subsample=0.6,
                eval_metric="PRAUC", early_stopping_rounds=60, verbose=False, allow_writing_files=False)


def kinds(d, changed: np.ndarray, solar, sites) -> np.ndarray:
    """What the answers say about every pixel of a window. solar, sites: 1 = new, 255 = cannot be told, or None."""
    old, new = d["io2018"], d["io2023"]
    y = land_cover_answers(old, new)
    other = (new == WATER) & (old != WATER) | (new == CROPS) & np.isin(old, (TREES, RANGELAND))
    out = np.select([y["developed"] == 1, y["cleared"] == 1, other], [DEVELOPED, CLEARED, OTHER], NOTHING)
    if "io2024" in d:
        later = d["io2024"]
        out[(old != BUILT) & ((new == BUILT) != (later == BUILT)) | (out == CLEARED) & (later != BARE)] = UNKNOWN
    out[y["developed"] == 255] = UNKNOWN
    for answer, new_here in ((solar, SOLAR), (sites, np.where(old == BUILT, REBUILT, SITE))):
        if answer is not None:
            out = np.where(answer == 1, new_here, np.where(answer == 255, UNKNOWN, out))
    out[edges(out)] = UNKNOWN
    out[(out == NOTHING) & (old == BUILT) & (new == BUILT) & changed] = BUILT_TWICE
    out[(out >= DEVELOPED) & ~changed] = UNKNOWN
    return out


def edges(a: np.ndarray) -> np.ndarray:
    """Pixels that touch another value."""
    out, across, down = np.zeros(a.shape, bool), a[:, 1:] != a[:, :-1], a[1:] != a[:-1]
    out[:, 1:] |= across
    out[:, :-1] |= across
    out[1:] |= down
    out[:-1] |= down
    return out


def areas(m: np.ndarray) -> np.ndarray:
    """Only the connected parts of m with at least AREA pixels."""
    n, number = cv2.connectedComponents(m.astype(np.uint8), connectivity=4)
    return m & (np.bincount(number.ravel(), minlength=n) >= AREA)[number]


def cell_of(lat, lon) -> tuple[int, int]:
    return int(lat // 3), int(lon // 3)


def sample(job):
    """Some pixels of one window: what the model sees there in one of the image pairs, new or not, how much they count, the window's cell, and whether
    people outlined sites in it."""
    path, evidence, solar, sites, first = job
    if evidence is None:
        return None
    c.THREADS = 1
    d = np.load(path)
    lat, lon = float(d["lat"]), float(d["lon"])
    valid, layers = seen(d), list(combined_layers(d, evidence))
    moved = enlarge(evidence[0], valid[0].shape)
    what = np.where(valid[0] & np.isfinite(moved), kinds(d, moved > NO_CHANGE, solar, sites), UNKNOWN)
    if first:
        p, nothing = np.nan_to_num(c.probability(layers, valid, [first[cell_of(lat, lon)]])), what <= OTHER
        nothing &= ~areas(nothing & (p > IN_DOUBT[1]))
        overlooked = areas(np.isin(what, (DEVELOPED, CLEARED, SOLAR)) & (p < IN_DOUBT[0]))
        groups = [(NOTHING, nothing & (p <= 0.05), SURE), (NOTHING, nothing & (p > 0.05), LIKELY_MISTAKES)]
        groups += [(k, (what == k) & ~overlooked, TAKE) for k in range(DEVELOPED, UNKNOWN)]
    else:
        groups = [(NOTHING, np.isin(what, (NOTHING, BUILT_TWICE)), TAKE)] + [(k, what == k, TAKE) for k in range(UNKNOWN) if k not in (NOTHING, BUILT_TWICE)]
    z = np.random.default_rng(abs(hash((round(lat, 4), round(lon, 4)))))
    at, new, weight = [], [], []
    for kind, where, most in groups:
        found = np.flatnonzero(where)
        if len(found):
            at.append(z.choice(found, min(len(found), most), False))
            new += [kind >= DEVELOPED] * len(at[-1])
            weight += [np.sqrt(len(found) / len(at[-1])) * (WEIGHT.get(kind, 1) if first else 1) * (1 if sites is None else SITES_WEIGHT)] * len(at[-1])
    if not at:
        return None
    at = np.concatenate(at)
    pair = (z.random((len(at), len(valid))) * np.stack([v.ravel()[at] for v in valid], 1)).argmax(1)  # one that shows the pixel
    x = np.stack([v.reshape(len(v), -1)[:, at] for v in layers])[pair, :, np.arange(len(at))]
    return x, np.array(new), np.array(weight, np.float32), cell_of(lat, lon), sites is not None


def samples(windows, evidence, solar, sites, table, first=None):
    evidence, files = load_evidence(evidence), sorted(Path(windows).glob("*.npz"))
    solar, sites, first = load_answers(solar, "solar"), load_answers(sites, "sites"), load_judge(first) if first else None
    with ProcessPoolExecutor() as pool:
        rows = [r for r in pool.map(sample, [(p, evidence.get(p.name), solar.get(p.name), sites.get(p.name), first) for p in files], chunksize=8) if r]
    n = [len(r[0]) for r in rows]
    np.savez_compressed(table, x=np.concatenate([r[0] for r in rows]), new=np.concatenate([r[1] for r in rows]), weight=np.concatenate([r[2] for r in rows]),
                        window=np.repeat(np.arange(len(n)), n), cell=np.array([r[3] for r in rows]), outlined=np.array([r[4] for r in rows]))
    print(f"{len(n)} of {len(files)} windows, {sum(r[4] for r in rows)} of them with outlined sites, {sum(n)} pixels, {sum(int(r[1].sum()) for r in rows)} of them new", flush=True)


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


def fit(d, learn: np.ndarray, check: np.ndarray, seed: int) -> dict:
    """Trees that learned from the windows `learn` and stopped when they got no better at the windows `check`."""
    from catboost import CatBoostClassifier, Pool
    z, window, seen_by_it = np.random.default_rng(seed), d["window"], d["x"].copy()
    edges = np.cumsum([0, *c.GROUPS.values()])
    for k, a, b in zip(c.GROUPS, edges, edges[1:]):
        if k in ("night", "change"):
            seen_by_it[(z.random(len(learn)) < LEFT_OUT)[window], a:b] = np.nan
    part = lambda windows: Pool(seen_by_it[windows[window]], d["new"][windows[window]].astype(int), weight=d["weight"][windows[window]])
    fitted = CatBoostClassifier(**SETTINGS, random_seed=seed).fit(part(learn), eval_set=part(check))
    trees, some = trees_of(fitted), seen_by_it[:20000]
    assert np.abs(c.judge(some.T, trees) - fitted.predict_proba(some)[:, 1]).max() < 1e-4
    print(f"model {seed}: {len(trees['leaf'])} trees, held-out average precision {fitted.get_best_score()['validation']['PRAUC']:.3f}", flush=True)
    return trees


def judge(table, out):
    """First round: for each of the FOLDS groups of cells trees that learned without them, from the windows without outlined sites."""
    d = dict(np.load(table))
    cells, at = np.unique(d["cell"], axis=0, return_inverse=True)
    group = np.random.default_rng(0).permutation(len(cells)) % FOLDS
    mine, found = group[at.ravel()], {}
    for k in range(FOLDS):
        stop = mine == (k + 1) % FOLDS
        found |= {f"{n}_{k}": v for n, v in fit(d, (mine != k) & ~stop & ~d["outlined"], stop & ~d["outlined"], k).items()}
    np.savez_compressed(out, models=FOLDS, cells=cells, group=group, **found)


def load_judge(path) -> dict:
    """Cell -> trees that never saw it"""
    with np.load(path) as d:
        trees = [{k: d[f"{k}_{i}"] for k in ("feature", "border", "leaf", "bias")} for i in range(int(d["models"]))]
        return {tuple(map(int, cell)): trees[k] for cell, k in zip(d["cells"], d["group"])}


def train(table):
    d = dict(np.load(table))
    cells, at = np.unique(d["cell"], axis=0, return_inverse=True)
    out = {"models": MODELS}
    for seed in range(MODELS):
        held = np.random.default_rng(seed).permutation(len(cells))[:len(cells) // 7]  # these cells decide when to stop, neighbours never end up on both sides
        check = np.isin(at.ravel(), held)
        out |= {f"{k}_{seed}": v for k, v in fit(d, ~check, check, seed).items()}
    np.savez_compressed(model.FOLDER / f"{c.NAME}.npz", **out)


if __name__ == "__main__":
    {"samples": samples, "judge": judge, "train": train}[sys.argv[1]](*sys.argv[2:])
