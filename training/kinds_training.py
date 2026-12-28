"""Trains the trees of atom/kinds.py, which recognise new solar parks and lost forest: Sentinel-2, sun and season, night light, yearly descriptions of AlphaEarth.

  kinds_training.py table PLACES.npz TABLE.npz                       pixels of all windows, with everything the judges see and what the maps say about them
  kinds_training.py folds TABLE.npz TREES.pkl                        trees of FOLDS groups of cells, each learned without its own group
  kinds_training.py judge PLACES.npz TREES.pkl MAPS                  whole windows, each judged by the trees that never saw its cell -> one file per window in MAPS
  kinds_training.py table PLACES.npz TABLE.npz MAPS [SEEN.npz]       second round: the same table, with the mistakes of the first one to learn from
  kinds_training.py thresholds PLACES.npz MAPS SEEN.npz              what each threshold would find and mark wrongly, and which one is taken
  kinds_training.py train TABLE.npz                                  three sets of trees -> models/solar_and_forest.npz
In this order: table, folds, judge, table with MAPS, folds, judge, thresholds, train. No graphics card. Needs catboost (Apache 2.0) and scikit-learn (BSD) for
training only, the app reads the trees with NumPy.

PLACES     one row per window: files (images of both years, their dates and the sun as world_change_data.py stores them, and the Impact Observatory land cover of
           both years as io2018 and io2023), night and night_centre (world_change_evidence.py), described (files with the yearly descriptions of both years,
           (2, 64, 64, 64) as second_opinion.described() returns them), and 256 x 256 pixels of the two maps:
             solar        1 = a park that two registers date to 2019 to 2022, 2 = both say 2017 or earlier, 255 = they disagree or only one knows it, 0 = none
             loss, cover  Global Forest Change: last two digits of the year in which the forest was lost, percent of trees in 2000
           no_loss = 1 where people looked at the centre of the window and saw that no forest was lost there, usual = 1 for the windows that were not picked for
           solar parks or lost forest
SEEN       areas that the trees took for a new solar park, that no register knows, and that were looked at: names (of the window files), masks, real (1 = it is one,
           0 = not, 255 = cannot be told), weight (how many such areas it stands for)

How good are the maps? Checked by eye at other places: where both registers date a park to 2019 to 2022 and the yearly description moved, 34 of 35 were new parks.
Where the forest map says lost and the description moved clearly, 38 of 40 were lost, but only 23 of 35 below: many of these had grown back. So both are only
learned where the description moved (SOLAR_MOVED, MOVED), everything else there stays open.

The first round shows what the trees confuse with a solar park: dark fields, dark roofs, natural dark ground. The second one learns from these mistakes, up to
NEARLY pixels per window and answer. The registers are not complete, though: 25 of 120 areas that only the first round took for a park were one. The areas that
nobody looked at are left out where the judge for finished years is very sure, because half of those were real.

Every judge only sees what the app has when it asks (atom/kinds.py). Which inputs help was measured at places that the trees had not seen: average precision
for solar parks in finished years 0.856 with images only, 0.880 with the likeness from the yearly descriptions, 0.871 with their 64 raw numbers. In the running
year these did not help (0.831, 0.834, 0.819), the surroundings did in the second round (0.857 without, 0.872 with them). For lost forest in the running year the
raw numbers of the first year helped most (0.788, 0.842, 0.878), also in whole blocks of 20 degrees that were left out (0.754, 0.835, 0.867). A richer input was
only taken if it brought 0.01 or more. The surroundings did not in the other cases (0.931 and 0.938 for solar parks in finished years).

The trees in use learned from 3,011 windows of 2018 and 2023: the 1,990 of training/combined_training.py, 966 more with new solar parks (up to 25 per country),
lost forest of every cause and forest that stayed, and 55 with older solar parks. New solar parks are in 649 of them. All places of the tests are at least 30 km
away from the new windows, and none of these lies in the countries of training/reserved_sites.json.
"""
import json
import pickle
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

W = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(W), str(W / "training")]
from atom import combined as c, kinds, model, second_opinion as so  # noqa: E402
from place_scores import combined_layers, seen  # noqa: E402
from world_change_layers import BUILT, LEFT_OUT, enlarge, land_cover_answers  # noqa: E402

# In place of the trees for new construction, which are not asked here
NOTHING = [{"feature": np.zeros((1, 1), np.int16), "border": np.zeros((1, 1), np.float32), "leaf": np.zeros((1, 2), np.float32), "bias": np.float32(0)}]

GROUND = {"new solar": 150, "older solar": 60, "lost forest": 150, "lost before": 30, "forest": 40, "newly developed": 60, "built up": 30, "water": 15,
          "open land": 40, "changed otherwise": 40}  # kinds of ground, and how many pixels of each are taken from a window
NEARLY, SUSPICIOUS = 60, 0.05  # pixels per window that the first round (nearly) took for something they are not, and from which probability on
SOLAR_MOVED, MOVED = 0.09, 0.16  # how far the yearly description has to have moved before the maps are believed
SURE_SOLAR, SURE_LOST = 0.9, 0.5  # from here on the first round is believed more than the maps
INPUTS = dict(zip(kinds.JUDGES, ("+likeness", "images", "images+context", "+describe")))
FOLDS, SETS, CELL = 4, 3, 3  # groups of cells, sets of trees in the app, degrees
SETTINGS = dict(iterations=700, depth=6, learning_rate=0.08, l2_leaf_reg=10, border_count=64, rsm=0.4, bootstrap_type="Bernoulli", subsample=0.6,
                eval_metric="PRAUC", early_stopping_rounds=60, verbose=False, allow_writing_files=False)
LOW, STEPS = 0.4, np.round(np.arange(0.4, 0.985, 0.02), 2)  # an area counts from LOW on if a core of it reaches one of the STEPS


# What the maps say

def forest_before(loss: np.ndarray, cover: np.ndarray) -> np.ndarray:
    """Forest of 2000 that still stood in the first image. Only there the trees are asked about lost forest."""
    return (cover >= 30) & ((loss == 0) | (loss >= 18))


def answers(solar, loss, cover, moved, no_loss: bool) -> tuple[np.ndarray, np.ndarray]:
    """New solar park, forest lost: 1 = yes, 0 = no, 255 = cannot be told. moved: change of the yearly description."""
    new_park = np.where(solar == 1, np.where(moved > SOLAR_MOVED, 1, 255), np.where(solar == 255, 255, 0))
    between, square = np.isin(loss, (19, 20, 21, 22)), np.ones((3, 3), np.uint8)
    edge = cv2.dilate(loss, square) != cv2.erode(loss, square)
    lost = np.where(between & (cover >= 30), np.where(moved > MOVED, 1, 255), np.where(between | edge | np.isin(loss, (18, 23)), 255, 0))
    if no_loss:
        r, q = np.ogrid[:loss.shape[0], :loss.shape[1]]
        lost[(np.hypot(r - loss.shape[0] // 2, q - loss.shape[1] // 2) < 70) & between] = 255
    lost[(cover >= 30) & (loss == 0) & (moved > 0.3)] = 255  # the map may have missed something
    return new_park.astype(np.uint8), lost.astype(np.uint8)


def ground(d, solar, loss, cover, moved, new_park, lost) -> np.ndarray:
    """Number of the kind of ground, in the order of GROUND."""
    old, new = d["io2018"], d["io2023"]
    y = land_cover_answers(old, new)
    names, out = list(GROUND), np.full(old.shape, list(GROUND).index("open land"))
    for name, here in (("changed otherwise", moved > MOVED),
                       ("built up", (old == BUILT) & (new == BUILT)),
                       ("water", (old == 1) & (new == 1)),
                       ("forest", (cover >= 50) & ((loss == 0) | (loss > 23))),
                       ("lost before", (loss > 0) & (loss < 18) & (cover >= 30)),
                       ("newly developed", ((y["developed"] == 1) | (y["cleared"] == 1)) & (moved > MOVED)),
                       ("older solar", solar == 2),
                       ("lost forest", lost == 1),
                       ("new solar", new_park == 1)):  # the later ones win
        out[here] = names.index(name)
    return out


def after_first_round(new_park, lost, first, looked_at) -> tuple[np.ndarray, np.ndarray]:
    """The answers without those that are in doubt. first: probabilities of the four judges, looked_at: areas_looked_at() of this window"""
    new_park, lost, known, before = new_park.copy(), lost.copy(), np.zeros(lost.shape, bool), new_park
    for mask, real, _ in looked_at:
        new_park[mask & (before == 0)] = real
        known |= mask
    new_park[kinds.marked(first[0], LOW, SURE_SOLAR) & (before == 0) & ~known] = 255
    lost[kinds.marked(np.where(lost == 0, first[1], 0), SURE_LOST, SURE_LOST)] = 255
    return new_park, lost


# Pixels to learn from

def windows(places) -> list[dict]:
    with np.load(places, allow_pickle=False) as d:
        columns = {k: d[k] for k in d.files}
    return [{k: v[i] for k, v in columns.items()} for i in range(len(columns["files"]))]


def map_of(maps, file) -> Path:
    """Where judge() writes what the trees say about a window. Windows without any pixel in the first table have none and are left out from there on."""
    return Path(maps) / (Path(str(file)).stem + ".npy")


def opened(w):
    """The images of a window, what the maps say, which pixels are seen in which pair, and how far the yearly description moved."""
    d, described = np.load(str(w["files"])), np.load(str(w["described"]))
    a, b = (so.unit_vectors(v.reshape(64, -1)) for v in described)
    change = (1 - (a * b).sum(0)).reshape(64, 64).astype(np.float32)
    moved = enlarge(np.nan_to_num(change), w["loss"].shape)
    return d, described, change, moved, seen(d), answers(w["solar"], w["loss"], w["cover"], moved, bool(w["no_loss"]))


def stored(path) -> np.ndarray:
    """Probabilities of the four judges as judge() writes them, 0 where nothing was visible."""
    v = np.load(path)
    return np.where(v == 255, 0, v) / np.float32(250)


def sample(job):
    """Some pixels of one window: what every judge could see there in one of the image pairs, both answers, and how much they count."""
    w, maps, looked_at = job
    c.THREADS = 1
    d, described, change, moved, valid, (new_park, lost) = opened(w)
    visible = np.logical_or.reduce(valid) & np.isfinite(enlarge(change, moved.shape))
    what = ground(d, w["solar"], w["loss"], w["cover"], moved, new_park, lost)
    more = []
    if maps:
        first = stored(map_of(maps, w["files"]))
        new_park, lost = after_first_round(new_park, lost, first, looked_at)
        what[new_park == 1] = 0
        more = [(visible & (new_park == 0) & (first[[0, 2]].max(0) > SUSPICIOUS), NEARLY),
                (visible & (lost == 0) & forest_before(w["loss"], w["cover"]) & (first[[1, 3]].max(0) > SUSPICIOUS), NEARLY)]
    told = visible & ((new_park != 255) | (lost != 255))
    z = np.random.default_rng(abs(hash((float(d["lat"]), float(d["lon"])))) % 2 ** 32)
    at, weight = [], []
    for where, most in [(told & (what == k), most) for k, most in enumerate(GROUND.values())] + more:
        found = np.flatnonzero(where)
        if len(found):
            at.append(z.choice(found, min(len(found), most), False))
            weight += [np.sqrt(len(found) / len(at[-1]))] * len(at[-1])
    if not at:
        return None
    _, once = np.unique(np.concatenate(at), return_index=True)
    once.sort()
    at, weight = np.concatenate(at)[once], np.array(weight, np.float32)[once]
    layers = list(combined_layers(d, (change, w["night"], w["night_centre"])))
    shown = np.stack([v.ravel()[at] for v in valid[:len(layers)]], 1)
    pair, keep = (z.random(shown.shape) * shown).argmax(1), shown.any(1)
    pick = lambda stack: np.stack([v.reshape(len(v), -1)[:, at] for v in stack])[pair, :, np.arange(len(at))].astype(np.float32)[keep]
    r, q = np.divmod(at, moved.shape[1])
    here = lambda a: a.ravel()[at][keep]
    return {"x": pick(layers), "around": pick([kinds.around(v) for v in layers]), "described": described[:, :, r // 4, q // 4].transpose(2, 0, 1)[keep],
            "ground": here(what).astype(np.uint8), "solar": here(new_park), "lost": here(lost), "forest": here(forest_before(w["loss"], w["cover"])),
            "weight": weight[keep], "place": (float(d["lat"]), float(d["lon"]))}


def table(places, out, maps=None, seen_by_eye=None):
    looked_at = areas_looked_at(seen_by_eye)
    with ProcessPoolExecutor() as pool:
        jobs = [(w, maps, looked_at.get(Path(str(w["files"])).name, [])) for w in windows(places) if not maps or map_of(maps, w["files"]).exists()]
        rows = [r for r in pool.map(sample, jobs, chunksize=8) if r]
    n = [len(r["x"]) for r in rows]
    t = {k: np.concatenate([r[k] for r in rows]) for k in rows[0] if k != "place"}
    np.savez(out, window=np.repeat(np.arange(len(n)), n), place=[r["place"] for r in rows], **t)
    print(f"{len(n)} windows, {sum(n)} pixels, {(t['solar'] == 1).sum()} of new solar parks and {(t['lost'] == 1).sum()} of lost forest", flush=True)


def areas_looked_at(path) -> dict[str, list]:
    out = {}
    if path:
        with np.load(path) as d:
            for name, mask, real, weight in zip(d["names"], np.unpackbits(d["masks"], axis=-1).astype(bool), d["real"], d["weight"]):
                out.setdefault(str(name), []).append((mask, real, weight))
    return out


# The judges

def likeness_weights(d, learn: np.ndarray) -> np.ndarray:
    """(2, 65): two linear judges of a single yearly description, solar park or not and forest or not. learn: the pixels to learn from."""
    from sklearn.linear_model import LogisticRegression
    a, b = (so.unit_vectors(d["described"][:, k].T).T for k in (0, 1))
    is_ = lambda *names: np.isin(d["ground"], [list(GROUND).index(n) for n in names])
    out = []
    sure = is_("forest", "lost forest", "lost before", "built up", "water", "open land") & (d["lost"] != 255)
    for before, after, known in ((is_("older solar"), is_("older solar", "new solar"), d["solar"] != 255), (is_("forest", "lost forest"), is_("forest"), sure)):
        m = learn & known
        x, y = np.concatenate([a[m], b[m]]), np.concatenate([before[m], after[m]]).astype(int)
        fitted = LogisticRegression(alpha=1 / 3, max_iter=300, class_weight="balanced").fit(x, y, np.tile(d["weight"][m], 2))
        out.append(np.r_[fitted.coef_[0], fitted.intercept_])
    return np.array(out, np.float32)


def trees_of(fitted, some: np.ndarray) -> dict:
    """The trees of a CatBoost model as plain arrays, see combined.judge(). some: rows that both have to judge alike."""
    with tempfile.TemporaryDirectory() as folder:
        fitted.save_model(f"{folder}/trees.json", format="json")
        d = json.loads(Path(folder, "trees.json").read_text())
    trees = d["oblivious_trees"]
    depth = max(len(t["splits"]) for t in trees)
    feature, border = np.zeros((len(trees), depth), np.int16), np.full((len(trees), depth), np.inf, np.float32)
    leaf = np.zeros((len(trees), 1 << depth), np.float32)
    for i, t in enumerate(trees):
        for k, s in enumerate(t["splits"]):
            feature[i, k], border[i, k] = s["float_feature_index"], s["border"]
        leaf[i, :len(t["leaf_values"])] = t["leaf_values"]
    scale, bias = d["scale_and_bias"]
    out = {"feature": feature, "border": border, "leaf": leaf * scale, "bias": np.float32(bias[0] if isinstance(bias, list) else bias)}
    assert np.abs(c.judge(some.T, out) - fitted.predict_proba(some)[:, 1]).max() < 1e-4
    return out


def fit(d, learn: np.ndarray, check: np.ndarray, seed: int) -> dict:
    """All judges, learned from the windows `learn` and stopped when they got no better at the windows `check`: {judge: trees, "likeness": weights}. Night light is
    left out at random, window by window, because the app cannot always load it."""
    from catboost import CatBoostClassifier, Pool
    window, x, raw = d["window"], d["x"].T, d["described"].reshape(len(d["window"]), 128).T
    out = {"likeness": likeness_weights(d, learn[window])}
    like = np.concatenate([kinds.likeness(v, out["likeness"]) for v in np.split(raw, 2)])
    dark, clear = (np.random.default_rng(seed).random(len(learn)) < LEFT_OUT)[window], ~kinds.cloudy(x)
    for judge in kinds.JUDGES:
        seen_ = np.stack(kinds.rows(judge, INPUTS[judge], x, d["around"].T, like, raw), 1).astype(np.float32)
        seen_[dark, kinds.SHOWN - c.GROUPS["night"]:kinds.SHOWN] = np.nan
        y = d[judge.split(",")[0]]
        asked = (y != 255) & (d["forest"] & clear if judge.startswith("lost") else True)
        part = lambda some: Pool(seen_[some[window] & asked], y[some[window] & asked].astype(int), weight=d["weight"][some[window] & asked])
        fitted = CatBoostClassifier(**SETTINGS, random_seed=seed).fit(part(learn), eval_set=part(check))
        out[judge] = trees_of(fitted, seen_[:20000])
        print(f"set {seed}, {judge}: {len(out[judge]['leaf'])} trees, held-out average precision {fitted.get_best_score()['validation']['PRAUC']:.3f}", flush=True)
    return out


def cells(place: np.ndarray) -> tuple[int, np.ndarray]:
    """How many cells there are, and which one every window lies in."""
    cell, at = np.unique(np.floor(place / CELL).astype(int), axis=0, return_inverse=True)
    return len(cell), at.ravel()


def folds(path, out):
    """For each group of cells trees that never saw it"""
    d = dict(np.load(path))
    n, at = cells(d["place"])
    mine = (np.random.default_rng(0).permutation(n) % FOLDS)[at]
    sets = [fit(d, (mine != k) & (mine != (k + 1) % FOLDS), mine == (k + 1) % FOLDS, k) for k in range(FOLDS)]
    Path(out).write_bytes(pickle.dumps({"sets": sets, "fold": {tuple(p): int(k) for p, k in zip(d["place"].tolist(), mine)}}))


def judge_window(job):
    """Probabilities of the four judges for a whole window, x 250 as whole numbers, 255 = not visible. The same way as the app does it."""
    w, trees, out = job
    c.THREADS = 1
    d, described, change, _, valid, _ = opened(w)
    panel = kinds.Panel([trees], INPUTS, list(kinds.JUDGES), *described, valid[0].shape)
    c._maps(combined_layers(d, (change, w["night"], w["night_centre"])), valid, NOTHING, also=panel)
    p = np.stack(list(panel.said()[0].values()))
    np.save(out, np.where(np.isfinite(p), np.clip(np.round(np.nan_to_num(p) * 250), 0, 250), 255).astype(np.uint8))


def judge(places, trees, maps):
    learned = pickle.loads(Path(trees).read_bytes())
    Path(maps).mkdir(exist_ok=True)
    jobs = []
    for w in windows(places):
        with np.load(str(w["files"])) as d:
            place = float(d["lat"]), float(d["lon"])
        if place in learned["fold"]:
            jobs.append((w, learned["sets"][learned["fold"][place]], map_of(maps, w["files"])))
    with ProcessPoolExecutor() as pool:
        list(pool.map(judge_window, jobs, chunksize=4))


# Thresholds

def counted(job):
    """One window. For every judge: (steps, 3) areas marked rightly, areas marked wrongly, hectares marked wrongly, and (steps, known areas) which of them were
    found, that is marked to a third. Then whether it is a forest in which nothing was lost."""
    w, maps = job
    said = stored(map_of(maps, w["files"]))
    said[1::2, ~forest_before(w["loss"], w["cover"])] = 0
    *_, valid, y = opened(w)
    visible, out = np.logical_or.reduce(valid), []
    for k, p in enumerate(said):
        answer = np.where(visible, y[k % 2], 255)
        n, known, size, _ = cv2.connectedComponentsWithStats((answer == 1).astype(np.uint8), connectivity=8)
        known = [known == i for i in range(1, n) if size[i, 4] >= kinds.LEAST]
        marks, found = np.zeros((len(STEPS), 3)), np.zeros((len(STEPS), len(known)), bool)
        for i, high in enumerate(STEPS):
            m = kinds.marked(p, LOW, high)
            n, area = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
            yes, no, size = (np.bincount(area[q], minlength=n)[1:] for q in (answer == 1, answer == 0, area >= 0))
            told = yes + no >= size / 2
            marks[i] = (told & (yes > no)).sum(), (told & (no >= yes)).sum(), (m & (answer == 0)).sum() / 100
            found[i] = [m[a].mean() >= 1 / 3 for a in known]
        out.append((marks, found))
    return out, (w["cover"] >= 50).mean() > 0.6 and not ((w["loss"] >= 18) & (w["loss"] < 25)).any()


def really(looked_at, maps, k: int) -> np.ndarray:
    """For every step: how many of the areas marked by judge k that no register knows are new solar parks, judged by eye."""
    marked, real, weight = [], [], []
    for name, areas in looked_at.items():
        if not map_of(maps, name).exists():
            continue
        p = stored(map_of(maps, name))[k]
        m = [kinds.marked(p, LOW, high) for high in STEPS]
        for mask, is_one, stands_for in areas:
            if is_one != 255:
                marked.append([v[mask].mean() >= 1 / 3 for v in m])
                real.append(is_one)
                weight.append(stands_for)
    marked, weight = np.array(marked, float), np.array(weight, float)
    return (marked * (weight * real)[:, None]).sum(0) / np.maximum((marked * weight[:, None]).sum(0), 1e-9)


def thresholds(places, maps, seen_by_eye):
    """Solar parks: the lowest step at which 85 % of the marked areas are right, in windows that were not picked for them. The registers miss some parks, so where they
    know none, the areas that people looked at count. Lost forest: the lowest step at which at most one hectare is wrong in a window with forest that stayed,
    and 70 % of the areas are right by the map. Every window is judged by trees that never saw its cell."""
    all_ = [w for w in windows(places) if map_of(maps, w["files"]).exists()]
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(counted, [(w, maps) for w in all_], chunksize=8))
    usual, calm, out = np.array([bool(w["usual"]) for w in all_]), np.array([r[1] for r in rows]), {}
    for k, name in enumerate(kinds.JUDGES):
        marks, found = np.stack([r[0][k][0] for r in rows]), np.concatenate([r[0][k][1] for r in rows], 1).mean(1)
        right, wrong, _ = marks[usual if k % 2 == 0 else slice(None)].sum(0).T
        hectares = marks[calm, :, 2].mean(0)
        share = (right + (really(areas_looked_at(seen_by_eye), maps, k) * wrong if k % 2 == 0 else 0)) / np.maximum(right + wrong, 1)
        good = np.flatnonzero(share >= 0.85 if k % 2 == 0 else (hectares <= 1) & (share >= 0.7))
        for i, high in enumerate(STEPS):
            print(f"{name}, from {high:.2f} on: {found[i]:.0%} found, {share[i]:.0%} right, {hectares[i]:.2f} ha wrong per window with calm forest",
                  "<- taken" if len(good) and i == good[0] else "")
        out[name] = [LOW, float(STEPS[good[0]])] if len(good) else None
    print(json.dumps(out))


# The trees of the app

def train(path):
    d = dict(np.load(path))
    n, at = cells(d["place"])
    out = {"sets": np.int64(SETS)}
    for seed in range(SETS):
        check = np.isin(at, np.random.default_rng(seed).permutation(n)[:n // 7])  # these cells decide when to stop, neighbours never end up on both sides
        trees = fit(d, ~check, check, seed)
        out |= {f"likeness_{seed}": trees["likeness"]} | {f"{k}_{i}_{seed}": v for i, name in enumerate(kinds.JUDGES) for k, v in trees[name].items()}
    np.savez_compressed(model.FOLDER / f"{kinds.NAME}.npz", **out)


if __name__ == "__main__":
    {"table": table, "folds": folds, "judge": judge, "thresholds": thresholds, "train": train}[sys.argv[1]](*sys.argv[2:])
