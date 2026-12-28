"""Trains the model of atom/sharp.py: new buildings in South America from Sentinel-2 and one CBERS-4A image of 2 m.

  sharp_training.py windows FOLDER        one file per window of 2.56 km in 13 cities, with everything the model sees and the answers
  sharp_training.py train FOLDER          test and training -> models/new_buildings_sharp.npz and .json

Only 13 areas have clear CBERS images of both 2020/21 and 2023/24, the years of the answers, and are not reserved for tests (training/reserved_sites.json).
In each city the eight windows with the most new buildings are taken and four at random.
Answers: Google Open Buildings 2.5D Temporal (CC BY 4.0), June 2020 against June 2023. They were themselves made from Sentinel-2, so they miss small
buildings and probably favour Sentinel-2. Test: every city is judged by trees that never saw it. No graphics card, needs catboost for training only.
"""
import json
import math
import random
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage

W = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(W), str(W / "training")]
from atom import combined as c, model, sharp  # noqa: E402
from atom.sources import cbers, night_lights, satellite  # noqa: E402

CITIES = {"saopaulo": (-23.6, -46.6), "curitiba": (-25.45, -49.27), "rio": (-22.9, -43.45), "bh": (-19.9, -43.98), "fortaleza": (-3.8, -38.55), "recife": (-8.08, -34.98), "salvador": (-12.9, -38.42),
          "portoalegre": (-29.98, -51.12), "buenosaires": (-34.65, -58.6), "belem": (-1.38, -48.42), "saoluis": (-2.57, -44.22), "campinas": (-22.95, -47.1), "riopreto": (-20.82, -49.4)}
YEARS = (2020, 2023)
AFTER = ("2023-01-01", "2024-07-01")
SIZE, RADIUS = 256, 1.28
NEW_PIXELS, OLD_PIXELS = 1500, 3000  # per window at most
MODELS, PRECISION = 3, 0.5
SETTINGS = dict(iterations=600, depth=6, learning_rate=0.07, l2_leaf_reg=10, border_count=64, rsm=0.4, bootstrap_type="Bernoulli", subsample=0.6, verbose=False, allow_writing_files=False)


def answers(old, new):
    """1 = a new building covers more than 35 % of the pixel and hardly any stood there before, 0 = nothing new, 255 = in between."""
    y = np.full(old.shape, 255, np.uint8)
    y[(np.abs(new - old) < 0.1) | ((old > 0.35) & (new > 0.12))] = 0
    y[(old < 0.12) & (new > 0.35)] = 1
    y[~np.isfinite(old + new)] = 255
    return y


def _some(windows, count):
    return random.Random(0).sample(windows, min(count, len(windows)))


def choose(city) -> list[tuple]:
    import world_test as wt
    lat0, lon0 = CITIES[city]

    def one(at):
        lat = lat0 + at[0] * 2.56 / 111.2
        lon = lon0 + at[1] * 2.56 / (111.2 * math.cos(math.radians(lat)))
        old, new = (wt.building_map(lat, lon, y) for y in YEARS)
        return None if old is None or new is None or np.isnan(old).mean() > 0.02 else (int((answers(old, new) == 1).sum()), float((old > 0.35).mean()), round(lat, 5), round(lon, 5))
    with ThreadPoolExecutor(16) as pool:
        found = sorted((w for w in pool.map(one, [(i, j) for i in range(-6, 7) for j in range(-6, 7)]) if w), reverse=True)
    return [w[2:] for w in found[:8] + _some([w for w in found[8:] if w[1] > 0.03], 4)]


def window(folder, city, k, lat, lon):
    """Everything about one window, or nothing where an image is missing."""
    import world_test as wt
    path = Path(folder) / f"{city}_{k:03d}.npz"
    fixed = cbers.reference(lat, lon)
    if path.exists() or fixed is None:
        return
    clear = [i for i in (cbers._look(s, lat, lon, fixed) for s in cbers.scenes(lat, lon) if AFTER[0] <= cbers._day(s) < AFTER[1]) if i]
    images = satellite.matching_images(lat, lon, *YEARS, RADIUS)
    if not clear or not images:
        return
    best, shape = max(clear, key=lambda i: i["agree"]), (SIZE, SIZE)
    lights, moved = night_lights.two_years(lat, lon, *YEARS), c._moved(lat, lon, RADIUS, *YEARS)
    old, new = (wt.building_map(lat, lon, y) for y in YEARS)
    np.savez(path, lat=lat, lon=lon, old=old, new=new, before=np.stack([model.stacked(i) for i in images[0]]), after=np.stack([model.stacked(i) for i in images[1]]),
             light=np.array([c.light(a["meta"]["sun"], b["meta"]["sun"], a["meta"]["date"], b["meta"]["date"], lat) for a, b in zip(*images)]),
             night=c.night(lights[0], lights[1], lat, shape) if lights else c.night(None, None, lat, shape), change=c.change(moved[0] if moved else None, shape),
             pan=cbers.window(best, cbers.PAN, lat, lon, RADIUS, (SIZE * sharp.FINE,) * 2), colours=np.stack([cbers.window(best, b, lat, lon, RADIUS, shape) for b in cbers.COLOURS]))


def seen_by_model(path):
    """What the model sees in a window, the answers, and what the combined model of the app says."""
    c.THREADS = 1
    d = np.load(path)
    pairs = list(zip(d["before"], d["after"]))
    valid = [~np.isnan(a).any(0) & ~np.isnan(b).any(0) for a, b in pairs]
    layers = [c.layers(a, b, light, d["night"], d["change"]) for (a, b), light in zip(pairs, d["light"])]
    p, without = c._maps(iter(layers), valid, None, c.GROUPS["change"])
    y = answers(d["old"], d["new"])
    y[~np.any(valid, 0)] = 255
    return sharp.features(np.mean(layers, 0, dtype=np.float32), p, without, d["pan"], d["colours"]), y, np.nan_to_num(p)


def fit(x, y, weight, seed):
    from catboost import CatBoostClassifier, Pool
    from combined_training import trees_of
    fitted = CatBoostClassifier(**SETTINGS, random_seed=seed).fit(Pool(x, y, weight=weight))
    trees = trees_of(fitted)
    assert np.abs(c.judge(x[:5000].T, trees) - fitted.predict_proba(x[:5000])[:, 1]).max() < 1e-4
    return trees


def scores(p, y, area_of_hits=1 / 3) -> dict:
    """Average precision, share found at PRECISION and its threshold, and how many whole new areas are found by size. p, y: one map per window."""
    from sklearn.metrics import average_precision_score
    known = [v != 255 for v in y]
    q, t = (np.concatenate([v[k] for v, k in zip(m, known)]) for m in (p, y))
    order = np.argsort(-q)
    precision = np.cumsum(t[order]) / np.arange(1, len(t) + 1)
    enough = np.flatnonzero(precision >= PRECISION)
    last = max([k for k in enough[-1:] if k > 500], default=-1)  # -1: never good enough
    threshold, found = float(q[order[last]]) if last >= 0 else np.inf, {}
    for name, low, high in (("under 500 m2", 0, 5), ("500 to 2,000 m2", 5, 20), ("2,000 m2 to 1 ha", 20, 100), ("over 1 ha", 100, 1e9)):
        hit = n = 0
        for v, a in zip(p, y):
            label, count = ndimage.label(a == 1)
            if count:
                size, share = np.bincount(label.ravel())[1:], ndimage.mean(v >= threshold, label, np.arange(1, count + 1))
                here = (size >= low) & (size < high)
                hit, n = hit + int((share[here] >= area_of_hits).sum()), n + int(here.sum())
        found[name] = {"found": round(hit / max(n, 1), 3), "areas": n}
    return {"average_precision": round(float(average_precision_score(t, q)), 3), "recall": round(float(precision[last] * (last + 1) / t.sum()), 3), "threshold": round(threshold, 3), "areas_found": found}


def train(folder):
    paths = sorted(Path(folder).glob("*.npz"))
    city = np.array([p.stem.rsplit("_", 1)[0] for p in paths])
    with ProcessPoolExecutor(3) as pool:
        x, y, app = zip(*pool.map(seen_by_model, paths))
    z, rows = np.random.default_rng(0), []
    for k, (a, b) in enumerate(zip(x, y)):
        for kind, most in ((1, NEW_PIXELS), (0, OLD_PIXELS)):
            at = np.flatnonzero(b == kind)
            if len(at):
                some = z.choice(at, min(len(at), most), False)
                rows.append((a.reshape(len(a), -1)[:, some].T, np.full(len(some), kind), np.full(len(some), np.sqrt(len(at) / len(some)), np.float32), np.full(len(some), k)))
    table, new, weight, window_of = (np.concatenate(v) for v in zip(*rows))
    without = np.arange(sharp.FEATURES) < sharp.FEATURES - 13  # the same training without the sharp image
    judged = {"with CBERS": [None] * len(x), "Sentinel-2 only": [None] * len(x)}
    for held in sorted(set(city)):
        learn = (city != held)[window_of]
        for name, columns in (("with CBERS", np.ones(sharp.FEATURES, bool)), ("Sentinel-2 only", without)):
            trees = fit(table[learn][:, columns], new[learn], weight[learn], 0)
            for k in np.flatnonzero(city == held):
                judged[name][k] = sharp.probability(x[k][columns], [trees])
        print(held, flush=True)
    test = {name: scores(p, y) for name, p in {**judged, "model for new land": app}.items()}
    from sklearn.metrics import average_precision_score
    z, gain = np.random.default_rng(0), []
    some = [z.choice(np.flatnonzero(v != 255), min((v != 255).sum(), 10000), False) for v in y]  # part of every window, otherwise it takes hours
    parts = {n: [v.ravel()[at] for v, at in zip(m, some)] for n, m in {**judged, "answers": y}.items()}
    for _ in range(300):
        drawn = z.integers(len(x), size=len(x))
        a, b, t = (np.concatenate([parts[n][k] for k in drawn]) for n in (*judged, "answers"))
        gain.append(average_precision_score(t, a) - average_precision_score(t, b))
    out = {"models": MODELS}
    for seed in range(MODELS):
        out |= {f"{k}_{seed}": v for k, v in fit(table, new, weight, seed).items()}
    np.savez_compressed(model.FOLDER / f"{sharp.NAME}.npz", **out)
    info = {"threshold": test["with CBERS"]["threshold"], "windows": len(x), "cities": len(set(city)), "answers": "Google Open Buildings 2.5D Temporal, 2020 against 2023",
            "test": {"way": "every city judged by trees that never saw it, share found while half of the marked land is new in the answers", **test, "gain_in_average_precision_95": np.percentile(gain, (2.5, 97.5)).round(3).tolist()}}
    (model.FOLDER / f"{sharp.NAME}.json").write_text(json.dumps(info, indent=1))
    np.savez_compressed(Path(folder).parent / "sharp_test_maps.npz", names=[p.stem for p in paths], **{k.replace(" ", "_"): np.stack(v).astype(np.float16) for k, v in judged.items()})
    print(json.dumps(info, indent=1))


def windows(folder):
    Path(folder).mkdir(parents=True, exist_ok=True)
    jobs = [(city, k, *at) for city in CITIES for k, at in enumerate(choose(city))]

    def one(job):
        try:
            window(folder, *job)
        except Exception as e:  # the next start tries it again
            print(job, repr(e), flush=True)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(one, jobs))
    print(f"{len(list(Path(folder).glob('*.npz')))} of {len(jobs)} windows")


if __name__ == "__main__":
    {"windows": windows, "train": train}[sys.argv[1]](sys.argv[2])
