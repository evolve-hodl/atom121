"""Trains the model of atom/single_buildings.py: single new buildings from Sentinel-2 and today's building map.

  single_buildings_training.py windows FOLDER [LIDAR_ANSWERS.npz]     one file per window of 2.56 km, with everything the model sees and the answers
  single_buildings_training.py train FOLDER                           compares versions on cities that the trees had not seen
  single_buildings_training.py finish FOLDER THRESHOLD                 the final trees -> models/single_buildings.npz, and the test, once

Answers: Google Open Buildings 2.5D Temporal (CC BY 4.0), June 2020 against June 2023, in cities of Latin America, Africa and Asia. They were made from
Sentinel-2, and Google's buildings are also part of the map, so they probably favour both. In New Zealand the answers are therefore new buildings between
two flights with a laser scanner (LINZ, CC BY 4.0), which know nothing of either.
Test: cities of the countries in training/reserved_sites.json, where nothing is ever trained or tuned, measured once with the finished model.
Everything else, also the threshold, comes from verdicts on cities that the trees had not seen. No graphics card, needs catboost for training only.
"""
import json
import math
import random
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

W = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(W), str(W / "training")]
from atom import combined as c, model, single_buildings  # noqa: E402
from atom.sources import building_map, night_lights, satellite  # noqa: E402
import sharp_training as sharp  # noqa: E402

CITIES = sharp.CITIES | {
    "mexico": (19.55, -99.0), "guadalajara": (20.62, -103.42), "monterrey": (25.75, -100.2), "santodomingo": (18.52, -69.85), "guatemala": (14.55, -90.58), "asuncion": (-25.33, -57.52),
    "accra": (5.65, -0.15), "dakar": (14.76, -17.3), "abidjan": (5.38, -3.95), "addis": (8.98, 38.85), "cairo": (30.0, 31.45), "johannesburg": (-25.95, 28.2), "kinshasa": (-4.4, 15.4),
    "luanda": (-8.95, 13.3), "lusaka": (-15.42, 28.35), "casablanca": (33.52, -7.65), "kigali": (-1.95, 30.13), "capetown": (-33.95, 18.65),
    "hyderabad": (17.46, 78.36), "pune": (18.6, 73.75), "bengaluru": (12.9, 77.68), "gurgaon": (28.42, 77.05), "dhaka": (23.83, 90.45), "jakarta": (-6.32, 106.7), "surabaya": (-7.33, 112.7),
    "manila": (14.35, 121.0), "hochiminh": (10.8, 106.8), "hanoi": (21.0, 105.75), "kualalumpur": (2.98, 101.65), "colombo": (6.88, 79.95)}
RESERVED = {"nairobi": (-1.25, 36.95), "lima": (-11.95, -77.0), "bangkok": (13.85, 100.65), "lagos": (6.5, 3.55), "bogota": (4.7, -74.15), "daressalaam": (-6.8, 39.15), "guayaquil": (-2.1, -79.95),
            "santacruz": (-17.78, -63.12), "phnompenh": (11.55, 104.85), "kampala": (0.33, 32.6)}
YEARS, SIZE, RADIUS = (2020, 2023), 256, 1.28
IMAGES = 12  # of each half-year at most. The app takes six, those of the main model first: average precision 0.550 instead of 0.555 on cities the trees had not seen


def km(lat, lon, places):
    return np.hypot((places[:, 0] - lat) * 111.2, (places[:, 1] - lon) * 111.2 * math.cos(math.radians(lat)))


def choose(city) -> list[tuple]:
    """Two windows with many new buildings and some at random: two for training, at least 12 km from the reserved places, or four for the test."""
    sharp.CITIES |= CITIES | RESERVED
    found = sharp.choose(city)  # eight and four
    if city in RESERVED:
        return found[:8:4] + found[8:]
    places = np.array(json.loads((W / "training/reserved_sites.json").read_text())["places"])
    return [w for w in found[:8:4] + found[8::2] if km(*w, places).min() > 12]


def window(path, lat, lon, years, answers=None):
    """Everything about one window, or nothing where images are missing. The images of the half-year are kept one by one, to try out how many it takes."""
    import world_test as wt
    if path.exists():
        return
    images = satellite.matching_images(lat, lon, *years, RADIUS)
    if not images:
        return print(path.stem, "no images", flush=True)
    halves = [satellite.season_images(lat, lon, single_buildings.middle([k["meta"]["date"] for k in i]), RADIUS, IMAGES) or i for i in images]
    lights, moved, shape = night_lights.two_years(lat, lon, *years), c._moved(lat, lon, RADIUS, *years), (SIZE, SIZE)
    out = {"answers": answers} if answers is not None else dict(zip(("old", "new"), (wt.building_map(lat, lon, y) for y in years)))
    y, shapes = answers if answers is not None else sharp.answers(out["old"], out["new"]), building_map.outlines(lat, lon, RADIUS)[0]
    small = {f"half_{k}": np.stack([np.nan_to_num(model.stacked(i) * 10000 + 1000, nan=0).round().astype(np.uint16) for i in h]) for k, h in enumerate(halves)}
    draft = path.with_suffix(".part")
    with draft.open("wb") as f:
        np.savez_compressed(f, lat=lat, lon=lon, before=np.stack([model.stacked(i) for i in images[0]]), after=np.stack([model.stacked(i) for i in images[1]]),
                            light=np.array([c.light(a["meta"]["sun"], b["meta"]["sun"], a["meta"]["date"], b["meta"]["date"], lat) for a, b in zip(*images)]),
                            night=c.night(lights[0], lights[1], lat, shape) if lights else c.night(None, None, lat, shape), change=c.change(moved[0] if moved else None, shape),
                            map=building_map.draw(shapes, lat, lon, RADIUS, shape), outdated=without_new(shapes, y, lat, lon), **small, **out)
    draft.rename(path)


def windows(folder, lidar=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    def chosen(city):  # every city is kept, so that a second start goes on where the first one ended
        listed = folder / f"{city}.json"
        if not listed.exists():
            listed.write_text(json.dumps(choose(city)))
        return json.loads(listed.read_text())
    with ThreadPoolExecutor(6) as pool:
        cities = dict(zip([*CITIES, *RESERVED], pool.map(chosen, [*CITIES, *RESERVED])))
    jobs = [(folder / f"{'test' if city in RESERVED else 'learn'}_{city}_{k:03d}.npz", *at, YEARS) for city, some in cities.items() for k, at in enumerate(some)]
    if lidar:
        with np.load(lidar) as d:
            jobs = [(folder / f"lidar_{n[:3]}_{n[3:]:0>3}.npz", float(d[f"{n}_lat"]), float(d[f"{n}_lon"]), tuple(d[f"{n}_years"].tolist()), d[n]) for n in d["names"].tolist()] + jobs
    random.Random(1).shuffle(jobs)

    def one(job):
        try:
            window(*job)
        except Exception as e:  # the next start tries it again
            print(job[0].stem, repr(e), flush=True)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(one, jobs))
    print(f"{len(list(folder.glob('*.npz')))} of {len(jobs)} windows")


# Training and test

NEW_PIXELS, OLD_PIXELS = 1500, 3000  # per window at most
OUTDATED = 1 / 3                     # share of the pixels where the new buildings are taken out of the map
MISSING = 0.1                        # share of the old buildings that are taken out along with them
LIDAR = 4                            # weight of the windows of New Zealand, there are only twelve
FOLDS, MODELS = 5, 3


def without_new(shapes, y, lat, lon, radius=RADIUS):
    """The map as if none of the new buildings had arrived there yet. Whole outlines are left out, also some of old buildings: a gap must not give the answer away,
    as it did when only the pixels of the new buildings were emptied."""
    from scipy import ndimage
    if not shapes:
        return building_map.draw(shapes, lat, lon, radius, y.shape)
    number, area, order = building_map.numbered(shapes, lat, lon, radius, y.shape)
    new = np.kron(y == 1, np.ones((building_map.FINE,) * 2, bool))
    gone = ndimage.maximum(new, number, np.arange(1, len(area) + 1)) > 0
    gone |= np.random.default_rng(0).random(len(area)) < MISSING
    return building_map.draw([shapes[i] for i in order[~gone]], lat, lon, radius, y.shape)


def look(path, half=IMAGES):
    """What the model sees in a window, the same with an outdated map, the answers, and the verdict of the app's model. half: images of the half-year."""
    c.THREADS = 1
    d = np.load(path)
    pairs = list(zip(d["before"], d["after"]))
    valid = [~np.isnan(a).any(0) & ~np.isnan(b).any(0) for a, b in pairs]
    layers = [c.layers(a, b, light, d["night"], d["change"]) for (a, b), light in zip(pairs, d["light"])]
    p, without = c._maps(iter(layers), valid, None, c.GROUPS["change"])
    y = d["answers"].copy() if "answers" in d.files else sharp.answers(d["old"], d["new"])
    y[~np.any(valid, 0)] = 255
    means = []
    for k in "01":
        x = d[f"half_{k}"][:half].astype(np.float32)
        x[x == 0] = np.nan
        with warnings.catch_warnings():  # pixels that are hidden in every image
            warnings.simplefilter("ignore")
            means.append((np.nanmean(x, 0) - 1000) / 10000)
    seen = path.parent / "seen" / f"{path.stem}_{half}.npy"  # all windows together are too much for the memory
    np.save(seen, single_buildings.features(np.mean(layers, 0, dtype=np.float32), p, without, *means, d["map"]))
    return None, single_buildings.on_the_map(d["outdated"]), y, np.nan_to_num(p)


def look_at(paths, half=IMAGES):
    (paths[0].parent / "seen").mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        out = list(pool.map(look, paths, [half] * len(paths)))
    return [np.load(p.parent / "seen" / f"{p.stem}_{half}.npy", mmap_mode="r") for p in paths], *list(zip(*out))[1:]


def fit(x, y, weight, seed):
    from catboost import CatBoostClassifier, Pool
    from combined_training import trees_of
    fitted = CatBoostClassifier(**sharp.SETTINGS, random_seed=seed, thread_count=c.THREADS).fit(Pool(x, y, weight=weight))
    trees = trees_of(fitted)
    assert np.abs(c.judge(x[:5000].T, trees) - fitted.predict_proba(x[:5000])[:, 1]).max() < 1e-4
    return trees


def table(paths, x, outdated, y, share):
    """Some pixels of every window: what is seen there, new or not, their weight, and the window. share: of these the map is replaced by the outdated one."""
    z, rows = np.random.default_rng(0), []
    for k, (path, a, old, b) in enumerate(zip(paths, x, outdated, y)):
        trust = LIDAR if path.stem.startswith("lidar") else 1
        for kind, most in ((1, NEW_PIXELS), (0, OLD_PIXELS)):
            at = np.flatnonzero(b == kind)
            if len(at):
                some = z.choice(at, min(len(at), most), False)
                v = a.reshape(len(a), -1)[:, some].T.copy()
                swap = z.random(len(some)) < share
                v[swap, -len(old):] = old.reshape(len(old), -1)[:, some[swap]].T
                rows.append((v, np.full(len(some), kind), np.full(len(some), trust * np.sqrt(len(at) / len(some)), np.float32), np.full(len(some), k)))
    return [np.concatenate(v) for v in zip(*rows)]


def columns(*names) -> np.ndarray:
    ends = np.cumsum(list(single_buildings.GROUPS.values()))
    return np.concatenate([np.arange(b - n, b) for (g, n), b in zip(single_buildings.GROUPS.items(), ends) if g in names])


def found_at(p, y, threshold) -> dict:
    """At a fixed threshold: share of the marked land that is new, share of new areas found by size (a third of the area is enough)."""
    from scipy import ndimage
    marked = sum(int(((v >= threshold) & (a != 255)).sum()) for v, a in zip(p, y))
    right = sum(int(((v >= threshold) & (a == 1)).sum()) for v, a in zip(p, y))
    out = {"right": round(right / max(marked, 1), 3), "recall": round(right / max(sum(int((a == 1).sum()) for a in y), 1), 3), "windows": len(y)}
    for name, low, high in (("under 500 m2", 0, 5), ("500 to 2,000 m2", 5, 20), ("over 2,000 m2", 20, 1e9)):
        hit = n = 0
        for v, a in zip(p, y):
            label, count = ndimage.label(a == 1)
            if count:
                size, part = np.bincount(label.ravel())[1:], ndimage.mean(v >= threshold, label, np.arange(1, count + 1))
                here = (size >= low) & (size < high)
                hit, n = hit + int((part[here] >= 1 / 3).sum()), n + int(here.sum())
        out[name] = {"found": round(hit / max(n, 1), 3), "areas": n}
    return out


VERSIONS = {"images alone": (("combined",), 0), "with the half-year": (("combined", "half-year"), 0), "with the map": (("combined", "map"), OUTDATED),
            "with both": (("combined", "half-year", "map"), OUTDATED), "with both, trained with the map as it is": (("combined", "half-year", "map"), 0)}


def train(folder):
    """Compares the versions on cities that the trees had not seen, sets the threshold there and trains the final trees with everything. The test comes later."""
    paths = sorted(p for p in Path(folder).glob("*.npz") if not p.stem.startswith("test_"))
    city = np.array([p.stem.split("_")[1] for p in paths])
    kind = np.array([p.stem.split("_")[0] for p in paths])
    x, outdated, y, app = look_at(paths)
    fold = {n: k % FOLDS for k, n in enumerate(sorted(set(city), key=lambda n: random.Random(n).random()))}
    fold = np.array([fold[n] for n in city])
    judged, tables = {"model of the app": list(app)}, {s: table(paths, x, outdated, y, s) for s in (0, OUTDATED)}
    for name, (groups, share) in VERSIONS.items():
        (rows, new, weight, window_of), some, judged[name], late = tables[share], columns(*groups), [None] * len(x), f"{name}, on an outdated map"
        if "map" in groups:
            judged[late] = [None] * len(x)
        for f in range(FOLDS):
            learn = fold[window_of] != f
            trees = fit(rows[learn][:, some], new[learn], weight[learn], 0)
            for k in np.flatnonzero(fold == f):
                judged[name][k] = single_buildings.probability(x[k][some], [trees])
                if "map" in groups:
                    judged[late][k] = single_buildings.probability(np.concatenate([x[k][:-len(outdated[k])], outdated[k]])[some], [trees])
        for v in (name, late) if "map" in groups else (name,):
            print(v, {k: sharp.scores([judged[v][i] for i in np.flatnonzero(kind == k)], [y[i] for i in np.flatnonzero(kind == k)]) for k in ("learn", "lidar")}, flush=True)
    np.savez_compressed(Path(folder).parent / "single_buildings_judged.npz", names=[p.stem for p in paths], y=np.stack(y), **{k: np.stack(v).astype(np.float16) for k, v in judged.items()})


def finish(folder, threshold):
    """The final trees from all windows for learning, and then, once, the test in the reserved countries."""
    threshold = float(threshold)
    paths = sorted(p for p in Path(folder).glob("*.npz") if not p.stem.startswith("test_"))
    x, outdated, y, _ = look_at(paths)
    rows, new, weight, _ = table(paths, x, outdated, y, OUTDATED)
    out, final = {"models": MODELS}, []
    for seed in range(MODELS):
        final.append(fit(rows, new, weight, seed))
        out |= {f"{k}_{seed}": v for k, v in final[-1].items()}
    np.savez_compressed(model.FOLDER / f"{single_buildings.NAME}.npz", **out)
    some = columns("combined", "half-year")  # the same training without the map, for comparison
    without = [fit(rows[:, some], new, weight, seed) for seed in range(MODELS)]
    tested = sorted(Path(folder).glob("test_*.npz"))
    x, outdated, y, app = look_at(tested)
    judged = {"with the map": [single_buildings.probability(v, final) for v in x], "without the map": [single_buildings.probability(v[some], without) for v in x], "model of the app": list(app),
              "with an outdated map": [single_buildings.probability(np.concatenate([v[:-len(o)], o]), final) for v, o in zip(x, outdated)]}
    np.savez_compressed(Path(folder).parent / "single_buildings_test.npz", names=[p.stem for p in tested], y=np.stack(y), **{k: np.stack(v).astype(np.float16) for k, v in judged.items()})
    write_down(folder, threshold)


def write_down(folder, threshold):
    """models/single_buildings.json from the verdicts that train() and finish() stored."""
    threshold = float(threshold)
    with np.load(Path(folder).parent / "single_buildings_test.npz") as d:
        names, y, judged = d["names"].tolist(), d["y"], {k: d[k].astype(np.float32) for k in ("with the map", "without the map", "with an outdated map", "model of the app")}
    at_random = [i for i, n in enumerate(names) if int(n[-1]) >= 2]
    with np.load(Path(folder).parent / "single_buildings_judged.npz") as d:
        lidar = [i for i, n in enumerate(d["names"].tolist()) if n.startswith("lidar")]
        new_zealand = found_at(d["with both"][lidar].astype(np.float32), d["y"][lidar], threshold)
        learned = len(d["names"])
    info = {"threshold": threshold, "windows": learned, "answers": "Google Open Buildings 2.5D Temporal, 2020 against 2023, and laser scans in New Zealand",
            "test": {"way": "nine countries where nothing was ever trained, answers from Google; New Zealand: every city judged by trees that never saw it, answers from laser scans",
                     "reserved countries": found_at(judged["with the map"], y, threshold), "reserved countries, windows chosen at random": found_at(judged["with the map"][at_random], y[at_random], threshold),
                     "New Zealand": new_zealand, **{k: found_at(judged[k], y, threshold) for k in ("without the map", "with an outdated map")},
                     "when half of the marked land is right": {k: sharp.scores(v, y) for k, v in judged.items()}}}
    (model.FOLDER / f"{single_buildings.NAME}.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    {"windows": windows, "train": train, "finish": finish, "write_down": write_down}[sys.argv[1]](*sys.argv[2:])
