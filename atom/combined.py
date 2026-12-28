"""New construction from several kinds of data at once. No graphics card needed.

One satellite image can mislead: low sun, a dry month or wet ground look like change. This model therefore sees, for every pixel of 10 m,
  colours   Sentinel-2 before and after in six bands, two of them infrared, and how they changed, here and in the surroundings
  light     where the sun stood and the time of year of both images
  night     light at night around the place in both years (VIIRS)
  change    how far the yearly embeddings of AlphaEarth moved (atom/second_opinion.py). They sum up all optical, thermal and radar images of a year
Up to three image pairs of the same season are judged one by one and averaged.

Night light and change were left out at random while training, so the model also works where they are missing.
The running year has no embeddings yet. Then those of the year before are used, and what was built since has to show in the images alone.
Coordinates are left out on purpose: the model would learn places by heart instead of what new construction looks like.

The model is a set of small decision trees, trained by training/combined_training.py on open data only and not on Kaggle, so commercial use is
possible. The trees are in models/new_construction_combined.npz, how good they are is in the .json next to it.

If its files are there, a network that sees shapes judges the same pairs too, and the mean of both counts (atom/construction_network.py). More trees of the
same kind say on the way what is a new solar park and where forest was lost (atom/kinds.py).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from functools import lru_cache

import cv2
import numpy as np
from scipy import ndimage

from atom import construction_network, kinds, model, progress, second_opinion
from atom.sources import night_lights, satellite

NAME = "new_construction_combined"
FIRST_YEAR = 2017
GROUPS = {"colours": 50, "light": 7, "night": 4, "change": 3}  # columns of each group, in this order
THRESHOLD = {"all data": "threshold", "running year": "threshold_running_year", "without change": "threshold_without_change"}  # names in the .json
THREADS = 4  # more than that mostly wait for each other
ROWS = 1 << 16  # for the same reason there is only one thread for so many pixels
MOST = 1 << 19  # pixels that a thread judges at once, to save memory


# What the model sees

def _mean(a: np.ndarray, size: int) -> np.ndarray:
    return ndimage.uniform_filter(a, (0, size, size), mode="nearest")


def _with_indices(x: np.ndarray) -> np.ndarray:
    """The six bands, then vegetation, built-up, bare soil and water index and the brightness."""
    blue, green, red, nir, swir, _ = x
    e = 1e-3
    return np.concatenate([x, np.stack([(nir - red) / (nir + red + e), (swir - nir) / (swir + nir + e), ((swir + red) - (nir + blue)) / (swir + red + nir + blue + e),
                                        (green - swir) / (green + swir + e), (blue + green + red) / 3])])


def _roughness(x: np.ndarray, size: int, mean: np.ndarray | None = None) -> np.ndarray:
    mean = _mean(x, size) if mean is None else mean
    return np.sqrt(np.maximum(_mean(x ** 2, size) - mean ** 2, 0))


def colours(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """Two images (6, height, width) as reflectance -> 50 layers: both dates, change over 30 m and 90 m, how uneven the change and both images are."""
    def filled(x):  # gaps get the usual value of the image, they are left out of the result later
        return np.where(np.isnan(x), np.nan_to_num(np.nanmedian(x, (1, 2), keepdims=True)), x)
    a, b = (_with_indices(np.clip(filled(x.astype(np.float32)), -0.05, 1.5)) for x in (before, after))
    d = b - a
    wide = _mean(d, 9)
    some = [0, 3, 4, 10]  # blue, near infrared, shortwave infrared, brightness
    return np.concatenate([a, b, _mean(d, 3), wide, _roughness(d[some], 9, wide[some]), _roughness(a[10:], 5), _roughness(b[10:], 5)])


def light(sun_before, sun_after, day_before: str, day_after: str, lat: float) -> np.ndarray:
    """Seven numbers: height of the sun before, after and the difference, how far it moved sideways, time of year (southern hemisphere shifted by half
    a year), and how far apart the two dates are within the year. sun = elevation and azimuth in degrees."""
    (e0, a0), (e1, a1) = sun_before, sun_after
    d0, d1 = (dt.date.fromisoformat(d).timetuple().tm_yday for d in (day_before, day_after))
    year = 2 * np.pi / 365.25
    season = year * (d0 + (182 if lat < 0 else 0))
    return np.array([e0, e1, e1 - e0, np.cos(np.radians(a1 - a0)), np.cos(season), np.sin(season), np.cos(year * (d1 - d0))], np.float32)


def night(boxes, centre, lat: float, shape, metres: float = 10) -> np.ndarray:
    """Light at night before and after, the difference, and the mean difference of the surroundings (about 5 km). NaN if there is none.
    boxes: both years, pixels of 15 arc seconds around the place. centre: row and column of the place in them."""
    out = np.full((4, *shape), np.nan, np.float32)
    if boxes is None or not np.isfinite(boxes).any((1, 2)).all():
        return out
    a, b = np.log1p(np.maximum(np.nan_to_num(boxes), 0))
    step = metres * 240 / 111_320  # one pixel of the image in pixels of the night light
    rows, columns = (c + (np.arange(n) - (n - 1) / 2) * step / k for c, n, k in zip(centre, shape, (1, np.cos(np.radians(lat)))))

    def at(v, first=0):  # value at every pixel of the image, in between interpolated
        r, c = (np.arange(first, first + n) for n in v.shape)
        v = np.stack([np.interp(rows, r, column) for column in v.T], 1)
        return np.stack([np.interp(columns, c, row) for row in v])
    half = night_lights.HALF
    around = ndimage.uniform_filter(b - a, 2 * half + 1)[half:len(a) - half, half:len(a) - half]
    out[0], out[1], out[3] = at(a), at(b), at(around, half)
    out[2] = out[1] - out[0]
    return out


def change(c: np.ndarray | None, shape) -> np.ndarray:
    """Change of the embeddings here, over 50 m and over 90 m. NaN where it is unknown."""
    if c is None:
        return np.full((3, *shape), np.nan, np.float32)
    c = second_opinion.to_grid(c, shape).astype(np.float32)[None]
    known = np.isfinite(c).astype(np.float32)
    share = {k: _mean(known, k) for k in (5, 9)}
    return np.concatenate([c, *(np.where((known > 0) & (share[k] > 0), _mean(np.nan_to_num(c), k) / np.maximum(share[k], 1e-6), np.nan) for k in (5, 9))]).astype(np.float32)


def layers(before, after, light_values, night_layers, change_layers) -> np.ndarray:
    """Everything for one image pair: (64, height, width), in the order of GROUPS."""
    constant = np.broadcast_to(np.asarray(light_values, np.float32)[:, None, None], (GROUPS["light"], *before.shape[1:]))
    return np.concatenate([colours(before, after), constant, night_layers, change_layers], dtype=np.float32)


# The trees

def fingerprint() -> str:
    """Tells the trees of one training from those of another."""
    return hashlib.sha256((model.FOLDER / f"{NAME}.npz").read_bytes()).hexdigest()[:16]


def available() -> bool:
    """Both files are there and belong together. The .json is public and the trees are not, so they can arrive at different times, and the thresholds of one
    training are wrong for the trees of another."""
    if not (model.FOLDER / f"{NAME}.npz").exists() or not (model.FOLDER / f"{NAME}.json").exists():
        return False
    trees = json.loads((model.FOLDER / f"{NAME}.json").read_text()).get("trees")
    if trees in (None, fingerprint()):
        return True
    print(f"[combined] models/{NAME}.npz and its .json come from different trainings, the older model is used instead", flush=True)
    return False


def second_judge() -> dict | None:
    """What is known about the network of atom/construction_network.py. None if it is missing, has no say or was measured together with other trees."""
    info = construction_network.info() if available() else None
    if info and info.get("trees") != fingerprint():
        print(f"[combined] models/{construction_network.NAME}.json was not measured with these trees, the network is not used", flush=True)
        return None
    return info if info and info["thresholds"] else None


@lru_cache
def _trees() -> list[dict]:
    with np.load(model.FOLDER / f"{NAME}.npz", allow_pickle=False) as d:
        return [{k: d[f"{k}_{i}"] for k in ("feature", "border", "leaf", "bias")} for i in range(int(d["models"]))]


def judge(x, trees: dict, hide: int = 0) -> np.ndarray:
    """Probability for every pixel of x (features, pixels), which can also be a list of rows. Every tree asks the same few questions of all pixels, the answers
    together give the leaf. A missing value answers no.
    hide: two verdicts (2, pixels), the second as if the last `hide` features were missing. Costs little more than one, the questions are the same."""
    score = np.full((2 if hide else 1, len(x[0])), trees["bias"], np.float32)
    leaf, values = np.empty(len(x[0]), np.uint8), np.zeros(256, np.float32)
    for feature, border, value in zip(trees["feature"], trees["border"], trees["leaf"]):
        leaf[:] = 0
        for k, (f, b) in enumerate(zip(feature, border)):
            leaf |= (x[f] > b).view(np.uint8) << np.uint8(k)
        values[:len(value)] = value
        score[0] += cv2.LUT(leaf, values).ravel()  # value[leaf], but faster
        if hide:
            shown = np.packbits(feature < len(x) - hide, bitorder="little")[0]  # one bit per question, as in leaf
            score[1] += cv2.LUT(leaf & shown, values).ravel()
    p = 1 / (1 + np.exp(-score))
    return p if hide else p[0]


def smooth(p: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """A little blur against single pixels. Gaps do not pull down their neighbours and stay NaN."""
    around = np.maximum(ndimage.gaussian_filter(seen.astype(np.float32), 0.8), 1e-6)
    return np.where(seen, ndimage.gaussian_filter(np.where(seen, p, 0), 0.8) / around, np.nan)


def _average(verdicts, valid: list[np.ndarray]) -> list[np.ndarray]:
    """verdicts: one or more maps (maps, height, width) for one image pair after the other. Mean of every map over the pairs, each pixel only over those that
    show it, and a little blurred. NaN where none does."""
    total, count = 0, np.zeros(valid[0].shape, np.float32)
    for ok, p in zip(valid, verdicts):
        total = total + np.where(ok, p, 0)
        count += ok
    return [smooth(v / np.maximum(count, 1), count > 0) for v in total]


def _maps(pairs, valid: list[np.ndarray], models: list[dict] | None, hide: int = 0, also=None) -> list[np.ndarray]:
    """Mean over all image pairs (layers() of each) and all trained models. One map, or two with `hide` (see judge).
    also: judges that say more about the same pixels (kinds.Panel). They are asked on the way and keep their answers."""
    models, shape, size, own = models or _trees(), valid[0].shape, valid[0].size, 2 if hide else 1
    parts = [slice(i, i + MOST) for i in range(0, size, MOST)]

    def verdict(x, seen) -> np.ndarray:
        """Of all judges on one image pair. Every thread asks one set of trees about as many pixels as possible."""
        more = also.questions(x) if also else []
        x = x.reshape(len(x), -1)
        jobs = [(k, f, part) for k, f in [(slice(own), lambda part, m=m: judge(x[:, part], m, hide)) for m in models] + [(own + k, f) for k, f in more] for part in parts]
        p = np.zeros((own + len({k for k, _ in more}), size), np.float32)
        for (k, _, part), said in zip(jobs, pool.map(lambda job: job[1](job[2]), jobs)):
            p[k, part] += said
        p = p.reshape(-1, *shape)
        if also:
            also.listen(p[own:], seen)
        return p[:own] / len(models)
    with ThreadPoolExecutor(min(THREADS, max(1, size // ROWS))) as pool:  # NumPy lets go of the lock while it compares
        return _average(map(verdict, pairs, valid), valid)  # one pair after the other, a large one takes a quarter of a gigabyte


def probability(pairs, valid: list[np.ndarray], models: list[dict] | None = None) -> np.ndarray:
    """Probability of new construction from the layers() of all image pairs and the pixels that each of them shows."""
    return _maps(pairs, valid, models)[0]


def running_year(pairs, valid: list[np.ndarray], models: list[dict] | None = None) -> np.ndarray:
    """For layers whose change ends a year before the last images. Land that changed until then is judged with all data. What was built later did not
    change yet in the embeddings, which would speak against it, so everything is judged once more without them. The higher probability counts."""
    return np.fmax(*_maps(pairs, valid, models, GROUPS["change"]))


def network(pairs, valid: list[np.ndarray], night_layers: np.ndarray, change_layers: np.ndarray, running: bool = False) -> list[np.ndarray]:
    """Its two outputs (atom/construction_network.py), averaged over all pairs like the trees. pairs: images before and after (6, height, width) and light()
    of the network. running: the change ends a year before the last images, see running_year()."""
    known = [construction_network.evidence(night_layers, c) for c in ([change_layers, np.full_like(change_layers, np.nan)] if running else [change_layers])]
    maps = _average((np.concatenate([construction_network.outputs(*pair, e) for e in known]) for pair in pairs), valid)
    return [np.fmax(*maps[i::2]) if running else maps[i] for i in range(2)]


# At a place

def _night_box(radius_km: float, lat: float) -> int:
    """Half the width of the night light box: the usual surroundings, and more for a larger area."""
    return night_lights.HALF + max(0, int(np.ceil((radius_km - 1.28) / 0.464 / np.cos(np.radians(lat)))))


def new_construction(place: dict, since: int, until: int, keep: bool = False) -> dict | None:
    """Probability of new construction between two years on the pixel grid of the place (NaN = never visible), with the threshold that belongs to it and
    what it is based on: the days of the images, the last year of the embeddings ("change") and the years of the night light, None where one is missing.
    unread: which of the two exist but could not be loaded this time. network: whether it had a say. kinds: what more judges say about new "solar" parks and
    "lost" forest (kinds.Panel.areas), None if there are none. None if the model or clear images are missing.
    keep: also return what the trees saw and said, for atom/sharp.py: the mean "layers" of the pairs, their verdict "trees" and the one "without_change"."""
    if not available() or since < FIRST_YEAR:
        return None
    lat, lon, radius = place["lat"], place["lon"], place["radius_km"]
    unread, took = [], {}

    def load(name, f, *a):
        """A source that cannot be reached is left out, the model works without it. Only the images are needed."""
        start = time.time()
        try:
            return f(*a)
        except Exception as e:
            if name == "images":
                raise
            print(f"[combined] {name}: {e!r}", flush=True)
            unread.append(name)
        finally:
            took[name] = time.time() - start
    with ThreadPoolExecutor(3) as pool:
        progress.say("Loading image pairs of the same season")
        images = pool.submit(copy_context().run, load, "images", satellite.matching_images, lat, lon, since, until, radius)  # with the context it can say how far it is
        lights = pool.submit(load, "night", night_lights.two_years, lat, lon, since, until, _night_box(radius, lat))
        moved = pool.submit(load, "change", _moved, lat, lon, radius, since, until)
        images = images.result()
        progress.say("Loading light at night and a yearly summary of all images")
        lights, moved = lights.result(), moved.result()
    if images is None:
        return None
    start, shape = time.time(), images[0][0]["bands"]["red"].shape
    night_layers = night(lights[0], lights[1], lat, shape) if lights else night(None, None, lat, shape)
    moved, last = moved or (None, None)
    change_layers = change(moved, shape)
    described = kinds.descriptions(lat, lon, radius, since, last)

    total = 0

    def sun_and_days(a, b):
        return *((i["meta"].get("sun") or (np.nan, np.nan)) for i in (a, b)), a["meta"]["date"], b["meta"]["date"]

    def pair(a, b):
        nonlocal total
        x = layers(model.stacked(a), model.stacked(b), light(*sun_and_days(a, b), lat), night_layers, change_layers)
        if keep:
            total = total + x / len(valid)
        return x
    valid = [~np.isnan(model.stacked(a)).any(0) & ~np.isnan(model.stacked(b)).any(0) for a, b in zip(*images)]
    progress.say("Judging every pixel")
    way = "without change" if last is None else "all data" if last == until else "running year"
    day = lambda i: dt.date.fromisoformat(i["meta"]["date"]).timetuple().tm_yday  # noqa: E731
    panel = kinds.panel(way, until, *described, shape, [satellite._days_apart(day(a), day(b)) for a, b in zip(*images)])
    hide = GROUPS["change"] if keep or way == "running year" else 0
    maps = _maps(map(pair, *images), valid, None, hide, panel)
    p = np.fmax(*maps[:2]) if way == "running year" else maps[0]  # see running_year()
    kept = {"layers": total, "trees": p, "without_change": maps[1]} if keep else {}
    own = panel.areas() if panel else None
    threshold = json.loads((model.FOLDER / f"{NAME}.json").read_text())[THRESHOLD[way]]
    took["judged"] = time.time() - start
    known = (second_judge() or {}).get("thresholds", {})
    network_asked = way in known  # it only has a say where that was measured to help
    if network_asked:
        progress.say("Asking the second model")
        start = time.time()
        try:
            seen = ((model.stacked(a), model.stacked(b), construction_network.light(*sun_and_days(a, b))) for a, b in zip(*images))
            p = construction_network.together(p, *network(seen, valid, night_layers, change_layers, way == "running year"), known[way])
            threshold = known[way]["together"]
        except Exception as e:  # not enough memory on the graphics card, for example. The trees can do it alone
            print(f"[combined] network: {e!r}", flush=True)
            network_asked = False
        took["network"] = time.time() - start
    print(f"[combined] {lat}, {lon}, {2 * radius:g} km:", ", ".join(f"{k} {v:.0f} s" for k, v in took.items()), flush=True)
    return {"p": p, "threshold": threshold, "before": [i["meta"]["date"] for i in images[0]], "after": [i["meta"]["date"] for i in images[1]],
            "change": last, "night": lights[2] if lights else None, "unread": sorted(unread), "network": network_asked, "kinds": own, **kept}


def _moved(lat, lon, radius_km, since, until) -> tuple[np.ndarray, int] | None:
    """Change of the embeddings and its last year, which is an earlier one as long as those of the last year are not out."""
    covered = second_opinion.covered_years(since, until)
    c = second_opinion.change(lat, lon, radius_km, *covered[:2]) if covered else None
    return None if c is None else (c, covered[1])
