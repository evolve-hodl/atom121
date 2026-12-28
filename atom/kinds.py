"""What was built, and what disappeared: small trees of our own that recognise new solar parks and lost forest.

atom/combined.py says where something new was built, not what it is, and it does not look for lost forest. Finished maps fill both gaps (atom/known.py), but
they end: the outlines of solar parks in mid-2024, the forest map with its last year. What came after that only shows in the images. So the same kind of model
got two more answers, for the same image pairs:
  solar  a new solar park
  lost   forest that is gone. Only asked where the forest map saw trees, and only used for the time after its last year, because the map is better before that

Each answer has two judges with trees of their own:
  finished years    know how far the yearly description of AlphaEarth moved (atom/second_opinion.py). The one for solar parks also knows how much the
                    description looks like a solar park and like forest, before and after: two numbers a year, from 64 weights each
  the running year  has no description yet, so its judges must not wait for one. The one for solar parks sees images, light, light at night and what the
                    surroundings look like. The one for forest also gets the 64 numbers of the first year, which tell what kind of forest it was
The one for solar parks in the running year is asked about every period that ends after the outlines. The descriptions alone take some bare slopes for a park, so
they cannot add land where this judge is nearly sure that there is none (ruled_out), and a park that no register can know yet gets its name more easily if it
sees the park as well (atom/known.py).
Which of these inputs help was decided at places that the trees had not seen, also in whole world regions that were left out of the training.
Bare trees in March look felled, so image pairs from the same time of the year have to agree before forest counts as lost (Lost.within).

The trees are in models/solar_and_forest.npz, thresholds and results in the .json next to it. An answer that failed its test has no threshold there and is not
used. training/kinds_training.py made them from open data, not on Kaggle, so commercial use is possible.
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache, partial
from typing import Callable, NamedTuple

import cv2
import numpy as np

from atom import model, second_opinion
from atom.sources import forest, solar_parks

NAME = "solar_and_forest"
JUDGES = "solar", "lost", "solar, running year", "lost, running year"
IMAGES = JUDGES[2]  # sees a solar park in the images alone, without the yearly descriptions
SHOWN = 61  # the layers of combined.layers() before this one do not come from the yearly descriptions
LEAST, CORE = 50, 25  # connected pixels of 10 m that an area needs (half a hectare, smaller ones were not tested), and how many of them have to be sure
CLEAR = 0.2  # share of the image pairs that has to be free of clouds before lost forest can be seen
DOUBT, WIDE = 0.1, (15, 15)  # least probability of a solar park in the images alone that the yearly descriptions need to add one, and the square of pixels whose mean counts
SEASON = 20  # days of the year between the two images of a pair. Pairs that are farther apart cannot decide alone that forest is gone, unless there is no better one
WAYS = {"all data": JUDGES[:2], "running year": (JUDGES[0], *JUDGES[2:]), "without change": JUDGES[2:]}  # who can say something, by what is known (combined.new_construction)


def fingerprint() -> str:
    """Tells the trees of one training from those of another."""
    return hashlib.sha256((model.FOLDER / f"{NAME}.npz").read_bytes()).hexdigest()[:16]


def info() -> dict | None:
    """What is known about the trees: thresholds, inputs, results. None if one of the two files is missing or they come from different trainings: the .json is
    public and the trees are not, so they can arrive at different times."""
    path = model.FOLDER / f"{NAME}.json"
    if not path.exists() or not path.with_suffix(".npz").exists():
        return None
    known = json.loads(path.read_text())
    if known["trees"] == fingerprint():
        return known
    print(f"[kinds] models/{NAME}.npz and its .json come from different trainings, they are not used", flush=True)
    return None


@lru_cache
def _sets(mark: str) -> list[dict]:
    """Several sets of trees, each trained with other places left out: {judge: trees, "likeness": (2, 65) weights}. mark: fingerprint() of the file."""
    with np.load(model.FOLDER / f"{NAME}.npz", allow_pickle=False) as d:
        return [{"likeness": d[f"likeness_{i}"]} | {j: {k: d[f"{k}_{n}_{i}"] for k in ("feature", "border", "leaf", "bias")} for n, j in enumerate(JUDGES)} for i in range(int(d["sets"]))]


def likeness(raw: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """How much stored yearly descriptions (64, ...) look like a solar park and like forest, above 0 = rather yes. weights: 64 for each, and a constant."""
    return np.tensordot(weights[:, :64], second_opinion.unit_vectors(raw), 1) + weights[:, 64].reshape(-1, *[1] * (raw.ndim - 1))


def around(x: np.ndarray) -> np.ndarray:
    """23 more layers for an image pair, from its combined.layers(): what the surroundings of every pixel look like. They tell a field of panels from a dark roof in
    a town. The six bands in a square of 310 m before and after, and of 90 m after, how uneven near infrared, shortwave infrared and vegetation are over 90 m
    after, and how uneven the brightness is over 310 m before and after."""
    from atom.combined import _mean, _roughness  # combined imports this file
    before, after = x[:11], x[11:22]
    return np.concatenate([_mean(before[:6], 31), _mean(after[:6], 31), _mean(after[:6], 9), _roughness(after[[3, 4, 6]], 9), _roughness(before[10:], 31), _roughness(after[10:], 31)])


def rows(judge: str, inputs: str, x, wide, like, raw) -> list[np.ndarray]:
    """What a judge sees, one row for every feature. x: combined.layers(), wide: around(), like: solar before, forest before, solar after, forest after, raw: 64
    numbers of the first year, 64 of the last. inputs: "images", "+likeness" or "+describe", each has everything that the one before it has, and "+context" behind
    it for the surroundings."""
    now, own = judge.endswith("running year"), inputs.removesuffix("+context")
    return [*(x[:SHOWN] if now else x), *(wide if own != inputs else ()), *(like[:2 if now else 4] if own != "images" else ()), *(raw[:64 if now else 128] if own == "+describe" else ())]


def cloudy(x) -> np.ndarray:
    """Pixels where one of the two images looks like a cloud or haze that the scene classification of Sentinel-2 missed: bluer than the ground is for its red, and
    not much darker in the near infrared than in the shortwave infrared. Both are tests of Fmask (Zhu and Woodcock 2012). x: rows of combined.layers(). Clouds
    were the most frequent reason for wrongly marked forest."""
    return np.logical_or(*((x[k] - x[k + 2] / 2 > 0.05) & (x[k + 3] > 0.75 * x[k + 4]) for k in (0, 11)))  # blue, red, both infrareds, before and after


def marked(p: np.ndarray, low: float, high: float) -> np.ndarray:
    """Areas of at least LEAST connected pixels with a probability from `low` on, if CORE of these reach `high`. So an area needs a sure core, and then it counts as
    a whole. With one threshold for both, more parks were missed or more fields were marked."""
    n, area = cv2.connectedComponents((np.nan_to_num(p) >= low).astype(np.uint8), connectivity=8)
    keep = (np.bincount(area.ravel(), minlength=n) >= LEAST) & (np.bincount(area.ravel(), (np.nan_to_num(p) >= high).ravel(), minlength=n) >= CORE)
    keep[0] = False
    return keep[area]


def ruled_out(p: np.ndarray) -> np.ndarray:
    """Where the images nearly rule out a solar park. p: what their judge says, NaN = never visible. The mean of the surroundings counts, because single pixels
    inside a park can look like anything. With yearly descriptions alone a park sometimes spills over the bare ground around it, to more than three times its
    size. At the places of the training this takes away 15% of the marked land that lies outside of every known park, and 1% of that inside of them. The last
    description was one year older than the images there, as in the running year."""
    return cv2.blur(np.nan_to_num(p).astype(np.float32), WIDE) < DOUBT * cv2.blur(np.isfinite(p).astype(np.float32), WIDE)


def needs(judge: str, inputs: str) -> tuple[bool, bool]:
    """Does a judge need the yearly description of the first year, and that of the last one? In finished years at least to know how far it moved."""
    now = judge.endswith("running year")
    return not now or not inputs.startswith("images"), not now


class Lost(NamedTuple):
    """What the trees say about lost forest. They do not know where forest stood, whoever asks has to tell (atom/known.py)."""
    p: np.ndarray  # probability, NaN = never visible
    clear: np.ndarray  # share of the image pairs without clouds
    low: float
    high: float
    season: np.ndarray | None = None  # the probability in the pairs from the same time of the year, NaN = cloudy in all of them

    def within(self, forest: np.ndarray) -> np.ndarray:
        """Lost forest. The pairs from the same time of the year have to agree on every area: trees that are still bare in March look felled in April. At the
        places of the training that takes away 1% of what is marked, and most of it was wrong."""
        m = marked(np.where(forest, self.p, 0), self.low, self.high)
        if self.season is None:
            return m
        n, area = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
        told = np.isfinite(self.season) & m
        pixels = np.bincount(area[told], minlength=n)
        return (m & ((pixels == 0) | (np.bincount(area[told], self.season[told], minlength=n) >= self.low * pixels))[area])

    def hidden(self, forest: np.ndarray) -> float:
        """Percent of the forest that clouds hid in every pair of images."""
        return 100 * float((np.nan_to_num(self.clear) < CLEAR)[forest].mean()) if forest.any() else 0.0


class Panel:
    """Judges for one place. sets: see _sets(), inputs and thresholds: of every judge, asked: the ones that have a say here. first, last: yearly descriptions of its
    first and last year (second_opinion.described), None if there is none. apart: for every image pair, how many days of the year lie between its images.
    combined._maps() asks its questions() about one pair after the other and lets it listen() to the answers. Then it knows the areas()."""

    def __init__(self, sets: list[dict], inputs: dict, asked: list[str], first: np.ndarray | None, last: np.ndarray | None, shape: tuple[int, int], thresholds: dict | None = None, apart: list[int] = ()):
        self.sets, self.inputs, self.asked, self.first, self.last, self.shape, self.thresholds = sets, inputs, asked, first, last, shape, thresholds
        self.season = [a <= max(SEASON, min(apart)) for a in apart]
        self.answers, self.seen = [], []
        some = first if first is not None else last
        if some is not None:
            n = np.arange(some[0].size).reshape(some.shape[1:])
            self.cell = second_opinion.to_grid(n, shape).ravel()  # pixel of the descriptions under every pixel of the images
            none = np.zeros((64, *some.shape[1:]), np.int8)
            self.raw = np.concatenate([none if v is None else v for v in (first, last)]).reshape(128, -1)
            self.like = [np.concatenate([likeness(v, s["likeness"]) for v in np.split(self.raw, 2)]) for s in sets]

    def _at(self, v: np.ndarray, part: slice) -> np.ndarray:
        """What the yearly descriptions say, v (rows, their pixels), at some pixels of the images. Every row in one piece, otherwise judge() takes several times as long."""
        return np.ascontiguousarray(v[:, self.cell[part]], np.float32)

    def questions(self, x: np.ndarray) -> list[tuple[int, Callable[[slice], np.ndarray]]]:
        """What to ask about an image pair, x: its combined.layers(). For every judge in every set the number of its map, and a function that answers for some of
        the pixels. The answers for a map add up to a probability. The last map says whether the pair is free of clouds. Where it is not, it has no say about
        forest."""
        from atom.combined import judge  # combined imports this file
        wide = around(x).reshape(23, -1) if any(self.inputs[j].endswith("+context") for j in self.asked) else None
        x = x.reshape(len(x), -1)
        clear = ~cloudy(x)

        def ask(i: int, j: str, part: slice) -> np.ndarray:
            inputs = self.inputs[j]
            like = None if inputs.startswith("images") else self._at(self.like[i], part)
            raw = self._at(self.raw[:64 if j.endswith("running year") else 128], part) if inputs.startswith("+describe") else None
            p = judge(rows(j, inputs, x[:, part], None if wide is None else wide[:, part], like, raw), self.sets[i][j]) / len(self.sets)
            return p * clear[part] if j.startswith("lost") else p
        return [(k, partial(ask, i, j)) for i in range(len(self.sets)) for k, j in enumerate(self.asked)] + [(len(self.asked), lambda part: clear[part])]

    def listen(self, answers: np.ndarray, seen: np.ndarray) -> None:
        """answers: the maps for one image pair, seen: the pixels that it shows."""
        self.answers.append(answers)
        self.seen.append(seen)

    def said(self) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """The probability of every judge, the mean over all image pairs. NaN where nothing was visible or where a yearly description that it needs has a gap, for
        example over the sea. Lost forest only counts the pairs without clouds, their share is the second result."""
        from atom.combined import _average
        *maps, clear = _average(self.answers, self.seen)
        whole = [None if v is None else second_opinion.to_grid((v != second_opinion.NONE).all(0), self.shape) for v in (self.first, self.last)]
        out = {}
        for j, p in zip(self.asked, maps):
            known = np.logical_and.reduce([np.ones(self.shape, bool)] + [w for w, needed in zip(whole, needs(j, self.inputs[j])) if needed])
            out[j] = np.where(known, p / np.maximum(clear, CLEAR) if j.startswith("lost") else p, np.nan)
        return out, clear

    def _in_season(self, j: str) -> np.ndarray | None:
        """What a judge says about the pairs from the same time of the year alone. NaN where all of them are cloudy, None if that is unknown."""
        from atom.combined import _average
        if not self.season:
            return None
        k = self.asked.index(j)
        p, clear = _average(*zip(*[(a[[k, -1]], s) for a, s, same in zip(self.answers, self.seen, self.season) if same]))
        return np.where(np.nan_to_num(clear) >= CLEAR, p / np.maximum(clear, CLEAR), np.nan)

    def areas(self) -> dict[str, np.ndarray | Lost | None]:
        """What follows from it: the pixels of new "solar" parks, those that the "images" alone show, and what can be said about "lost" forest. None if nobody could
        say."""
        out, (said, clear) = {"solar": None, "images": None, "lost": None}, self.said()
        for j, p in said.items():
            if j.startswith("lost"):
                out["lost"] = Lost(p, clear, *self.thresholds[j], self._in_season(j))
            else:
                if j != IMAGES and IMAGES in said:
                    p = np.where(ruled_out(said[IMAGES]), 0, p)
                m = marked(p, *self.thresholds[j])
                out["solar"] = m if out["solar"] is None else out["solar"] | m
                out["images"] = m if j == IMAGES else out["images"]
        return out


def descriptions(lat: float, lon: float, radius_km: float, since: int, last: int | None) -> tuple[np.ndarray | None, np.ndarray | None]:
    """The yearly descriptions of the first and the last year of a comparison, None where there is none or where it cannot be loaded. For the change of the
    embeddings both were loaded already, then they come from the cache. That of the first year is also there when the second one is still running."""
    def one(year):
        try:
            return second_opinion.described(lat, lon, radius_km, year) if year and second_opinion.years()[0] <= year <= second_opinion.years()[1] else None
        except Exception as e:
            print(f"[kinds] description of {year}: {e!r}", flush=True)
    return (one(since), one(last)) if info() else (None, None)


def panel(way: str, until: int, first: np.ndarray | None, last: np.ndarray | None, shape: tuple[int, int], apart: list[int] = ()) -> Panel | None:
    """The judges that can say something new about a place, None if there are none. way: what is known, see WAYS. until: year of the last images, up to the end of
    the forest map nobody else has to look for lost forest, and up to the end of the outlines nobody has to look at the images alone. The rest: see Panel. An
    answer that failed its test has no thresholds."""
    known = info()
    if not known:
        return None
    there = first is not None, last is not None
    asked = [j for j in JUDGES if (j in WAYS[way] or j == IMAGES and until > solar_parks.OUTLINES) and known["thresholds"][j] and (until > forest.LAST or not j.startswith("lost")) and all(t or not n for t, n in zip(there, needs(j, known["inputs"][j])))]
    return Panel(_sets(known["trees"]), known["inputs"], asked, first, last, shape, known["thresholds"], apart) if asked else None
