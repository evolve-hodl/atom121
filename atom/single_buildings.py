"""Single new buildings anywhere in the world, from Sentinel-2 together with today's free building map (atom/sources/building_map.py). No graphics card.

The map knows where a building stands but not since when, Sentinel-2 knows when something changed but only sees 10 m. For every pixel this model sees
everything the combined model sees (atom/combined.py) with the verdict of its trees, the mean of all clear images of half a year before and after,
which shows small things better than one image, and what the map says about the pixel and its surroundings.
The map is out of date in many places. In training a third of the new buildings was therefore taken out of it, so a building that is missing there
can still be found.
The result is a layer of its own and changes no other number.

Trained by training/single_buildings_training.py, how good it is: models/single_buildings.json. The trees are in the .npz next to it.
"""
from __future__ import annotations

import json
import time
from datetime import date
from functools import lru_cache

import numpy as np
from scipy import ndimage

from atom import cache, combined, model, progress
from atom.sources import building_map, satellite

NAME = "single_buildings"
HALF_YEAR = 6       # images that are averaged at most, before and after. Trained with twelve, which finds about as much but has to load four times as many
LARGEST_KM = 3      # half the width of the area, more would take too long to load
SMALLEST = 2        # pixels of 10 m, smaller areas are left out
GROUPS = {"combined": 66, "half-year": 47, "map": 7}  # columns of each group, in this order


# What the model sees

def verdicts(p: np.ndarray, without_change: np.ndarray) -> np.ndarray:
    q = np.clip(np.nan_to_num(np.stack([p, without_change]), nan=0.02), 1e-3, 0.999)
    return np.log(q / (1 - q))


def _shifted(v: np.ndarray, rows: int, columns: int) -> np.ndarray:
    """The neighbour in one direction, at the edge the pixel itself."""
    v = np.pad(v, 1, mode="edge")
    return v[1 + rows:v.shape[0] - 1 + rows, 1 + columns:v.shape[1] - 1 + columns]


def half_year(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """Two averaged images (6, height, width) as reflectance -> 47 layers: both, the change, and how brightness and vegetation differ from the surroundings."""
    def filled(x):
        return np.where(np.isnan(x), np.nan_to_num(np.nanmedian(x, (1, 2), keepdims=True)), x).astype(np.float32)

    def bright(x):
        return x[1:3].mean(0)

    def green(x):
        return (x[3] - x[2]) / (x[3] + x[2] + 0.05)
    a, b = filled(before), filled(after)
    d = b - a
    out = [*a, *b, *d]
    for v, near in ((bright(b), True), (bright(a), False), (bright(d), True), (green(b), False), (green(a), False), (green(b) - green(a), True), (d[3], False)):
        if near:
            out += [_shifted(v, *at) for at in ((-1, 0), (1, 0), (0, -1), (0, 1))]
        out += [v - ndimage.gaussian_filter(v, 1), v - ndimage.gaussian_filter(v, 3)]
    out += [green(b), green(b) - green(a), ndimage.gaussian_filter(np.abs(d).sum(0), 4)]
    return np.stack(out)


def on_the_map(drawn: np.ndarray) -> np.ndarray:
    """The two layers of building_map.draw() -> 7: covered share here and around, and the size of the building here and next to it."""
    share, size = drawn
    return np.stack([share, *(ndimage.gaussian_filter(share, s) for s in (0.7, 1.5, 5)), ndimage.maximum_filter(share, 3), size, ndimage.maximum_filter(size, 3)])


def features(layers: np.ndarray, p: np.ndarray, without_change: np.ndarray, before: np.ndarray, after: np.ndarray, drawn: np.ndarray) -> np.ndarray:
    """All that the model sees: one layer for each column of GROUPS. layers: mean of combined.layers() over the image pairs."""
    return np.concatenate([layers, verdicts(p, without_change), half_year(before, after), on_the_map(drawn)], dtype=np.float32)


# At a place

def available() -> bool:
    return (model.FOLDER / f"{NAME}.npz").exists() and (model.FOLDER / f"{NAME}.json").exists()


def possible(place: dict) -> bool:
    return available() and place["radius_km"] <= LARGEST_KM


@lru_cache
def _trees() -> list[dict]:
    with np.load(model.FOLDER / f"{NAME}.npz", allow_pickle=False) as d:
        return [{k: d[f"{k}_{i}"] for k in ("feature", "border", "leaf", "bias")} for i in range(int(d["models"]))]


def probability(x: np.ndarray, trees: list[dict] | None = None) -> np.ndarray:
    trees, flat = trees or _trees(), x.reshape(len(x), -1)
    p = sum(combined.judge(flat, t) for t in trees) / len(trees)
    return ndimage.gaussian_filter(p.reshape(x.shape[1:]), 0.5)


def middle(days: list[str]) -> date:
    return date.fromordinal(int(np.median([date.fromisoformat(d).toordinal() for d in days])))


def average(place: dict, days: list[str]) -> tuple[np.ndarray, int]:
    """Mean of clear images of the half-year around some days, (6, height, width), and how many there were. The images of these days are stored already,
    so they come first. Kept once the half-year is over."""
    lat, lon, radius, day = place["lat"], place["lon"], place["radius_km"], middle(days)
    key = cache.slug("half-year", round(lat, 4), round(lon, 4), radius, *days, HALF_YEAR)
    stored = cache.load_image(key)
    if stored and not stored.get("empty"):
        return model.stacked(stored), stored["meta"]["images"]
    images = satellite.season_images(lat, lon, day, radius, HALF_YEAR, tuple(days))
    if not images:
        raise ValueError(f"no clear image around {day}")
    total = sum(np.nan_to_num(model.stacked(i)) for i in images)
    seen = sum(np.isfinite(model.stacked(i)) for i in images)
    mean = np.where(seen > 0, total / np.maximum(seen, 1), np.nan).astype(np.float32)
    if (date.today() - day).days > satellite.HALF_YEAR_DAYS + 14:  # the last images arrive a few days late
        cache.save_image(key, {"bands": dict(zip(model.BANDS, mean)), "meta": {"images": len(images)}})
    return mean, len(images)


def new_buildings(place: dict, found: dict) -> dict | None:
    """Where single new buildings stand, on the grid of the place. found: the answer of combined.new_construction with its layers.
    images: how many were averaged before and after. map: the release of the building map. None if the place is too large or the model is missing."""
    if not possible(place) or "layers" not in found:
        return None
    shape = found["trees"].shape
    start = time.monotonic()
    (before, n0), (after, n1) = (average(place, found[k]) for k in ("before", "after"))
    images = time.monotonic()
    progress.say("Loading the building map")
    drawn, release = building_map.layers(place["lat"], place["lon"], place["radius_km"], shape)
    print(f"[single buildings] {place['lat']}, {place['lon']}: images {images - start:.0f} s, building map {time.monotonic() - images:.0f} s", flush=True)
    progress.say("Looking for single new buildings")
    p = probability(features(found["layers"], found["trees"], found["without_change"], before, after, drawn))
    info = json.loads((model.FOLDER / f"{NAME}.json").read_text())
    return {"new": np.isfinite(found["trees"]) & (p > info["threshold"]), "images": [n0, n1], "map": release[:10]}
