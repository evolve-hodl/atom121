"""New buildings in South America, from Sentinel-2 together with one CBERS-4A image of 2 m (atom/sources/cbers.py). No graphics card needed.

The combined model (atom/combined.py) looks for newly developed land and mostly misses single buildings. This one looks for the buildings themselves.
For every pixel of 10 m it sees everything the combined model sees, the verdict of its trees (without the worldwide network, which it was not trained with), and what the sharp image of the last year shows there:
brightness, how uneven it is, edges and colours. One sharp image is enough, because the change shows in Sentinel-2. Most places have none from earlier years.
The result is a layer of its own and changes no other number.

Trained by training/sharp_training.py, how good it is: models/new_buildings_sharp.json. The trees are in the .npz next to it.
"""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
from scipy import ndimage

from atom import combined, model
from atom.sources import cbers

NAME = "new_buildings_sharp"
FINE = 5                      # pixels of 2 m along one pixel of 10 m
FEATURES = 64 + 2 + 8 + 5     # combined.GROUPS, the verdict of the combined model with and without the yearly embeddings, sharp image, its colours
SMALLEST = 3                  # pixels of 10 m, smaller areas are left out


def _blocks(v: np.ndarray, how) -> np.ndarray:
    h, w = (n // FINE for n in v.shape)
    return how(v.reshape(h, FINE, w, FINE), (1, 3))


def look(pan: np.ndarray, colours: np.ndarray) -> np.ndarray:
    """Black and white image at 2 m and red, green, blue at 10 m -> 13 layers at 10 m. Brightness is taken relative to the whole image."""
    low, high = np.percentile(pan[pan > 0], (5, 90))
    v = np.clip((pan.astype(np.float32) - low) / max(high - low, 1), -0.5, 4)
    mean, edges = _blocks(v, np.mean), _blocks(np.hypot(ndimage.sobel(v, 0), ndimage.sobel(v, 1)), np.mean)
    red, green, blue = c = colours.astype(np.float32) / np.maximum(np.percentile(colours, 60, (1, 2), keepdims=True), 1)
    return np.stack([mean, _blocks(v, np.std), _blocks(v, np.max), _blocks(v, np.min), edges, ndimage.uniform_filter(edges, 3), ndimage.uniform_filter(edges, 7),
                     ndimage.uniform_filter(mean, 5), *c, red / np.maximum(blue, 0.05), red / np.maximum(green, 0.05)]).astype(np.float32)


def features(layers: np.ndarray, p: np.ndarray, without_change: np.ndarray, pan: np.ndarray, colours: np.ndarray) -> np.ndarray:
    """All that the model sees: (FEATURES, height, width). layers: mean of combined.layers() over the image pairs."""
    def odds(q):
        q = np.clip(np.nan_to_num(q, nan=0.02), 1e-3, 0.999)
        return np.log(q / (1 - q))[None]
    return np.concatenate([layers, odds(p), odds(without_change), look(pan, colours)], dtype=np.float32)


def available() -> bool:
    return (model.FOLDER / f"{NAME}.npz").exists() and (model.FOLDER / f"{NAME}.json").exists()


def possible(place: dict) -> bool:
    """There is a model, and the satellite covers the place. Clouds are only checked within cbers.RADIUS_KM, so larger areas are left out."""
    return available() and place["radius_km"] <= cbers.RADIUS_KM and bool(cbers.covers(place["lat"], place["lon"]))


@lru_cache
def _trees() -> list[dict]:
    with np.load(model.FOLDER / f"{NAME}.npz", allow_pickle=False) as d:
        return [{k: d[f"{k}_{i}"] for k in ("feature", "border", "leaf", "bias")} for i in range(int(d["models"]))]


def probability(x: np.ndarray, trees: list[dict] | None = None) -> np.ndarray:
    trees, flat = trees or _trees(), x.reshape(len(x), -1)
    p = sum(combined.judge(flat, t) for t in trees) / len(trees)
    return ndimage.gaussian_filter(p.reshape(x.shape[1:]), 0.8)


def new_buildings(place: dict, until: int, found: dict) -> dict | None:
    """Where new buildings stand, on the grid of the place, and the day of the sharp image. found: the answer of combined.new_construction with its
    layers. None if it is not possible here or there is no clear sharp image of the last year or the one after."""
    if not possible(place) or "layers" not in found:
        return None
    image = next((i for y in (until, until + 1) for i in cbers.images(place["lat"], place["lon"]) if i["date"][:4] == str(y)), None)
    if image is None:
        return None
    height, width = found["trees"].shape
    pan = cbers.window(image, cbers.PAN, place["lat"], place["lon"], place["radius_km"], (height * FINE, width * FINE))
    colours = np.stack([cbers.window(image, b, place["lat"], place["lon"], place["radius_km"], (height, width)) for b in cbers.COLOURS])
    p = probability(features(found["layers"], found["trees"], found["without_change"], pan, colours))
    seen = np.isfinite(found["trees"]) & (_blocks(pan, np.min) > 0)
    info = json.loads((model.FOLDER / f"{NAME}.json").read_text())
    return {"new": seen & (p > info["threshold"]), "date": image["date"]}
