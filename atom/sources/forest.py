"""Forest loss at any place: where trees disappeared, in which year and why. Finished maps, no model of our own and no account.

  loss, year  Global Forest Change v1.13 (Hansen et al., University of Maryland, CC BY 4.0), Landsat, 30 m, every year since 2001. Loss means that trees
              taller than 5 m were gone in that year, whatever happened afterwards: a felled plantation that grows again counts as well.
  cause       Global drivers of forest loss v1.3 (World Resources Institute and Google DeepMind, CC BY 4.0). One cause for every square of 1 km and for the
              whole time since 2001, so it can be wrong for a single patch.

How often both are right: models/known_maps.json. Only the few blocks around the place are read, and kept in the cache.
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rasterio
from rasterio.warp import transform, transform_bounds

from atom import cache
from atom.sources import satellite

FIRST, LAST = 2001, 2025  # years of the map
COVER = 30  # percent of a pixel that trees had to cover in 2000, the same as in the world view
MAP = "https://storage.googleapis.com/earthenginepartners-hansen/GFC-2025-v1.13/Hansen_GFC-2025-v1.13_{layer}_{tile}.tif"
CAUSE_MAP = "https://zenodo.org/api/records/19485190/files/drivers_forest_loss_1km_2001_2025_v1_3.tif/content"
CAUSES = {1: "permanent farming", 2: "mining or energy", 3: "shifting cultivation", 4: "logging", 5: "wildfire", 6: "settlements and roads", 7: "natural causes such as storms or pests"}
VERSION = "v1.13"


def tiles(bbox: tuple[float, float, float, float]) -> list[str]:
    """The files of 10 by 10 degrees that a box touches (west, south, east, north), named after their upper left corner, for example 50N_010E."""
    w, s, e, n = bbox
    tops = range(math.floor(s / 10) * 10 + 10, math.ceil(n / 10) * 10 + 1, 10)
    lefts = range(math.floor(w / 10) * 10, math.ceil(e / 10) * 10, 10)
    return [f"{abs(t):02d}{'N' if t >= 0 else 'S'}_{abs(x):03d}{'E' if x >= 0 else 'W'}" for t in tops for x in lefts if -50 <= t <= 80 and -180 <= x < 180]


def _points(lat: float, lon: float, radius_km: float, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Longitude and latitude of the centre of every pixel of the images of a place."""
    grid = satellite._grid(lat, lon)
    x0, y0, x1, y1 = transform_bounds("EPSG:4326", grid, *satellite.bbox_around_point(lat, lon, radius_km), densify_pts=21)
    x, y = np.meshgrid(x0 + (np.arange(shape[1]) + 0.5) / shape[1] * (x1 - x0), y1 - (np.arange(shape[0]) + 0.5) / shape[0] * (y1 - y0))
    return tuple(np.reshape(v, shape) for v in transform(grid, "EPSG:4326", x.ravel(), y.ravel()))


def _read(url: str, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Values of a map in degrees at these points, 0 outside. Not through a WarpedVRT: where a map says 0, that would make it a 1, and 1 is the year 2001."""
    with rasterio.Env(**satellite.GDAL_ENV), rasterio.open(url) as src:
        t = src.transform  # north is up in both maps
        column, row = np.floor((lon - t.c) / t.a).astype(int), np.floor((lat - t.f) / t.e).astype(int)
        inside = (column >= 0) & (column < src.width) & (row >= 0) & (row < src.height)
        out = np.zeros(lon.shape, np.uint8)
        if inside.any():
            r, c = row[inside], column[inside]
            out[inside] = src.read(1, window=((r.min(), r.max() + 1), (c.min(), c.max() + 1)))[r - r.min(), c - c.min()]
        return out


def _layer(layer: str, bbox, points) -> np.ndarray:
    """One layer of the forest map. At the edge of two files both are laid over each other."""
    parts = [satellite.retry_read(_read, MAP.format(layer=layer, tile=t), *points) for t in tiles(bbox)]
    return np.max(parts, 0) if parts else np.zeros(points[0].shape, np.uint8)


def _kept(key: str, make) -> np.ndarray:
    path = cache._path("forest", key, "npz")
    if path.exists():
        with np.load(path, allow_pickle=False) as d:
            return d["a"]
    a = make().astype(np.uint8)
    np.savez_compressed(path, a=a)
    return a


def loss(lat: float, lon: float, radius_km: float, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """On the pixels of the images of a place: the year of the loss (0 = none), only where forest stood in 2000, and whether forest stood there."""
    bbox, key = satellite.bbox_around_point(lat, lon, radius_km), cache.slug(round(lat, 4), round(lon, 4), radius_km, *shape, VERSION)
    with ThreadPoolExecutor(2) as pool:
        year, cover = pool.map(lambda layer: _kept(f"{key}_{layer}", lambda: _layer(layer, bbox, _points(lat, lon, radius_km, shape))), ("lossyear", "treecover2000"))
    forest = cover >= COVER
    return np.where(forest & (year > 0), year.astype(np.int16) + 2000, 0), forest


def cause(lat: float, lon: float, radius_km: float, shape: tuple[int, int]) -> np.ndarray:
    """Number of the cause (CAUSES) for every pixel, 0 where the map has none."""
    key = cache.slug(round(lat, 4), round(lon, 4), radius_km, *shape, "cause", "v1_3")
    a = _kept(key, lambda: satellite.retry_read(_read, CAUSE_MAP, *_points(lat, lon, radius_km, shape)))
    return np.where(a <= max(CAUSES), a, 0)
