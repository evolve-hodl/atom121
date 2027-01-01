"""Google's yearly map of buildings, 2016 to 2023: Open Buildings 2.5D Temporal (CC BY 4.0, no account needed). Africa, South and Southeast Asia, Latin America.

Google recognised the buildings in Sentinel-2 images. The files have pixels of 0.5 m, but show about what an image of 4 m would. The value is how sure
Google is that a building stands there. 1,174 lists say which file covers which square. Only those of the zone and year of a place are read, about 10 MB
the first time, and what is needed from them is kept.
"""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT

from atom import cache

BUCKET = "open-buildings-temporal-data"
YEARS = range(2016, 2024)
TILE = 12500        # metres, side of a file
PRESENCE = 3        # band: how sure it is that a building stands there
SETTINGS = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "GDAL_HTTP_TIMEOUT": "60", "GDAL_HTTP_MAX_RETRY": "4", "GDAL_HTTP_RETRY_DELAY": "1"}


def _get(url: str, **params) -> dict:
    r = requests.get(url, params=params, timeout=60)
    r.raise_for_status()
    return r.json()


def _lists() -> list[str]:
    stored = cache.load_json("open_buildings", "lists")
    if stored:
        return stored
    names, page = [], None
    while page != "":
        d = cache.with_retries(lambda: _get(f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o", prefix="v1/manifests/", fields="nextPageToken,items/name", **({"pageToken": page} if page else {})))
        names += [i["name"] for i in d["items"]]
        page = d.get("nextPageToken", "")
    cache.save_json("open_buildings", "lists", names)
    return names


def _squares(name: str) -> list:
    """[file, west, north] of every file in a list."""
    key = cache.slug(name.rsplit("/", 1)[-1].removesuffix(".json"))
    stored = cache.load_json("open_buildings", key)
    if stored is None:
        d = cache.with_retries(lambda: _get(f"https://storage.googleapis.com/{BUCKET}/{name}"))
        stored = [[d.get("uriPrefix", "") + s["uris"][0], s["affineTransform"]["translateX"], s["affineTransform"]["translateY"]] for t in d["tilesets"] for s in t["sources"]]
        cache.save_json("open_buildings", key, stored)
    return stored


@lru_cache(32)
def _zone(epsg: int, year: int) -> tuple:
    with ThreadPoolExecutor(6) as pool:
        return tuple(tuple(s) for part in pool.map(_squares, [n for n in _lists() if re.search(f"EPSG_{epsg}_{year}_", n)]) for s in part)


def presence(epsg: int, west: float, north: float, size: int, year: int, pixel: float = 2.5) -> np.ndarray:
    """How sure Google is that a building stands there, 0 to 1, for a square of size x size pixels. NaN where the map has nothing."""
    total, count = np.zeros((size, size)), np.zeros((size, size))
    side = size * pixel

    def read(file):
        with rasterio.Env(**SETTINGS), rasterio.open(file.replace("gs://", "/vsicurl/https://storage.googleapis.com/")) as src, \
                WarpedVRT(src, crs=src.crs, transform=from_origin(west, north, pixel, pixel), width=size, height=size, resampling=Resampling.average) as vrt:
            return vrt.read(PRESENCE, masked=True)
    files = [f for f, x, y in _zone(epsg, year) if x < west + side and x + TILE > west and y > north - side and y - TILE < north]
    with ThreadPoolExecutor(4) as pool:  # files of two lists can overlap a little
        for part in pool.map(lambda f: cache.with_retries(read, f), files):
            there = ~np.ma.getmaskarray(part)
            total[there] += part.data[there]
            count += there
    return np.where(count > 0, total / np.maximum(count, 1), np.nan).astype(np.float32)
