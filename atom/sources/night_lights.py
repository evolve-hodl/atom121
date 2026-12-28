"""Night lights per year, 2012 to 2024, about 500 m resolution, worldwide, no account.

Measurement: Suomi NPP satellite (VIIRS), annual means by the Earth Observation Group, Colorado School of Mines (VNL V2).
Provided on Zenodo, record 7750174, licence CC BY 4.0.
The record also contains 2000 to 2011. Those years are extrapolated backwards, not measured, and are not used here.
The values only serve to compare years at one location. Switching to LEDs can lower the light without less activity.

The second source, monthly means until June 2025 (World Bank, Light Every Night, CC BY 4.0), shows the pixels around a place: two_years().
"""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd
import rasterio
import requests
from rasterio.windows import from_bounds

from atom import cache
from atom.sources.satellite import GDAL_ENV, bbox_around_point, retry_read

RECORD = "https://zenodo.org/api/records/7750174"
FIRST_YEAR = 2012
MONTHLY = "https://globalnightlight.s3.amazonaws.com/"
HALF = 6  # so many pixels of 15 arc seconds (about 460 m) on every side of a place are its surroundings
MIN_MONTHS = 10  # with fewer months the season decides, snow for example doubles the light


@lru_cache
def _files() -> dict[int, str]:
    d = cache.load_json("night_lights", "files")
    if d is None:
        r = requests.get(RECORD, timeout=40)
        r.raise_for_status()
        d = {}
        for f in r.json()["files"]:
            t = re.search(r"average_viirs.*_(\d{4})0101_", f["key"])
            if t and int(t[1]) >= FIRST_YEAR:
                d[t[1]] = f["links"]["self"]
        cache.save_json("night_lights", "files", d)
    return {int(j): u for j, u in sorted(d.items())}


def _mean(url: str, bbox) -> float:
    with rasterio.Env(**GDAL_ENV), rasterio.open("/vsicurl/" + url) as src:  # Zenodo tells the size of a file only when it is asked with HEAD
        a = src.read(1, window=from_bounds(*bbox, transform=src.transform), boundless=True, fill_value=0).astype(np.float64)
        a[(a == src.nodata) | (a < 0)] = 0
        return float(a.mean()) * src.scales[0]  # files from 2022 onwards use a different scale


def series(place: dict) -> pd.Series:
    """Mean brightness in the area per year (only comparable with each other)."""
    key = cache.slug(round(place["lat"], 4), round(place["lon"], 4), place["half_width_km"])
    bbox = bbox_around_point(place["lat"], place["lon"], place["half_width_km"])
    d = cache.collect("night_lights", key, {str(j): (lambda u=u: _mean(u, bbox)) for j, u in _files().items()}, parallel=2)
    return pd.Series({int(j): w for j, w in d.items()}, name="night_lights").sort_index()


@lru_cache
def _monthly_files(year: int) -> tuple[str, ...]:
    """Monthly means corrected for stray light. A few months are missing in the archive, for example August 2021."""
    def one(month):
        r = requests.get(MONTHLY, params={"list-type": 2, "prefix": f"composites/npp_{year}{month:02d}"}, timeout=40)
        r.raise_for_status()
        return next((k for k in re.findall("<Key>([^<]*)", r.text) if "slcorr" in k and k.endswith("avg_rade9.tif")), None)
    with ThreadPoolExecutor(12) as pool:
        return tuple(k for k in pool.map(lambda month: cache.with_retries(one, month), range(1, 13)) if k)


def _around(file: str, lat: float, lon: float, half: int) -> np.ndarray:
    with rasterio.Env(**GDAL_ENV), rasterio.open("/vsicurl/" + MONTHLY + file) as src:
        c, r = (int(v) for v in ~src.transform * (lon, lat))
        return src.read(1, window=((r - half, r + half + 1), (c - half, c + half + 1)), boundless=True, fill_value=np.nan).astype(np.float32)


def two_years(lat: float, lon: float, since: int, until: int, half: int = HALF) -> tuple[np.ndarray, tuple[float, float], tuple[int, int]] | None:
    """Median night light of both years in the pixels around a place: (2, 2 * half + 1, 2 * half + 1), row and column of the place in them, the years.
    If the last year is not complete yet, the last complete one stands in for it. None if there are no two years."""
    while until > since and len(_monthly_files(until)) < MIN_MONTHS:
        until -= 1
    if until <= since or len(_monthly_files(since)) < MIN_MONTHS:
        return None
    centre = tuple(float(v % 1) + half - 0.5 for v in ((75 + 1 / 480 - lat) * 240, (lon + 180 + 1 / 480) * 240))  # the grid of all monthly files
    path = cache._path("night_lights", cache.slug("around", round(lat, 4), round(lon, 4), half, since, until), "npz")
    if path.exists():
        with np.load(path, allow_pickle=False) as d:
            return d["light"], centre, (since, until)
    with ThreadPoolExecutor(12) as pool:
        months = [list(pool.map(lambda f: retry_read(_around, f, lat, lon, half), _monthly_files(y))) for y in (since, until)]
    light = np.stack([np.nanmedian(m, 0) for m in months]).astype(np.float32)
    np.savez_compressed(path, light=light)
    return light, centre, (since, until)
