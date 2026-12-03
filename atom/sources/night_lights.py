"""Night lights per year, 2012 to 2024, about 500 m resolution, worldwide, no account.

Measurement: Suomi NPP satellite (VIIRS), annual means by the Earth Observation Group, Colorado School of Mines (VNL V2).
Provided on Zenodo, record 7750174, licence CC BY 4.0.
The record also contains 2000 to 2011. Those years are extrapolated backwards, not measured, and are not used here.
The values only serve to compare years at one location. Switching to LEDs can lower the light without less activity.
"""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
import pandas as pd
import rasterio
import requests
from rasterio.windows import from_bounds

from atom import cache
from atom.sources.satellite import GDAL_ENV, bbox_around_point

RECORD = "https://zenodo.org/api/records/7750174"
FIRST_YEAR = 2012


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
    with rasterio.Env(**GDAL_ENV, CPL_VSIL_CURL_USE_HEAD="NO"), rasterio.open("/vsicurl/" + url) as src:
        a = src.read(1, window=from_bounds(*bbox, transform=src.transform), boundless=True, fill_value=0).astype(np.float64)
        a[(a == src.nodata) | (a < 0)] = 0
        return float(a.mean()) * src.scales[0]  # files from 2022 onwards use a different scale


def series(place: dict) -> pd.Series:
    """Mean brightness in the area per year (only comparable with each other)."""
    key = cache.slug(round(place["lat"], 4), round(place["lon"], 4), place["half_width_km"])
    bbox = bbox_around_point(place["lat"], place["lon"], place["half_width_km"])
    d = cache.collect("night_lights", key, {str(j): (lambda u=u: _mean(u, bbox)) for j, u in _files().items()}, parallel=2)
    return pd.Series({int(j): w for j, w in d.items()}, name="night_lights").sort_index()
