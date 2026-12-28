"""A second source checks what the images show: did this place really change, or does it only look different?

The models compare a few single images. Light, season, haze and wet ground can make a place look new although nothing happened.
AlphaEarth Foundations satellite embeddings (Google and Google DeepMind, CC BY 4.0) describe every place in every year with 64 numbers,
made from all Sentinel-2, Landsat (with thermal infrared) and Sentinel-1 radar images of the year. The further the descriptions of two years
lie apart, the more the place has changed, whatever kind of change it is. No training and no graphics card are needed.

An area that a model marks is confirmed if the embeddings changed there by more than LIMIT. Nothing is deleted: what is not confirmed stays
visible, but is counted separately. How the limit was chosen and what it is worth: training/second_opinion_test.py, models/second_opinion.json.

The embeddings are read at 40 m, which works as well as 10 m. One place costs about 50 MB per year once, the result is kept in the cache.
"""
from __future__ import annotations

import io
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
import requests
from rasterio.transform import from_bounds
from rasterio.warp import transform, transform_bounds

from atom import cache
from atom.sources import satellite

SOURCE = "https://s3.us-west-2.amazonaws.com/us-west-2.opendata.source.coop/"
INDEX = SOURCE + "tge-labs/aef/v1/annual/aef_index.parquet"
CREDIT = "The AlphaEarth Foundations Satellite Embedding dataset is produced by Google and Google DeepMind."
METRES = 40  # size of a pixel that is compared
OVERVIEW = 1  # the reduced copy with that pixel size inside the files
NONE = -128
LIMIT = 0.10  # change between two years (0 = none) above which an area counts as confirmed, see models/second_opinion.json
SHARE = 0.6  # this quantile of the changes inside an area is compared with the limit
FIRST_YEAR = 2017
CONNECTIONS = 32  # for each year. The archive is in the west of the USA, from Europe a single connection can be as slow as 30 kB per second
COLUMNS = ["path", "year", "utm_zone", "wgs84_west", "wgs84_south", "wgs84_east", "wgs84_north"]
ENV = {**satellite.GDAL_ENV, "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.tiff"}

_index = None


def index(refresh_after_days: float = 60):
    """Which file covers which place in which year. Downloaded once (78 MB), kept in a small form and renewed now and then for new years."""
    global _index
    import pandas as pd
    if _index is None:
        path = Path(cache.CACHE_FOLDER) / "embeddings" / "index.parquet"
        fresh = path.exists() and time.time() - path.stat().st_mtime < refresh_after_days * 86400
        if not fresh:
            try:
                r = requests.get(INDEX, timeout=(10, 300))
                r.raise_for_status()
                table = pd.read_parquet(io.BytesIO(r.content), columns=COLUMNS)
                table["path"] = table["path"].str.replace("s3://us-west-2.opendata.source.coop/", "", regex=False)
                path.parent.mkdir(parents=True, exist_ok=True)
                part = path.with_suffix(".part")
                table.to_parquet(part)
                part.replace(path)
            except Exception:
                if not path.exists():
                    raise
        _index = pd.read_parquet(path)
    return _index


def years() -> tuple[int, int]:
    """First and last year with embeddings."""
    y = index().year
    return int(y.min()), int(y.max())


def files(lat: float, lon: float, radius_km: float, year: int) -> list[str]:
    """Files that touch the area, those in the map zone of the place first."""
    w, s, e, n = satellite.bbox_around_point(lat, lon, radius_km)
    i = index()
    i = i[(i.year == year) & (i.wgs84_west < e) & (i.wgs84_east > w) & (i.wgs84_south < n) & (i.wgs84_north > s)]
    i = i[i.wgs84_east - i.wgs84_west < 20]  # files across the date line are listed with the width of the whole Earth
    zone = f"{satellite.utm_zone(lon):02d}{'N' if lat >= 0 else 'S'}"
    return i.assign(other=i.utm_zone != zone).sort_values("other", kind="stable").path.tolist()


def unit_vectors(raw: np.ndarray) -> np.ndarray:
    """Stored whole numbers -> directions of length 1, as the publisher describes it. NaN where there is nothing."""
    v = (raw.astype(np.float32) / 127.5) ** 2 * np.sign(raw)
    v /= np.maximum(np.sqrt((v ** 2).sum(0, keepdims=True)), 1e-6)
    v[:, (raw == NONE).any(0)] = np.nan
    return v


def _layer(path: str, number: int, x: np.ndarray, y: np.ndarray, grid) -> np.ndarray:
    """One of the 64 layers of a file at points of the map grid, NONE outside the file. Not through a WarpedVRT, which always loads all 64."""
    with rasterio.Env(**ENV), rasterio.open(f"/vsicurl/{SOURCE}{path}", overview_level=OVERVIEW) as src:
        if src.crs != grid:  # the file of a neighbouring map zone
            x, y = (np.reshape(v, x.shape) for v in transform(grid, src.crs, x.ravel(), y.ravel()))
        column, row = (np.floor(v).astype(int) for v in ~src.transform * (x, y))
        inside = (column >= 0) & (column < src.width) & (row >= 0) & (row < src.height)
        out = np.full(x.shape, NONE, np.int8)
        if inside.any():
            r, c = row[inside], column[inside]
            out[inside] = src.read(number, window=((r.min(), r.max() + 1), (c.min(), c.max() + 1)))[r - r.min(), c - c.min()]
        return out


def _load(lat: float, lon: float, radius_km: float, year: int) -> np.ndarray | None:
    """The embeddings of a year as they are stored: (64, n, n) whole numbers on the map grid of the place, pixels of about METRES, NONE where there is
    nothing. None if the year is not covered."""
    grid = satellite._grid(lat, lon)
    box = transform_bounds("EPSG:4326", grid, *satellite.bbox_around_point(lat, lon, radius_km), densify_pts=21)
    n = max(round(2000 * radius_km / METRES), 1)
    x, y = from_bounds(*box, n, n) * np.meshgrid(np.arange(n) + 0.5, np.arange(n) + 0.5)
    out = np.full((64, n, n), NONE, np.int8)
    for path in files(lat, lon, radius_km, year):
        gaps = (out == NONE).any(0)
        if not gaps.any():
            break
        with ThreadPoolExecutor(CONNECTIONS) as pool:  # layer by layer, so that only one has to be loaded again if a transfer breaks off
            a = np.stack(list(pool.map(lambda number: satellite.retry_read(_layer, path, number, x, y, grid), range(1, 65))))
        fill = gaps & (a != NONE).all(0)
        out[:, fill] = a[:, fill]
    return out if (out != NONE).all(0).any() else None


def embeddings(lat: float, lon: float, radius_km: float, year: int) -> np.ndarray | None:
    """The same as unit vectors, NaN where there is nothing."""
    raw = _load(lat, lon, radius_km, year)
    return None if raw is None else unit_vectors(raw)


def described(lat: float, lon: float, radius_km: float, year: int) -> np.ndarray | None:
    """What _load() returns, kept in the cache: atom/kinds.py needs the description itself, not only how far it moved."""
    path = cache._path("embeddings", cache.slug("described", round(lat, 4), round(lon, 4), radius_km, year, METRES), "npz")
    if path.exists():
        with np.load(path, allow_pickle=False) as d:
            return d["raw"]
    raw = _load(lat, lon, radius_km, year)
    if raw is not None:
        np.savez(path, raw=raw)
    return raw


def change(lat: float, lon: float, radius_km: float, since: int, until: int) -> np.ndarray | None:
    """How much every pixel of about 40 m changed between two years: 0 = not at all. NaN where there is no data, None if a year is missing."""
    key = cache.slug("change", round(lat, 4), round(lon, 4), radius_km, since, until, METRES)
    path = cache._path("embeddings", key, "npz")
    if path.exists():
        with np.load(path, allow_pickle=False) as d:
            return d["change"].astype(np.float32)
    with ThreadPoolExecutor(2) as pool:
        a, b = pool.map(lambda y: described(lat, lon, radius_km, y), (since, until))
    if a is None or b is None:
        return None
    c = 1 - (unit_vectors(a) * unit_vectors(b)).sum(0)
    np.savez_compressed(path, change=c.astype(np.float16))
    return c


def to_grid(c: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Repeat the coarse pixels until they fit the image."""
    rows, columns = (np.minimum((np.arange(n) + 0.5) * m / n, m - 1).astype(int) for n, m in zip(shape, c.shape))
    return c[rows[:, None], columns[None]]


def split(mask: np.ndarray, c: np.ndarray, limit: float = LIMIT) -> tuple[np.ndarray, np.ndarray]:
    """Marked areas -> confirmed, not confirmed. Each connected area is judged as a whole. Without data an area counts as not confirmed."""
    import cv2
    c = to_grid(c, mask.shape)
    n, number, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    yes = np.zeros(n, bool)
    for k in range(1, n):
        x, y, w, h = stats[k, :4]
        v = c[y:y + h, x:x + w][number[y:y + h, x:x + w] == k]
        v = v[np.isfinite(v)]
        yes[k] = len(v) > 0 and np.quantile(v, SHARE) > limit
    confirmed = yes[number]
    return confirmed, mask & ~confirmed


def covered_years(since: int, until: int) -> tuple[int, int, bool] | None:
    """Years to compare for images of `since` and `until`, and whether they reach to the last image.
    The embeddings of a year come out after it has ended. Then the last finished year is used, and what is newer cannot be confirmed yet."""
    first, last = years()
    a, b = max(since, first), min(until, last)
    return (a, b, b == until) if since >= first and b > a else None
