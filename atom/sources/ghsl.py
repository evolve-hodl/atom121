"""Building area (residential and non-residential) and population from the EU's Global Human Settlement Layer.

100 m resolution, every 5 years from 1975, worldwide, no account. Licence CC BY 4.0 (European Union, GHSL R2023A).
Only the area around the location is read, directly from the tile archives.

Building area here means the footprint of roofs, without roads and parking lots. "Non-residential" covers industry, retail,
warehouses, offices and the like. The EU derives everything from Landsat and Sentinel-2 images, so it is an estimate itself.
SIMPLIFICATION: the EU extrapolates the years between image dates. 2020 is therefore only a trend value,
2025 and 2030 are pure forecasts and are not used.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform, transform_bounds
from rasterio.windows import from_bounds

from atom import cache
from atom.sources.satellite import GDAL_ENV, bbox_around_point

BASE = "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/"
YEARS = [2000, 2010, 2020]  # the EU server is slow, every additional year costs about a minute per location
PRODUCTS = {"buildings": ("GHS_BUILT_S_GLOBE_R2023A", "GHS_BUILT_S_E{year}_GLOBE_R2023A_54009_100"),
            "non_residential": ("GHS_BUILT_S_GLOBE_R2023A", "GHS_BUILT_S_NRES_E{year}_GLOBE_R2023A_54009_100"),
            "population": ("GHS_POP_GLOBE_R2023A", "GHS_POP_E{year}_GLOBE_R2023A_54009_100")}


def tile(lat: float, lon: float) -> str:
    (x,), (y,) = transform("EPSG:4326", "ESRI:54009", [lon], [lat])
    return f"R{int((9_000_000 - y) // 1_000_000) + 1}_C{int((x + 18_041_000) // 1_000_000) + 1}"


def _inside(crs, grid: rasterio.Affine, shape: tuple[int, int], bbox) -> np.ndarray:
    """Which pixel centres lie in the box given in degrees?"""
    row, col = np.mgrid[0:shape[0], 0:shape[1]] + 0.5
    x, y = grid * (col.ravel(), row.ravel())
    lon, lat = (np.array(v).reshape(shape) for v in transform(crs, "EPSG:4326", x, y))
    return (lon >= bbox[0]) & (lon <= bbox[2]) & (lat >= bbox[1]) & (lat <= bbox[3])


def window_area(folder: str, name: str, bbox) -> np.ndarray:
    """Pixels of a GHSL product whose centre lies in the box (degrees). If the box crosses a tile border, the parts are added up.

    The Mollweide grid is sheared away from its central meridian. The upright window around the box is therefore up to 1.8 times
    as large as the box itself, so pixels outside the box must be left out.
    """
    lon0, lat0, lon1, lat1 = bbox
    tiles = {tile(a, b) for a in (lat0, lat1) for b in (lon0, lon1)}
    parts = []
    with rasterio.Env(**GDAL_ENV):
        for k in sorted(tiles):
            file = f"{name}_V1_0_{k}"
            with rasterio.open(f"/vsizip//vsicurl/{BASE}{folder}/{name}/V1-0/tiles/{file}.zip/{file}.tif") as src:
                f = from_bounds(*transform_bounds("EPSG:4326", src.crs, *bbox, densify_pts=21), transform=src.transform)
                f = f.intersection(rasterio.windows.Window(0, 0, src.width, src.height)).round_offsets().round_lengths()
                a = src.read(1, window=f).astype(np.float64)
                a[(a == src.nodata) | (a < 0)] = 0
                parts.append(a[_inside(src.crs, src.window_transform(f), a.shape, bbox)])
    return np.concatenate(parts)


def _total(product: str, year: int, bbox) -> float:
    folder, name = PRODUCTS[product]
    return float(window_area(folder, name.format(year=year), bbox).sum())


def series(place: dict) -> pd.DataFrame:
    """Per year: residential and non-residential building area (km²) and population in the area."""
    key = cache.slug(round(place["lat"], 4), round(place["lon"], 4), place["half_width_km"], "box")  # entries without "box" cover too large an area
    bbox = bbox_around_point(place["lat"], place["lon"], place["half_width_km"])
    d = cache.collect("ghsl", key, {f"{p}_{j}": (lambda p=p, j=j: _total(p, j, bbox)) for p in PRODUCTS for j in YEARS})
    df = pd.DataFrame({p: {j: d[f"{p}_{j}"] for j in YEARS} for p in PRODUCTS})
    return pd.DataFrame({"residential_km2": (df["buildings"] - df["non_residential"]).clip(lower=0) / 1e6, "commercial_km2": df["non_residential"] / 1e6, "population": df["population"]}).sort_index()
