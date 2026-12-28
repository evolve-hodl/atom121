"""Today's free map of all buildings: Overture Maps, made from OpenStreetMap, Google Open Buildings, Microsoft and others (ODbL, no account needed).

It knows where a building stands to about a metre, but not since when, and the newest ones are often missing.
A new release comes out every month and only the last two stay in the bucket. To find a place in it, the app first reads what each part of the
files covers (about 400 MB, once). It then keeps to that release for as long as it exists. Afterwards a place takes a few seconds.
"""
from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from rasterio.warp import transform, transform_bounds

from atom import cache, progress
from atom.sources import satellite

RELEASES = "overturemaps-us-west-2/release"
PART = "theme=buildings/type=building"
FINE = 4            # the outlines are drawn on pixels of 2.5 m
_lock = threading.Lock()


@lru_cache
def _bucket():
    from pyarrow import fs
    return fs.S3FileSystem(anonymous=True, region="us-west-2", connect_timeout=20, request_timeout=60, proxy_options=os.environ.get("HTTPS_PROXY") or None)


def _extents(path: str) -> np.ndarray:
    """One row per part of a file: its number, west, east, south, north."""
    import pyarrow.parquet as pq
    about = pq.read_metadata(path, filesystem=_bucket())
    column = {about.schema.column(i).path: i for i in range(about.num_columns)}
    rows = []
    for k in range(about.num_row_groups):
        part = about.row_group(k)
        west, east, south, north = (part.column(column[f"bbox.{c}"]).statistics for c in ("xmin", "xmax", "ymin", "ymax"))
        rows.append((k, west.min, east.max, south.min, north.max))
    return np.array(rows, np.float64)


def index() -> dict:
    """{"release", "files", "parts": one row per part: file, number, west, east, south, north}"""
    from pyarrow import fs
    folder = cache.CACHE_FOLDER / "building_map"
    with _lock:
        there = sorted(f.base_name for f in _bucket().get_file_info(fs.FileSelector(RELEASES)))
        for release in reversed(there):
            if (folder / f"{release}.npz").exists():
                return _index_file(folder / f"{release}.npz")
        progress.say("Reading the table of contents of the building map, only needed about every two months")
        files = [f.path for f in _bucket().get_file_info(fs.FileSelector(f"{RELEASES}/{there[-1]}/{PART}")) if f.size]
        with ThreadPoolExecutor(32) as pool:
            parts = list(pool.map(lambda f: cache.with_retries(_extents, f), files))
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("*.npz"):  # of releases that no longer exist
            old.unlink()
        draft = folder / "draft.part"
        with draft.open("wb") as f:
            np.savez_compressed(f, release=there[-1], files=files, parts=np.concatenate([np.insert(p, 0, i, axis=1) for i, p in enumerate(parts)]))
        return _index_file(draft.rename(folder / f"{there[-1]}.npz"))


@lru_cache(2)
def _index_file(path) -> dict:
    with np.load(path, allow_pickle=False) as d:
        return {"release": str(d["release"]), "files": d["files"].tolist(), "parts": d["parts"]}


def outlines(lat: float, lon: float, radius_km: float) -> tuple[list[bytes], str]:
    """All buildings that touch the square around the place, as WKB in degrees, and the release they are from."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    west, south, east, north = satellite.bbox_around_point(lat, lon, radius_km * 1.05)  # the square of the images is turned a little against the degrees
    found = index()
    p = found["parts"]
    here = p[(p[:, 2] < east) & (p[:, 3] > west) & (p[:, 4] < north) & (p[:, 5] > south)]

    def read(part):
        table = pq.ParquetFile(found["files"][int(part[0])], filesystem=_bucket()).read_row_group(int(part[1]), columns=["bbox", "geometry"])
        x0, x1, y0, y1 = (np.asarray(table["bbox"].combine_chunks().field(c)) for c in ("xmin", "xmax", "ymin", "ymax"))
        return table["geometry"].filter(pa.array((x0 < east) & (x1 > west) & (y0 < north) & (y1 > south))).to_pylist()
    with ThreadPoolExecutor(6) as pool:
        return sum(pool.map(lambda q: cache.with_retries(read, q), here), []), found["release"]


def numbered(shapes: list[bytes], lat: float, lon: float, radius_km: float, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The outlines on pixels of a quarter of the size: 0 or the number of the building, from 1. Then for every number the area in m² and the place in shapes."""
    import shapely
    height, width = shape
    grid = satellite._grid(lat, lon)
    buildings = shapely.from_wkb(shapes)
    degrees = shapely.get_coordinates(buildings)
    buildings = shapely.set_coordinates(buildings, np.stack(transform("EPSG:4326", grid, *degrees.T), 1))
    area = shapely.area(buildings)
    order = np.argsort(area)[::-1]  # a small building inside the outline of a large one comes last and stays visible
    buildings, area = buildings[order], area[order]
    bounds = transform_bounds("EPSG:4326", grid, *satellite.bbox_around_point(lat, lon, radius_km), densify_pts=21)
    fine = {"out_shape": (height * FINE, width * FINE), "transform": from_bounds(*bounds, width * FINE, height * FINE)}
    return rasterize(((g, i) for i, g in enumerate(buildings, 1)), dtype=np.int32, **fine), area, order


def draw(shapes: list[bytes], lat: float, lon: float, radius_km: float, shape: tuple[int, int]) -> np.ndarray:
    """Outlines -> two layers on the pixels of the place: share of the pixel that is covered, and the size of the largest building in it (log of m²)."""
    height, width = shape
    out = np.zeros((2, height, width), np.float32)
    if not shapes:
        return out
    number, area, _ = numbered(shapes, lat, lon, radius_km, shape)
    number = number.reshape(height, FINE, width, FINE)
    out[0] = (number > 0).mean((1, 3))
    out[1] = np.append(0, np.log(np.maximum(area, 5)))[number].max((1, 3))
    return out


def layers(lat: float, lon: float, radius_km: float, shape: tuple[int, int]) -> tuple[np.ndarray, str]:
    """draw() for a place, kept for the next time, and the release of the map. Without any building near it, everything is 0."""
    folder = cache.CACHE_FOLDER / "building_map" / "places"
    release = index()["release"]
    path = folder / f"{cache.slug(release, round(lat, 5), round(lon, 5), radius_km, *shape)}.npz"
    if not path.exists():
        shapes, release = outlines(lat, lon, radius_km)
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, map=draw(shapes, lat, lon, radius_km, shape))
    with np.load(path, allow_pickle=False) as d:
        return d["map"], release
