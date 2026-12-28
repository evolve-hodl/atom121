"""Today's free map of all buildings: Overture Maps, made from OpenStreetMap, Google Open Buildings, Microsoft and others (ODbL, no account needed).

It knows where a building stands to about a metre, but not since when, and the newest ones are often missing.
A new release comes out every month and only the last two stay in the bucket. The app keeps to one for as long as it exists. It is made of about 500
files, each for one part of the world. To find a place in it, the app reads the end of each file once, where it says what it covers (8 MB in all), and then
the table of contents of the one or two files that show the place (about 1 MB each, kept as well).
"""
from __future__ import annotations

import json
import os
import re
import shutil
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
END = 16384         # bytes at the end of a file that are read to see what it covers
FINE = 4            # the outlines are drawn on pixels of 2.5 m
_lock = threading.Lock()


@lru_cache
def _bucket():
    from pyarrow import fs
    return fs.S3FileSystem(anonymous=True, region="us-west-2", connect_timeout=20, request_timeout=60, proxy_options=os.environ.get("HTTPS_PROXY") or None)


def _box(file) -> list[float]:
    """What a file covers: west, south, east, north. That stands in the last kilobytes, so the long table of contents before it is not needed."""
    with _bucket().open_input_file(file.path) as f:
        end = f.read_at(END, max(file.size - END, 0))
    box = re.search(rb'"bbox": ?\[([^\]]+)\]', end)
    if not box:
        raise ValueError(f"{file.path} does not say what it covers")
    return [float(v) for v in box[1].split(b",")]


def index() -> dict:
    """{"release", "files", "boxes": what each file covers: west, south, east, north}"""
    from pyarrow import fs
    folder = cache.CACHE_FOLDER / "building_map"
    with _lock:
        there = sorted(f.base_name for f in _bucket().get_file_info(fs.FileSelector(RELEASES)))
        for release in reversed(there):
            if (folder / release / "index.json").exists():
                return _index_file(folder / release / "index.json")
        progress.say("Looking up what each file of the building map covers, only needed about every two months")
        files = [f for f in _bucket().get_file_info(fs.FileSelector(f"{RELEASES}/{there[-1]}/{PART}")) if f.size]
        with ThreadPoolExecutor(32) as pool:
            boxes = list(pool.map(lambda f: cache.with_retries(_box, f), files))
        for old in folder.glob("20*"):  # of releases that no longer exist, and of earlier versions of the app
            shutil.rmtree(old) if old.is_dir() else old.unlink()
        (folder / there[-1]).mkdir(parents=True)
        draft = folder / there[-1] / "index.part"
        draft.write_text(json.dumps({"release": there[-1], "files": [f.path for f in files], "boxes": boxes}))
        return _index_file(draft.rename(draft.with_suffix(".json")))


@lru_cache(2)
def _index_file(path) -> dict:
    d = json.loads(path.read_text())
    return d | {"boxes": np.array(d["boxes"])}


def _contents(release: str, file: str):
    """The table of contents of a file, kept for the next place in the same part of the world."""
    import pyarrow.parquet as pq
    path = cache.CACHE_FOLDER / "building_map" / release / file.rsplit("/", 1)[-1]
    if not path.exists():
        about = pq.read_metadata(file, filesystem=_bucket())
        draft = path.with_suffix(f".{threading.get_ident()}.part")
        about.write_metadata_file(draft)
        draft.rename(path)
    return pq.read_metadata(path)


def outlines(lat: float, lon: float, radius_km: float) -> tuple[list[bytes], str]:
    """All buildings that touch the square around the place, as WKB in degrees, and the release they are from."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    west, south, east, north = satellite.bbox_around_point(lat, lon, radius_km * 1.05)  # the square of the images is turned a little against the degrees
    found = index()
    x0, y0, x1, y1 = found["boxes"].T
    files = [found["files"][k] for k in np.flatnonzero((x0 < east) & (x1 > west) & (y0 < north) & (y1 > south))]

    def parts(file):
        about = _contents(found["release"], file)
        column = {about.schema.column(i).path: i for i in range(about.num_columns)}
        for k in range(about.num_row_groups):
            w, e, s, n = (about.row_group(k).column(column[f"bbox.{c}"]).statistics for c in ("xmin", "xmax", "ymin", "ymax"))
            if w.min < east and e.max > west and s.min < north and n.max > south:
                yield file, about, k

    def read(part):
        file, about, k = part
        table = pq.ParquetFile(file, filesystem=_bucket(), metadata=about).read_row_group(k, columns=["bbox", "geometry"])
        w, e, s, n = (np.asarray(table["bbox"].combine_chunks().field(c)) for c in ("xmin", "xmax", "ymin", "ymax"))
        return table["geometry"].filter(pa.array((w < east) & (e > west) & (s < north) & (n > south))).to_pylist()
    here = sum(cache.with_retries(lambda: [list(parts(f)) for f in files]), [])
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
