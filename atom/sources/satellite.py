"""Load satellite images from Landsat (from 1984) and Sentinel-2 (from 2017).

Source: Microsoft Planetary Computer (free, no account needed).
Only a small area around the location is read, not the whole scene.

Result of `load_image_for`: a dict with bands as reflectance (0..1, NaN = invalid)
and metadata (date, satellite, cloud cover).
"""
from __future__ import annotations

import math
from datetime import date

import numpy as np
import planetary_computer
import pystac_client
import rasterio
import rasterio.windows
from rasterio.enums import Resampling
from rasterio.crs import CRS
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform, transform_bounds
from rasterio.windows import from_bounds

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"

# Which file (asset) in the scene corresponds to which band.
SENSORS = {
    "landsat": {
        "name": "Landsat 5/7/8/9 (30 m, from 1984)",
        "collection": "landsat-c2-l2",
        "first_year": 1984,
        "resolution_m": 30,
        "bands": {"blue": "blue", "green": "green", "red": "red", "nir": "nir08", "swir": "swir16", "swir2": "swir22"},
        "mask": "qa_pixel",
    },
    "sentinel2": {
        "name": "Sentinel-2 (10 m, from 2017)",
        "collection": "sentinel-2-l2a",
        "first_year": 2017,
        "resolution_m": 10,
        "bands": {"blue": "B02", "green": "B03", "red": "B04", "nir": "B08", "swir": "B11", "swir2": "B12"},
        "mask": "SCL",
    },
}

# Sentinel-2 images before 2022 were stored with holes where bright roofs had been taken for clouds (see _keep_bright_roofs).
# Their cache entries carry this suffix, so that the old ones are no longer used.
ROOFS_FIXED = "_roofs"


def cache_suffix(sensor: str, year: int) -> str:
    return ROOFS_FIXED if sensor == "sentinel2" and year < 2022 else ""


GDAL_ENV = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "GDAL_HTTP_MULTIPLEX": "YES",
    "GDAL_HTTP_TIMEOUT": "40",
    "GDAL_HTTP_CONNECTTIMEOUT": "10",
    "GDAL_HTTP_MAX_RETRY": "3",
    "GDAL_HTTP_RETRY_DELAY": "1",
    "VSI_CACHE": "TRUE",
}

_catalog = None


def catalog():
    global _catalog
    if _catalog is None:
        _catalog = pystac_client.Client.open(STAC_URL, modifier=planetary_computer.sign_inplace, timeout=40)
    return _catalog


def bbox_around_point(lat: float, lon: float, radius_km: float) -> tuple[float, float, float, float]:
    """Square with side length 2*radius around the point, in degrees (lon_min, lat_min, lon_max, lat_max)."""
    dlat = radius_km / 111.32
    dlon = radius_km / (111.32 * max(math.cos(math.radians(lat)), 0.01))
    return (lon - dlon, lat - dlat, lon + dlon, lat + dlat)


def _time_window(lat: float, year: int) -> str:
    """Prefers summer/dry season, so that years are comparable.

    SIMPLIFICATION: northern hemisphere May to September, southern hemisphere November to March,
    tropics all year. For agriculture and similar uses a different window may be better.
    """
    if lat >= 15:
        return f"{year}-05-01/{year}-09-30"
    if lat <= -15:
        return f"{year - 1}-11-01/{year}-03-31"
    return f"{year}-01-01/{year}-12-31"


def season_over(lat: float, year: int, today: date | None = None) -> bool:
    """True once the season that stands for `year` is complete. Before that a better image can still arrive, so nothing is stored."""
    return (today or date.today()) > date.fromisoformat(_time_window(lat, year).split("/")[1])


def _ranking(item, sensor: str) -> tuple:
    """Sort key: smaller = better."""
    clouds = item.properties.get("eo:cloud_cover", 100)
    penalty = 0
    if sensor == "landsat":
        platform = item.properties.get("platform", "")
        year = item.datetime.year if item.datetime else 0
        # Landsat 7 has had striped gaps since May 2003 (SLC-off). Only use it if there is nothing else.
        if platform == "landsat-7" and year >= 2003:
            penalty = 1
    return (penalty, clouds)


def find_scenes(lat: float, lon: float, year: int | None, sensor: str = "landsat", max_clouds: int = 30,
                 limit: int = 30, period: str | None = None):
    """Finds scenes above the point, best first.

    Either `year` (prefers summer, otherwise the whole year) or a fixed
    period `period` such as "2026-10-01/2026-10-31" (for short-term analyses).
    """
    s = SENSORS[sensor]
    point = {"type": "Point", "coordinates": [lon, lat]}
    if period:
        attempts = ((period, max_clouds),)
    else:
        attempts = ((_time_window(lat, year), max_clouds),)
        if season_over(lat, year):  # before that, the rest of the year would put a winter image next to the summers of other years
            attempts += ((f"{year}-01-01/{year}-12-31", 60),)
    for period, clouds in attempts:
        search = catalog().search(
            collections=[s["collection"]],
            intersects=point,
            datetime=period,
            query={"eo:cloud_cover": {"lt": clouds}},
            max_items=limit,
        )
        items = list(search.items())
        if items:
            return sorted(items, key=lambda i: _ranking(i, sensor))
    return []


def _mask_invalid(mask: np.ndarray, sensor: str) -> np.ndarray:
    if sensor == "landsat":
        # qa_pixel bits: 0 fill value, 1 dilated cloud, 3 cloud, 4 cloud shadow
        bits = (1 << 0) | (1 << 1) | (1 << 3) | (1 << 4)
        return (mask.astype(np.uint16) & bits) != 0
    # Sentinel-2 scene classes: 0 no data, 1 defective, 3 shadow, 8/9 clouds, 10 cirrus
    return np.isin(mask, [0, 1, 3, 8, 9, 10])


def _keep_bright_roofs(invalid: np.ndarray, classes: np.ndarray, max_pixels: int = 5000) -> np.ndarray:
    """Undo false cloud detections on bright roofs (Sentinel-2).

    Until the end of 2021, the supplied cloud mask often took bright warehouse roofs for clouds. The holes made the model
    miss large halls, and built-up land appeared to jump in 2022. Real clouds cast shadows, roofs do not. If the image has
    hardly any cloud shadow, patches up to `max_pixels` (0.5 km²) therefore count as clear. Dark water can be mistaken for
    shadow. In that case only patches up to 0.15 km² count as clear, and only if there are hardly any larger ones.
    """
    import cv2
    clouds, shadows = np.isin(classes, [8, 9]).sum(), (classes == 3).sum()
    if shadows > 0.1 * clouds:
        max_pixels = 1500
    n, label, stats, _ = cv2.connectedComponentsWithStats(invalid.astype(np.uint8), connectivity=8)
    large = stats[:, cv2.CC_STAT_AREA] > max_pixels
    large[0] = False
    mask = large[label]
    return mask if shadows <= 0.1 * clouds or mask.mean() <= 0.02 else invalid


def _scaling(item, sensor: str) -> tuple[float, float]:
    """Raw values -> reflectance: value * factor + offset."""
    if sensor == "landsat":
        return 0.0000275, -0.2
    baseline = item.properties.get("s2:processing_baseline", "0")
    try:
        offset = -0.1 if float(baseline) >= 4.0 else 0.0
    except ValueError:
        offset = 0.0
    return 0.0001, offset


def utm_zone(lon: float) -> int:
    return min(int((lon + 180) // 6) + 1, 60)


def _grid(lat: float, lon: float) -> CRS:
    """The map grid of the location. All images of a location lie in it, otherwise the pixels would not line up."""
    return CRS.from_epsg((32600 if lat >= 0 else 32700) + utm_zone(lon))


def corners(lat: float, lon: float, radius_km: float) -> list[list[float]]:
    """Corners of the image area as [lon, lat]: top left, top right, bottom right, bottom left."""
    grid = _grid(lat, lon)
    x0, y0, x1, y1 = transform_bounds("EPSG:4326", grid, *bbox_around_point(lat, lon, radius_km), densify_pts=21)
    lons, lats = transform(grid, "EPSG:4326", [x0, x1, x1, x0], [y1, y1, y0, y0])
    return [[round(a, 6), round(b, 6)] for a, b in zip(lons, lats)]


def _read_window_area(href: str, bbox, form: tuple[int, int], method: Resampling) -> np.ndarray:
    with rasterio.Env(**GDAL_ENV), rasterio.open(href) as src:
        grid = _grid((bbox[1] + bbox[3]) / 2, (bbox[0] + bbox[2]) / 2)

        def read(source):
            b = transform_bounds("EPSG:4326", source.crs, *bbox, densify_pts=21)
            return from_bounds(*b, transform=source.transform)
        # Landsat uses northern zones in the southern hemisphere too. It is the same grid, only shifted.
        if src.crs.to_epsg() and src.crs.to_epsg() % 100 == grid.to_epsg() % 100:
            return src.read(1, window=read(src), out_shape=form, resampling=method, boundless=True, fill_value=0)
        with WarpedVRT(src, crs=grid, resampling=method, nodata=0) as vrt:
            # The reprojected image can be smaller than the window: fill missing edges with 0 (invalid)
            f = read(vrt)
            whole = rasterio.windows.Window(0, 0, vrt.width, vrt.height)
            if not rasterio.windows.intersect(f, whole):
                return np.zeros(form, dtype=src.dtypes[0])
            part = f.intersection(whole)
            target = np.zeros(form, dtype=src.dtypes[0])
            sy, sx = form[0] / f.height, form[1] / f.width
            z0, s0 = round((part.row_off - f.row_off) * sy), round((part.col_off - f.col_off) * sx)
            h, w = min(max(round(part.height * sy), 1), form[0] - z0), min(max(round(part.width * sx), 1), form[1] - s0)
            if h > 0 and w > 0:
                target[z0:z0 + h, s0:s0 + w] = vrt.read(1, window=part, out_shape=(h, w), resampling=method)
            return target


def load_scene(item, lat: float, lon: float, radius_km: float, sensor: str) -> dict:
    s = SENSORS[sensor]
    bbox = bbox_around_point(lat, lon, radius_km)
    side = max(16, round(2 * radius_km * 1000 / s["resolution_m"]))
    form = (side, side)

    mask_raw = _read_window_area(item.assets[s["mask"]].href, bbox, form, Resampling.nearest)
    invalid = _mask_invalid(mask_raw, sensor)
    if sensor == "sentinel2":
        invalid = _keep_bright_roofs(invalid, mask_raw)

    factor, offset = _scaling(item, sensor)
    bands = {}
    for name, asset in s["bands"].items():
        raw = _read_window_area(item.assets[asset].href, bbox, form, Resampling.bilinear).astype(np.float32)
        value = raw * factor + offset
        value[(raw == 0) | invalid] = np.nan
        bands[name] = np.clip(value, -0.05, 1.5)

    valid = float(np.mean(~np.isnan(bands["red"])))
    return {
        "bands": bands,
        "meta": {
            "id": item.id,
            "date": item.datetime.date().isoformat() if item.datetime else "",
            "platform": item.properties.get("platform", sensor),
            "scene_clouds": round(float(item.properties.get("eo:cloud_cover", -1)), 1),
            "valid_share": round(valid, 3),
            "radius_km": radius_km,
            "sensor": sensor,
            "resolution_m": s["resolution_m"],
        },
    }


def complement(image: dict, lat: float, lon: float) -> bool:
    """Images stored earlier lack the second shortwave band that the models need. Only load that one."""
    if "swir2" in image["bands"]:
        return False
    sensor = image["meta"]["sensor"]
    s = SENSORS[sensor]
    item = next(catalog().search(collections=[s["collection"]], ids=[image["meta"]["id"]]).items())
    raw = _read_window_area(item.assets[s["bands"]["swir2"]].href, bbox_around_point(lat, lon, image["meta"]["radius_km"]),
                           image["bands"]["red"].shape, Resampling.bilinear).astype(np.float32)
    factor, offset = _scaling(item, sensor)
    value = np.clip(raw * factor + offset, -0.05, 1.5)
    value[(raw == 0) | np.isnan(image["bands"]["red"])] = np.nan
    image["bands"]["swir2"] = value
    return True


def load_image_for(lat: float, lon: float, year: int | None, radius_km: float = 2.0, sensor: str = "landsat",
              attempts: int = 3, min_valid: float = 0.7, period: str | None = None,
              max_clouds: int = 30) -> dict | None:
    """Best image of a year (or period). Tries up to `attempts` scenes if the area is cloudy.

    None means that there is no usable scene. If scenes exist but none could be read, an error is raised, because callers store None for good.
    """
    best_one, error = None, None
    for item in find_scenes(lat, lon, year, sensor, max_clouds=max_clouds, period=period)[:attempts]:
        try:
            image = load_scene(item, lat, lon, radius_km, sensor)
        except Exception as failed:  # a single broken scene should not stop everything
            print(f"[satellite] {item.id}: {failed}")
            error = failed
            continue
        if best_one is None or image["meta"]["valid_share"] > best_one["meta"]["valid_share"]:
            best_one = image
        if image["meta"]["valid_share"] >= min_valid:
            break
    if best_one is None and error is not None:
        raise RuntimeError(f"no scene could be read at {lat}, {lon}") from error
    return best_one


def available_years(sensor: str, start_year: int = 2000) -> list[int]:
    return list(range(max(start_year, SENSORS[sensor]["first_year"]), date.today().year + 1))
