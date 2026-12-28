"""Load satellite images from Landsat (from 1984) and Sentinel-2 (from 2017).

Source: Microsoft Planetary Computer (free, no account needed).
Only a small area around the location is read, not the whole scene.

Result of `load_image_for`: a dict with bands as reflectance (0..1, NaN = invalid)
and metadata (date, satellite, cloud cover).
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import numpy as np
import planetary_computer
import pystac_client
import rasterio
import rasterio.transform
import rasterio.windows
from rasterio.enums import Resampling
from rasterio.crs import CRS
from rasterio.features import geometry_mask, is_valid_geom
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform, transform_bounds
from rasterio.windows import from_bounds

from atom import cache, progress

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
    "GDAL_HTTP_TIMEOUT": "900",  # a slow line is no reason to give up, only one on which nearly nothing arrives: less than 1 kB per second for half a minute
    "GDAL_HTTP_LOW_SPEED_LIMIT": "1000",
    "GDAL_HTTP_LOW_SPEED_TIME": "30",
    "GDAL_HTTP_CONNECTTIMEOUT": "10",
    "GDAL_HTTP_MAX_RETRY": "3",
    "GDAL_HTTP_RETRY_DELAY": "1",
    "VSI_CACHE": "TRUE",
}


def retry_read(read, *a, attempts: int = 4):
    """read(*a) from the network, tried again after an error. GDAL remembers a transfer that broke off and often answers later reads of the file with
    the same error, until the app is started again. That is why the further tries let it forget the file."""
    def again():
        with rasterio.Env(CPL_VSIL_CURL_NON_CACHED="/vsicurl/"):
            return read(*a)
    try:
        return read(*a)
    except rasterio.errors.RasterioIOError:
        return cache.with_retries(again, attempts=attempts - 1)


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


def shown(item, square: tuple[float, float, float, float]) -> float:
    """Share of a square (see bbox_around_point) that lies inside the outline of a scene. 1 if the scene has none that can be read."""
    outline = getattr(item, "geometry", None)
    if not outline or not is_valid_geom(outline):
        return 1.0
    return 1 - float(geometry_mask([outline], (20, 20), rasterio.transform.from_bounds(*square, 20, 20)).mean())


def one_per_day(items, square: tuple[float, float, float, float]) -> list:
    """Neighbouring tiles overlap and show the same day. The one that shows most of the square stays, otherwise an image could end in the middle of the place.
    If they show the same, it is the fuller tile."""
    days = {}
    for i in sorted(items, key=lambda i: (-round(shown(i, square), 1), i.properties.get("s2:nodata_pixel_percentage", 0))):
        days.setdefault(i.datetime.date(), i)
    return list(days.values())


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
    return retry_read(_read_once, href, bbox, form, method, attempts=2)  # there are other scenes


def _read_once(href: str, bbox, form: tuple[int, int], method: Resampling) -> np.ndarray:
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


def load_scene(item, lat: float, lon: float, radius_km: float, sensor: str, mask_raw: np.ndarray | None = None) -> dict:
    """mask_raw: the mask of the scene, if it was already read."""
    s = SENSORS[sensor]
    bbox = bbox_around_point(lat, lon, radius_km)
    side = max(16, round(2 * radius_km * 1000 / s["resolution_m"]))
    form = (side, side)

    if mask_raw is None:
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


def _sun(item) -> list[float] | None:
    """Elevation and azimuth of the sun in degrees (Sentinel-2)."""
    p = item.properties
    return [round(90 - p["s2:mean_solar_zenith"], 1), round(p["s2:mean_solar_azimuth"], 1)] if {"s2:mean_solar_zenith", "s2:mean_solar_azimuth"} <= set(p) else None


def _days_apart(a: int, b: int) -> int:
    return min(abs(a - b), 365 - abs(a - b))


def same_season(scenes: list[list], lat: float) -> list[list]:
    """Scenes of two years -> both lists sorted so that clear scenes from the same time of the year come first.
    That time is the one with the clearest pair, close to midsummer outside the tropics."""
    day = lambda i: i.datetime.timetuple().tm_yday
    clouds = lambda i: i.properties.get("eo:cloud_cover", 100)
    summer = 196 if lat > 15 else 15 if lat < -15 else None
    first, _ = min(((a, b) for a in scenes[0] for b in scenes[1]),
                   key=lambda q: clouds(q[0]) + clouds(q[1]) + 0.5 * _days_apart(day(q[0]), day(q[1])) + (0.15 * _days_apart(day(q[0]), summer) if summer else 0))
    return [sorted(s, key=lambda i: clouds(i) + 0.5 * _days_apart(day(i), day(first))) for s in scenes]


def matching_images(lat: float, lon: float, since: int, until: int, radius_km: float, count: int = 3, attempts: int = 12) -> tuple[list[dict], list[dict]] | None:
    """Up to `count` clear Sentinel-2 images of each of the two years, taken at about the same time of the year. None if a year has no clear image."""
    place = (round(lat, 4), round(lon, 4), radius_km)
    key = cache.slug("matching", *place, since, until, count)
    over = date.today().year > until
    chosen = cache.load_json("matching", key) if over else None
    if chosen:
        stored = [[cache.load_image(cache.slug("scene", *place, i)) for i in ids] for ids in chosen]
        if all(b and not b.get("empty") for s in stored for b in s):
            return tuple(stored)
    scenes = []
    for year in (since, until):
        found = catalog().search(collections=["sentinel-2-l2a"], intersects={"type": "Point", "coordinates": [lon, lat]}, datetime=f"{year}-01-01/{year}-12-31",
                                 query={"eo:cloud_cover": {"lt": 40}}, limit=200).items()
        scenes.append(one_per_day(found, bbox_around_point(lat, lon, radius_km)))
    if not all(scenes):
        return None

    def load(item):
        name = cache.slug("scene", *place, item.id)
        image = cache.load_image(name)
        if image is None:
            side = max(16, round(200 * radius_km))
            classes = _read_window_area(item.assets["SCL"].href, bbox_around_point(lat, lon, radius_km), (side, side), Resampling.nearest)
            clear = 1 - _keep_bright_roofs(_mask_invalid(classes, "sentinel2"), classes).mean()  # one small read instead of seven for a cloudy scene
            image = load_scene(item, lat, lon, radius_km, "sentinel2") if clear >= 0.85 else {"empty": True}
            if "meta" in image:
                image["meta"]["sun"] = _sun(item)
            cache.save_image(name, image if "meta" in image else None)
        return image if "meta" in image and image["meta"]["valid_share"] >= 0.85 else None
    out, failed = [], None
    for year in same_season(scenes, lat):
        got = []
        for k in range(0, min(len(year), attempts), count):
            with ThreadPoolExecutor(count) as pool:
                for job in [pool.submit(load, i) for i in year[k:k + count]]:
                    try:
                        got += [b for b in [job.result()] if b]
                    except Exception as e:  # a single broken scene should not stop everything
                        print(f"[satellite] {e!r}", flush=True)
                        failed = e
                    progress.say(f"Loading image pairs of the same season, {sum(map(len, out)) + min(len(got), count)} of {2 * count}")
            if len(got) >= count:
                break
        out.append(got[:count])
    if not all(out):
        if failed:
            raise RuntimeError(f"no scene could be read at {lat}, {lon}") from failed
        return None
    if over and not failed:
        cache.save_json("matching", key, [[b["meta"]["id"] for b in s] for s in out])
    return tuple(out)


HALF_YEAR_DAYS = 91  # before and after the day in the middle


def season_images(lat: float, lon: float, middle: date, radius_km: float, count: int = 12, first: tuple[str, ...] = ()) -> list[dict]:
    """The `count` clearest Sentinel-2 images from about six months around a day, as load_scene() returns them. first: days that come before all others,
    those of images that matching_images() has stored, because they need no download."""
    start, last = middle - timedelta(HALF_YEAR_DAYS), min(middle + timedelta(HALF_YEAR_DAYS), date.today())
    square = bbox_around_point(lat, lon, radius_km)
    found = catalog().search(collections=["sentinel-2-l2a"], intersects={"type": "Point", "coordinates": [lon, lat]}, datetime=f"{start}/{last}",
                             query={"eo:cloud_cover": {"lt": 60}}, limit=200).items()
    scenes = sorted(one_per_day(found, square), key=lambda i: (i.datetime.date().isoformat() not in first, i.properties.get("eo:cloud_cover", 100)))
    side = max(16, round(200 * radius_km))

    def look(item):
        """What is needed to load a clear scene, None if it is cloudy. This is one small read, the bands are more than a hundred times as large."""
        stored = cache.load_image(cache.slug("scene", round(lat, 4), round(lon, 4), radius_km, item.id))
        if stored:
            return None if stored.get("empty") else (item, None, stored)
        classes = _read_window_area(item.assets["SCL"].href, square, (side, side), Resampling.nearest)
        return (item, classes, None) if 1 - _keep_bright_roofs(_mask_invalid(classes, "sentinel2"), classes).mean() >= 0.9 else None

    def load(clear):
        item, classes, stored = clear
        return stored or load_scene(item, lat, lon, radius_km, "sentinel2", classes)

    def attempt(read, some):
        for item, job in [(s, pool.submit(read, s)) for s in some]:
            try:
                yield job.result()
            except Exception as e:  # one broken scene less does not matter
                print(f"[satellite] {getattr(item, 'id', None) or item[0].id}: {e!r}", flush=True)
    out = []
    with ThreadPoolExecutor(6) as pool:
        for k in range(0, len(scenes), 6):
            clear = [c for c in attempt(look, scenes[k:k + 6]) if c]
            while clear and len(out) < count:  # never more than are missing
                now, clear = clear[:count - len(out)], clear[count - len(out):]
                out += [b for b in attempt(load, now) if b["meta"]["valid_share"] >= 0.9]
                progress.say(f"Loading more images of the same half-year, {len(out)} of up to {count}")
            if len(out) >= count:
                break
    return out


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
    scenes = one_per_day(find_scenes(lat, lon, year, sensor, max_clouds=max_clouds, period=period), bbox_around_point(lat, lon, radius_km))
    for item in sorted(scenes, key=lambda i: _ranking(i, sensor))[:attempts]:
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
