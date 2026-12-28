"""Images of the Brazilian-Chinese satellite CBERS-4A (camera WPM) for South America: 2 m in black and white, 8 m in colour.

Source: public bucket brazil-eosats of INPE on AWS (free, no account needed), CC BY-SA 3.0, new scenes every day.
Large cities in Brazil, Buenos Aires and La Paz are covered since 2020, nearly everything else only since 2025. North of the equator there is little.

The scenes are not where they claim to be: usually a few metres off, the simpler product (L2) about 60 m, and the colours up to 12 m against the
black and white image. Every scene is therefore laid over a clear Sentinel-2 image of the place, in fractions of a pixel. How well the two agree also
tells clouds from clear sky, so a scene that does not agree is not used at all.

  python -m atom.sources.cbers      looks up again which areas the satellite covers (static/cbers/footprints.json)
"""
from __future__ import annotations

import datetime as dt
import io
import json
import math
import re
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import rasterio
import requests
from affine import Affine
from PIL import Image
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds
from scipy import ndimage

from atom import cache
from atom.sources import satellite

BUCKET = "https://brazil-eosats.s3.us-west-2.amazonaws.com/"
FOLDER = "CBERS4A/WPM/"
FOOTPRINTS = Path(__file__).resolve().parents[2] / "static" / "cbers" / "footprints.json"
PAN, COLOURS = 0, (3, 2, 1)  # band numbers in the file names: black and white; red, green, blue
RADIUS_KM = 2.56             # surroundings that are compared with Sentinel-2, clouds further away are not noticed
STEP = 10                    # in pixels of this many metres
REACH = 15                   # and moved by up to this many of them
AGREE = 0.35                 # correlation with Sentinel-2: clear scenes reach 0.4 to 0.75, clouds stay below 0.1
PER_YEAR = 6                 # scenes of one year that are tried at most
FIRST_ZOOM, LAST_ZOOM = 11, 17


# Which scenes are there?

@lru_cache
def footprints() -> dict[str, list[float]]:
    """{"path/row": [west, south, east, north]}"""
    return json.loads(FOOTPRINTS.read_text()) if FOOTPRINTS.exists() else {}


def covers(lat: float, lon: float) -> list[str]:
    return [k for k, (w, s, e, n) in footprints().items() if w < lon < e and s < lat < n]


def _folders(prefix: str) -> list[str]:
    """Names of the folders below `prefix`."""
    found, more = [], {}
    while True:
        r = requests.get(BUCKET, params={"list-type": 2, "delimiter": "/", "prefix": prefix, **more}, timeout=30)
        r.raise_for_status()
        found += [p for p in re.findall(r"<Prefix>([^<]+)</Prefix>", r.text) if p != prefix]
        token = re.search(r"<NextContinuationToken>([^<]+)<", r.text)
        if not token:
            return sorted(set(found))
        more = {"continuation-token": token[1].replace("&amp;", "&")}


def _day(scene: str) -> str:
    y, m, d = re.search(r"_WPM_(\d{4})(\d{2})(\d{2})_", scene).groups()
    return f"{y}-{m}-{d}"


def scenes(lat: float, lon: float) -> list[str]:
    """All scenes whose area contains the point, oldest first. They are looked up once a day."""
    def of(area):
        key = cache.slug(area, dt.date.today())
        known = cache.load_json("cbers", key)
        if known is None:
            known = [s for s in cache.with_retries(_folders, f"{FOLDER}{area}/", attempts=3) if re.search(r"_WPM_\d{8}_\d+_\d+_L\d/$", s)]
            cache.save_json("cbers", key, known)
        return known
    areas = covers(lat, lon)
    if not areas:
        return []
    with ThreadPoolExecutor(4) as pool:
        return sorted(sum(pool.map(of, areas), []), key=_day)


def _address(scene: str, band: int) -> str:
    return f"/vsicurl/{BUCKET}{scene}{scene.rstrip('/').split('/')[-1]}_BAND{band}.tif"


# Where does a scene really lie?

def offset(moved: np.ndarray, fixed: np.ndarray) -> tuple[list[float], float]:
    """How many pixels `moved` lies further down and to the right than `fixed`, in fractions of a pixel, and how well they agree then (-1 to 1).
    Only patterns smaller than about 200 m count, so that season and light do not matter."""
    edge = np.outer(*[np.hanning(len(fixed))] * 2)
    a, b = ((v - ndimage.gaussian_filter(v, 8)) * edge for v in (moved.astype(float), fixed.astype(float)))
    c = np.fft.fftshift(np.fft.ifft2(np.fft.fft2(a) * np.conj(np.fft.fft2(b))).real) / max(a.std() * b.std() * a.size, 1e-9)
    m = len(a) // 2
    c = c[m - REACH:m + REACH + 1, m - REACH:m + REACH + 1]
    best = np.clip(np.unravel_index(c.argmax(), c.shape), 1, 2 * REACH - 1)
    at = []
    for axis in np.eye(2, dtype=int):  # the top of a parabola through the best value and its neighbours
        before, here, after = (c[tuple(best + k * axis)] for k in (-1, 0, 1))
        bend = before - 2 * here + after
        at.append(float(best @ axis - REACH + (0.5 * (before - after) / bend if bend < 0 else 0)))
    return at, float(c.max())


def _read(address: str, lat: float, lon: float, method=Resampling.average) -> np.ndarray:
    side = round(2000 * RADIUS_KM / STEP)
    return satellite._read_window_area(address, satellite.bbox_around_point(lat, lon, RADIUS_KM), (side, side), method).astype(np.float32)


def reference(lat: float, lon: float) -> np.ndarray | None:
    """Red band of a clear Sentinel-2 image of the last years, whatever the season. Its position is right to a few metres."""
    key = cache.slug("cbers-reference", round(lat, 3), round(lon, 3))
    known = cache.load_image(key)
    if known and not known.get("empty"):
        return known["bands"]["red"]
    this, bands = dt.date.today().year, satellite.SENSORS["sentinel2"]["bands"]
    for year in (this - 1, this - 2, this - 3):
        for item in satellite.find_scenes(lat, lon, None, "sentinel2", max_clouds=20, period=f"{year}-01-01/{year}-12-31")[:12]:  # some only touch the place
            try:
                classes, red = (_read(item.assets[a].href, lat, lon, m) for a, m in (("SCL", Resampling.nearest), (bands["red"], Resampling.bilinear)))
            except Exception as e:  # a single broken scene should not stop everything
                print(f"[cbers] {item.id}: {e!r}", flush=True)
                continue
            invalid = satellite._keep_bright_roofs(satellite._mask_invalid(classes, "sentinel2"), classes)
            if invalid.mean() > 0.05:
                continue
            red = np.where(invalid | (red == 0), np.median(red[~invalid]), red)
            cache.save_image(key, {"bands": {"red": red}, "meta": {"id": item.id}})
            return red
    return None


def _look(scene: str, lat: float, lon: float, fixed: np.ndarray) -> dict | None:
    """Position, colours and quality of a scene at this place. None if it is cloudy, incomplete or does not reach the place."""
    pan = _read(_address(scene, PAN), lat, lon)
    if (pan > 0).mean() < 0.98:
        return None
    moved, agree = offset(pan, fixed)
    if agree < AGREE:
        return None
    shifts, stretch = {PAN: moved}, []
    for band in COLOURS:
        v = _read(_address(scene, band), lat, lon)
        if (v > 0).mean() < 0.98:
            return None
        shifts[band] = [p + q for p, q in zip(moved, offset(v, pan)[0])]
        stretch.append([float(q) for q in np.percentile(v, (0.5, 99))])
    return {"scene": scene, "date": _day(scene), "agree": round(agree, 2), "stretch": stretch,
            "shift_m": {str(b): [round(STEP * s, 1) for s in v] for b, v in shifts.items()}}  # metres to the south and to the east


def images(lat: float, lon: float) -> list[dict]:
    """The best clear scene of every year at this place, oldest first. If all are from one year, the first and the last clear one of it."""
    lat, lon = round(lat, 3), round(lon, 3)
    every = scenes(lat, lon)
    if not every:
        return []
    key = cache.slug("place", lat, lon, len(every), _day(every[-1]))
    known = cache.load_json("cbers", key)
    if known is not None:
        return known
    fixed = reference(lat, lon)
    if fixed is None:
        return []
    years: dict[str, list[str]] = {}
    for s in reversed(every):
        years.setdefault(_day(s)[:4], []).append(s)
    chosen = [s for v in years.values() for s in sorted(v, key=lambda s: "_L4/" not in s)[:PER_YEAR]]  # the better placed product first
    failed = False

    def look(s):
        nonlocal failed
        try:
            return _look(s, lat, lon, fixed)
        except Exception as e:  # a single broken scene should not stop everything
            print(f"[cbers] {s}: {e!r}", flush=True)
            failed = True
    with ThreadPoolExecutor(8) as pool:
        clear = [i for i in pool.map(look, chosen) if i]
    best = {}
    for i in clear:
        y = i["date"][:4]
        if y not in best or i["agree"] > best[y]["agree"]:
            best[y] = i
    found = sorted(best.values(), key=lambda i: i["date"]) if len(best) > 1 else sorted(clear, key=lambda i: i["date"])[::max(len(clear) - 1, 1)]
    for i in found:
        i["id"] = cache.slug(i["scene"].rstrip("/").split("/")[-1], lat, lon)
        cache.save_json("cbers", i["id"], i)
    if not failed:
        cache.save_json("cbers", key, found)
    return found


def _placed(info: dict, band: int, src) -> Affine:
    """Where the pixels of a scene really lie."""
    south, east = info["shift_m"][str(band)]
    return Affine.translation(-east, south) * src.transform


def _warped(info: dict, band: int, **target) -> np.ndarray:
    with rasterio.Env(**satellite.GDAL_ENV), rasterio.open(_address(info["scene"], band)) as src:
        with WarpedVRT(src, src_transform=_placed(info, band, src), resampling=Resampling.cubic, nodata=0, src_nodata=0, **target) as vrt:
            return vrt.read(1).astype(np.float32)


def window(info: dict, band: int, lat: float, lon: float, radius_km: float, shape: tuple[int, int]) -> np.ndarray:
    """One band of a scene from images() on the map grid of the app. 0 = no data."""
    grid = satellite._grid(lat, lon)
    box = transform_bounds("EPSG:4326", grid, *satellite.bbox_around_point(lat, lon, radius_km), densify_pts=21)
    return satellite.retry_read(lambda: _warped(info, band, crs=grid, transform=from_bounds(*box, shape[1], shape[0]), width=shape[1], height=shape[0]))


# Tiles for the map

def _square(z: int, x: int, y: int) -> tuple[float, float, float]:
    """Left, top and width of a map tile in metres of the web map."""
    whole = 2 * math.pi * 6378137
    return x * whole / 2 ** z - whole / 2, whole / 2 - y * whole / 2 ** z, whole / 2 ** z


def sharpen(colours: np.ndarray, pan: np.ndarray, blur: float) -> np.ndarray:
    """The colours of the 8 m image with the detail of the 2 m image. blur: 8 m in pixels, divided by two."""
    if blur < 0.4:
        return colours
    soft = ndimage.gaussian_filter(pan, blur)
    return colours * np.clip(pan / np.maximum(soft, 1), 0.4, 2.5)


def tile(ident: str, z: int, x: int, y: int, size: int = 256) -> bytes | None:
    """One map tile as JPEG, in natural colours. None if the image is not known or does not reach this far. ident: see images()."""
    info = cache.load_json("cbers", ident) if re.fullmatch(r"CBERS_4A_WPM_[A-Za-z0-9_.-]+", ident) else None
    if not info or not FIRST_ZOOM <= z <= LAST_ZOOM or not (0 <= x < 2 ** z and 0 <= y < 2 ** z):
        return None
    edge = 16  # a little more than the tile, so that blurring leaves no seams
    left, top, width = _square(z, x, y)
    step, side = width / size, size + 2 * edge
    grid = Affine(step, 0, left - edge * step, 0, -step, top + edge * step)

    def read(band):
        return _warped(info, band, crs="EPSG:3857", transform=grid, width=side, height=side)
    with ThreadPoolExecutor(4) as pool:
        pan, *colours = pool.map(lambda b: satellite.retry_read(read, b, attempts=2), (PAN, *COLOURS))
    colours = np.stack(colours)
    seen = (pan > 0) & (colours > 0).all(0)
    if not seen[edge:-edge, edge:-edge].any():
        return None
    ground = step * math.cos(math.atan(math.sinh(math.pi * (1 - 2 * (y + 0.5) / 2 ** z))))  # metres per pixel here
    low, high = np.array(info["stretch"], np.float32).T[..., None, None]
    v = np.clip((sharpen(colours, pan, 4 / ground) - low) / np.maximum(high - low, 1), 0, 1) ** (1 / 1.5)
    out = io.BytesIO()
    Image.fromarray((np.where(seen, v, 0.05) * 255).astype(np.uint8)[:, edge:-edge, edge:-edge].transpose(1, 2, 0)).save(out, "JPEG", quality=88)
    return out.getvalue()


def _build_footprints() -> None:
    """Every area the satellite has covered. All scenes of one path and row cover nearly the same land, so one of them is enough."""
    with ThreadPoolExecutor(32) as pool:
        areas = sum(pool.map(_folders, _folders(FOLDER)), [])

        def bounds(area):
            for scene in reversed(_folders(area)):
                try:
                    with rasterio.Env(**satellite.GDAL_ENV), rasterio.open(_address(scene, 3)) as src:
                        return [round(v, 2) for v in transform_bounds(src.crs, "EPSG:4326", *src.bounds)]
                except rasterio.errors.RasterioIOError:
                    continue
        found = {a[len(FOLDER):-1]: b for a, b in zip(areas, pool.map(bounds, areas)) if b}
    FOOTPRINTS.parent.mkdir(parents=True, exist_ok=True)
    FOOTPRINTS.write_text(json.dumps(found, separators=(",", ":")))
    print(f"{len(found)} of {len(areas)} areas")


if __name__ == "__main__":
    _build_footprints()
