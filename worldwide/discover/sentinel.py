"""Pictures from Sentinel-2 (sentinel-cogs on AWS, contains modified Copernicus Sentinel data): for one box and two years the clearest
scene of the season, gaps and clouds filled from the next best scenes, both years with the same contrast."""
import concurrent.futures as cf
import functools
import json
import re

import cv2
import mgrs
import numpy as np
import rasterio
import requests
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform

import base

URL = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/"
FOLDER = "sentinel-s2-l2a-cogs"
NET = dict(base.NET, GDAL_HTTP_TIMEOUT="30", GDAL_HTTP_MAX_RETRY="3", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", GDAL_CACHEMAX=64)
CLOUD = np.isin(np.arange(12), [0, 1, 3, 8, 9, 10])  # classes of the scene classification that hide the ground: no data, shadow, cloud, haze
WATER = (226, 233, 237)  # colour where no picture exists
GRID = mgrs.MGRS()
# separate pools, because tasks of one wait for tasks of the next
places, lists, bands = cf.ThreadPoolExecutor(48), cf.ThreadPoolExecutor(48), cf.ThreadPoolExecutor(24)
web = requests.Session()
web.mount("https://", requests.adapters.HTTPAdapter(pool_connections=4, pool_maxsize=64))


def get(path):
    def once():
        r = web.get(URL + path, timeout=20)
        return r.text if r.status_code in (200, 403, 404) else r.raise_for_status()

    return base.again(once, times=3, wait=0.5)


def months(lat):
    """The season with little snow and few clouds. November and December count for the year after."""
    if lat >= 27:
        return 6, 7, 8, 9
    if lat >= 5:
        return 12, 1, 2, 3, 11
    if lat >= -5:
        return 6, 7, 8, 9, 1, 2
    return (6, 7, 8, 9) if lat >= -23 else (12, 1, 2, 3)


@functools.lru_cache(20000)
def exists(zone, band, square):
    return any("<Key>" in get(f"?list-type=2&max-keys=1&prefix={FOLDER}/{zone}/{band}/{square}/{y}/") for y in (2025, 2018))


@functools.lru_cache(20000)
def tiles(lat, lon):
    """Names of the scene tiles that cover a place, the best one first. Squares that are cut by a latitude band or by the edge of a zone
    also carry the name of their neighbour."""
    home, band = int((lon + 180) // 6) + 1, base.BANDS.index(GRID.toMGRS(lat, lon, MGRSPrecision=0)[-3])
    names = [(home, GRID.toMGRS(lat, lon, MGRSPrecision=0)[-2:])]
    middle = lambda z: z * 6 - 183
    for z in sorted((home - 1, home + 1), key=lambda z: abs(lon - middle(z))):
        if abs(lon - middle(z)) > 4.2:
            continue
        z = (z - 1) % 60 + 1
        (x,), (y,) = transform(4326, (32600 if lat >= 0 else 32700) + z, [lon], [lat])
        column = int(x // 100000)
        if 1 <= column <= 8:  # letters of the 100 km squares, the library only gives them for the zone a place belongs to
            names.append((z, "ABCDEFGHJKLMNPQRSTUVWXYZ"[(z - 1) % 3 * 8 + column - 1] + "ABCDEFGHJKLMNPQRSTUV"[(int(y // 100000) + (5 if z % 2 == 0 else 0)) % 20]))
    found = []
    for z, square in names:
        for b in (band, band - 1, band + 1):
            if 0 <= b < 20 and exists(z, base.BANDS[b], square):
                found.append(f"{z}{base.BANDS[b]}{square}")
                break
    return tuple(found) or (f"{home}{base.BANDS[band]}{names[0][1]}",)


@functools.lru_cache(6000)
def scenes(tile, season, year):
    zone, band, square = tile[:-3], tile[-3], tile[-2:]
    before = lambda m: m >= 11 and len(season) < 12
    pages = lists.map(lambda m: get(f"?list-type=2&delimiter=/&prefix={FOLDER}/{zone}/{band}/{square}/{year - before(m)}/{m}/"), season)
    names = re.findall(rf"<Prefix>({FOLDER}/\d+/\w/\w\w/\d+/\d+/([^/<]+))/</Prefix>", "".join(pages))

    def scene(name):
        try:
            d = json.loads(get(f"{name[0]}/{name[1]}.json"))["properties"]
        except Exception:
            return None
        shifted = float(d.get("s2:processing_baseline", "0")) >= 4 and not d.get("earthsearch:boa_offset_applied")  # brightness + 1000 since 2022
        return dict(path=name[0], date=d["datetime"][:10], offset=-1000 if shifted else 0, cloud=d.get("eo:cloud_cover", 100), gap=d.get("s2:nodata_pixel_percentage", 0))

    return [s for s in lists.map(scene, names) if s]


def promising(found):
    """The least cloudy scenes of every orbit. Scenes of one orbit miss the same corner of the tile, so they share the size of the gap."""
    count, out = {}, []
    for s in sorted(found, key=lambda s: s["cloud"]):
        k = round(s["gap"] / 12)
        if count.get(k, 0) < (9 if k == 0 else 5):
            count[k] = count.get(k, 0) + 1
            out.append(s)
    return sorted(out, key=lambda s: s["cloud"] + 0.4 * s["gap"])[:18]


def read(scene, band, crs, box, w, h, how):
    fine, want, n = 20 if band == "SCL" else 10, (box[2] - box[0]) / w, -1
    while n < 3 and fine * 2 ** (n + 2) <= want * 1.02:  # the reduced copy in the file that is just finer than needed
        n += 1

    def once():
        with rasterio.Env(**NET), rasterio.open(f"/vsicurl/{URL}{scene['path']}/{band}.tif", **(dict(overview_level=n) if n >= 0 else {})) as d:
            with WarpedVRT(d, crs=crs, transform=from_bounds(*box, w, h), width=w, height=h, resampling=how) as v:
                return v.read(1)

    return base.again(once, times=3, wait=0.4)


def day(date):
    return int((np.datetime64(date) - np.datetime64(date[:4] + "-01-01")).astype(int))


def apart(a, b):
    return min(abs(a - b), 365 - abs(a - b))


def shot(box, crs, lat, year, w, h, like=None):
    """One year. Returns brightness h x w x 3, pixels that have one, clear pixels, date of the main scene, share that stayed cloudy or empty.
    like: day of the year that the scene should be close to."""
    x, y = np.meshgrid(np.linspace(box[0] + 50, box[2] - 50, 5), np.linspace(box[1] + 50, box[3] - 50, 4))
    found = list(places.map(lambda p: tiles(round(p[1], 3), round(p[0], 3)), zip(*transform(crs, 4326, x.ravel(), y.ravel()))))
    first, rest = [f[0] for f in found], [t for f in found for t in f[1:]]
    often = lambda names: sorted(set(names), key=lambda t: (-names.count(t), t))
    todo = often(first)[:6]
    todo += [t for t in often(rest) if t not in todo][:4]
    out, state, date = np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.uint8), None  # state 0 empty, 1 cloudy, 2 clear
    sw, sh = w // 3, h // 3

    def look(scene):
        """Hidden pixels and haze: the darkest places in blue are brighter in haze."""
        try:
            hidden = CLOUD[np.minimum(read(scene, "SCL", crs, box, sw, sh, Resampling.nearest), 11)]
        except Exception:
            return None
        if (~hidden).mean() < 0.05:
            return hidden, 0.0
        try:
            v = read(scene, "B02", crs, box, sw, sh, Resampling.nearest).astype(np.float32)
        except Exception:
            return hidden, 0.05
        v = v[~hidden & (v > 0)]
        dark = np.percentile(v, 3) if len(v) > 20 else 0.0
        return hidden, float(dark + (scene["offset"] if dark > 1000 else 0)) / 1e4

    for tile in todo:
        for season in (months(lat), tuple(range(1, 13))):
            try:
                best = promising(scenes(tile, season, year))
            except Exception:
                best = []
            looked = [(s, *r) for s, r in zip(best, places.map(look, best)) if r is not None]
            for _ in range(4):
                need = cv2.resize((state < 2).astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
                if need.mean() < 0.012 or not looked:
                    break
                clear = min(haze for _, _, haze in looked)
                value = [(need & ~hidden).sum() / need.sum() - 4 * max(0.0, haze - clear - 0.01)
                         - (0.0015 * abs(int((np.datetime64(s["date"]) - np.datetime64(date)).astype(int))) if date else 0)
                         - (0.0012 * apart(day(s["date"]), like) if like is not None and not date else 0) for s, hidden, haze in looked]
                i = int(np.argmax(value))
                if value[i] <= 0.02 and date:
                    break
                scene, hidden, _ = looked.pop(i)
                how = Resampling.average if (box[2] - box[0]) / w > 14 else Resampling.bilinear
                try:
                    a = np.stack(list(bands.map(lambda b: read(scene, b, crs, box, w, h, how).astype(np.float32), ("B04", "B03", "B02"))), -1)
                except Exception:
                    continue
                there = ~(a == 0).any(-1)
                hidden = cv2.resize(cv2.dilate(hidden.astype(np.uint8), np.ones((3, 3), np.uint8)), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                a = np.clip(a + (scene["offset"] if there.any() and np.percentile(a[there], 1) > 950 else 0), 1, None) / 1e4
                use = there & ((state == 0) | (state == 1) & ~hidden)
                out[use], state[use] = a[use], np.where(hidden[use], 1, 2)
                date = date or scene["date"]
            if (state < 2).mean() < 0.05:
                break
        if (state == 0).mean() < 0.01:
            break
    return out, state > 0, state == 2, date, float((state < 2).mean())


def pair(box, epsg, w=396, h=264, years=(base.FIRST, base.LAST)):
    """Two pictures (uint8), each with its date and the share that stayed cloudy or empty. None if there is nothing at all.
    box: x0 y0 x1 y1 in metres of the zone epsg, already in the shape w:h."""
    crs = CRS.from_epsg(epsg)
    lat = transform(crs, 4326, [(box[0] + box[2]) / 2], [(box[1] + box[3]) / 2])[1][0]
    shots = []
    for year in years:
        shots.append(shot(box, crs, lat, year, w, h, day(shots[0][3]) if shots and shots[0][3] else None))
    if not any(there.any() for _, there, *_ in shots):
        return None
    v = np.concatenate([a[clear] if clear.mean() > 0.05 else a[there] for a, there, clear, *_ in shots])
    low, high = np.percentile(v, 1, 0), np.percentile(v, 98.5, 0)
    s = np.maximum(high - low, 0.10)
    s = 0.5 * s + 0.5 * s.max()  # half way between one contrast for all colours and one for each keeps the colours natural
    low = np.maximum((high + low) / 2 - s / 2, low - 0.02)
    out = []
    for a, there, _, date, bad in shots:
        image = (np.clip((a - low) / s, 0, 1) ** 0.75 * 255).astype(np.uint8)
        image[~there] = WATER
        out.append((image, date, bad))
    return out
