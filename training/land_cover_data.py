"""Training data for the land cover model: satellite images from around the world with ESA WorldCover 2021 as the target.

WorldCover is itself a model result (about 77% correct according to ESA), but worldwide and at 10 m resolution.
Places within 60 km of test cities and own locations are left out, so that the evaluation stays fair.
"""
import datetime as dt
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from atom import watchlist  # noqa: E402
from atom.sources import satellite as s  # noqa: E402

TARGET = ROOT / "data/training/land_cover"
CITIES = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_populated_places_simple.geojson"
EXCLUDED = [(-15.8, -47.9), (43.6, 3.9), (42.8, 13.1), (-22.9, -43.2), (48.7, 2.2), (39.5, -0.4), (25.2, 55.3), (36.2, -115.1), (45.5, 9.2), (29.6, 106.5)]
PIX = {"sentinel2": (320, 10), "landsat": (160, 30)}
BAND6 = {"sentinel2": ["B02", "B03", "B04", "B08", "B11", "B12"], "landsat": ["blue", "green", "red", "nir08", "swir16", "swir22"]}


def distance(a, b):
    return 111 * np.hypot(a[0] - b[0], (a[1] - b[1]) * np.cos(np.radians(a[0])))


def places(count: int = 330) -> list[tuple[float, float]]:
    z = np.random.default_rng(7)
    excluded = EXCLUDED + [(o["lat"], o["lon"]) for o in watchlist.load_places()]
    st = [f["geometry"]["coordinates"][::-1] for f in requests.get(CITIES, timeout=60).json()["features"]]
    output = []
    while len(output) < count:
        la, lo = st[z.integers(len(st))]
        km = z.uniform(2, 12) if z.random() < 0.6 else z.uniform(20, 90)  # 60% urban fringe, 40% rural
        w = z.uniform(0, 2 * np.pi)
        p = (la + km / 111 * np.sin(w), lo + km / 111 / np.cos(np.radians(la)) * np.cos(w))
        if abs(p[0]) < 62 and all(distance(p, t) > 60 for t in excluded):
            output.append((round(p[0], 4), round(p[1], 4)))
    return output


def places_temperate(count: int = 220) -> list[tuple[float, float]]:
    """Addition: forest and farmland in Central and Northern Europe, Russia, North America and Northeast Asia.

    Reason: the model took pine forest in Brandenburg for cropland. The expert maps contain only about 70 places in Central Europe.
    The area around the own locations (60 km, including Grünheide near Berlin) is left out and still serves as a test.
    """
    z = np.random.default_rng(21)
    excluded = EXCLUDED + [(o["lat"], o["lon"]) for o in watchlist.load_places()]
    st = [f["geometry"]["coordinates"][::-1] for f in requests.get(CITIES, timeout=60).json()["features"]]
    europa = [p for p in st if 44 < p[0] < 61 and -9 < p[1] < 42]
    rest = [p for p in st if 38 < p[0] < 61 and (p[1] < -60 or 42 <= p[1] < 140)]
    output = []
    while len(output) < count:
        g = europa if z.random() < 0.65 else rest
        la, lo = g[z.integers(len(g))]
        km, w = z.uniform(5, 110), z.uniform(0, 2 * np.pi)
        p = (la + km / 111 * np.sin(w), lo + km / 111 / np.cos(np.radians(la)) * np.cos(w))
        if p[0] < 62 and all(distance(p, t) > 60 for t in excluded):
            output.append((round(p[0], 4), round(p[1], 4)))
    return output


def read(href, crs, geo_transform, n, method):
    with rasterio.Env(**s.GDAL_ENV), rasterio.open(href) as src, WarpedVRT(src, crs=crs, transform=geo_transform, width=n, height=n, resampling=method, nodata=0) as v:
        return v.read(1)


def load(no: int, lat: float, lon: float) -> str:
    target = TARGET / f"{no:04d}.npz"
    if target.exists():
        return "present"
    crs = s._grid(lat, lon)
    x, y = (v[0] for v in transform("EPSG:4326", crs, [lon], [lat]))
    point = {"type": "Point", "coordinates": [lon, lat]}
    wc = [i for i in s.catalog().search(collections=["esa-worldcover"], intersects=point).items() if "2021" in i.id]
    if not wc:
        return "no WorldCover"
    output = {"lat": lat, "lon": lon}
    for sensor, (n, m) in PIX.items():
        geo_transform = from_origin(round(x / m) * m - n * m / 2, round(y / m) * m + n * m / 2, m, m)
        area_map = read(wc[0].assets["map"].href, crs, geo_transform, n, Resampling.nearest if m == 10 else Resampling.mode)
        if (area_map == 80).mean() > 0.9 or (area_map == 0).mean() > 0.2:
            return "only water"
        output[f"{sensor}_map"] = area_map
        k = 0
        for period in ("2021-01-01/2021-05-31", "2021-06-01/2021-09-30", "2021-10-01/2021-12-31"):
            for item in s.find_scenes(lat, lon, None, sensor, max_clouds=25, period=period)[:2]:
                if sensor == "landsat" and item.properties["platform"] == "landsat-7":
                    continue
                mask = s._mask_invalid(read(item.assets[s.SENSORS[sensor]["mask"]].href, crs, geo_transform, n, Resampling.nearest), sensor)
                if mask.mean() > 0.15:
                    continue
                f, o = s._scaling(item, sensor)
                b = np.stack([read(item.assets[a].href, crs, geo_transform, n, Resampling.bilinear).astype(np.float32) for a in BAND6[sensor]])
                output[f"{sensor}_{k}"] = np.where(mask | (b == 0).any(0), np.nan, b * f + o).astype(np.float16)
                k += 1
                break
        if k == 0:
            return f"no images {sensor}"
    np.savez_compressed(target, **output)
    return "ok"


if __name__ == "__main__":
    TARGET.mkdir(parents=True, exist_ok=True)
    addition = len(sys.argv) > 1 and sys.argv[1] == "temperate"
    entries = places_temperate() if addition else places()

    def safe(a):
        for _ in range(2):
            try:
                return load(*a)
            except Exception as e:
                f = repr(e)[:90]
        return f
    with ThreadPoolExecutor(12) as p:
        for i, e in enumerate(p.map(safe, [(i + (1000 if addition else 0), *o) for i, o in enumerate(entries)])):
            if e != "ok" or i % 25 == 0:
                print(dt.datetime.now().strftime("%H:%M"), i, e, flush=True)
    print("done", len(list(TARGET.glob("*.npz"))))
