"""Training data for new construction: Sentinel-2 and radar images of 2018 and 2023, with Google's yearly building maps as the target.

  new_buildings_data.py [windows] [minutes] [test windows]
      stops when there are that many training windows and test windows, or after that many minutes. Finished ones are kept.

Open Buildings 2.5D Temporal (Google, used under CC BY 4.0) gives a building probability per year for Africa, South and Southeast Asia and
Latin America. It is a model result itself, so only clear cases count: new = no building in 2018 and a building in 2023. Unclear pixels are ignored.
Windows lie in and around cities. Some countries are only used for the test. Places near the app's own locations are left out.
Images: Sentinel-2 L2A and Sentinel-1 RTC from the Planetary Computer.
"""
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import rasterio
import rasterio.warp
import rasterio.windows
import requests
from rasterio.enums import Resampling
from rasterio.warp import transform
from rasterio.windows import Window

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "training")]
from atom import watchlist  # noqa: E402
from atom.development import test_locations  # noqa: E402
from atom.sources import satellite as s  # noqa: E402
from built_use_data import retry  # noqa: E402
from land_cover_data import CITIES, EXCLUDED  # noqa: E402

D = ROOT / "data/training/new_buildings_2"  # 2: with quiet windows. Must not be mixed with the earlier selection
BUCKET = "https://storage.googleapis.com/open-buildings-temporal-data/"
LIST = "https://storage.googleapis.com/storage/v1/b/open-buildings-temporal-data/o"
YEARS = (2018, 2023)
# Many cities in these countries are cloudy or lack the building map, so there are ten of them, and the test has its own quota
TEST_COUNTRIES = {"Kenya", "Peru", "Thailand", "Nigeria", "Colombia", "Tanzania", "Ecuador", "Bolivia", "Cambodia", "Uganda"}
TILE, SIZE = 1250, 512  # pixels of 10 m: one map tile, one window
RADIUS = SIZE * 10 / 2000
NEW, NONE = 0.35, 0.12  # building probability averaged over 10 m: from here on "building", below "no building"
QUIET = 0.25  # share of training windows drawn without looking for construction, so that the model also learns what stays the same


@lru_cache
def manifests() -> dict[str, list[str]]:
    """EPSG code -> names of the lists for 2018."""
    out, token = {}, None
    while True:
        d = retry(lambda: requests.get(LIST, params={"prefix": "v1/manifests/", "pageToken": token, "fields": "nextPageToken,items(name)"}, timeout=(5, 60)).json())
        for i in d.get("items", []):
            m = re.search(r"EPSG_(\d+)_2018_06_30", i["name"])
            if m:
                out.setdefault(m[1], []).append(i["name"])
        token = d.get("nextPageToken")
        if not token:
            return out


@lru_cache(maxsize=None)
def tiles(name: str) -> dict[tuple[float, float], str]:
    """Upper left corner of every tile (UTM) -> address."""
    j = retry(lambda: requests.get(BUCKET + name, timeout=(5, 120)).json())
    base = j["uriPrefix"].replace("gs://open-buildings-temporal-data/", BUCKET)
    return {(t["affineTransform"]["translateX"], t["affineTransform"]["translateY"]): base + t["uris"][0] for q in j["tilesets"] for t in q["sources"]}


def cities(z) -> list[tuple]:
    own = EXCLUDED + [(o["lat"], o["lon"]) for o in watchlist.load_places() + test_locations()]
    out = []
    for f in retry(lambda: requests.get(CITIES, timeout=(5, 90)).json())["features"]:
        (lon, lat), p = f["geometry"]["coordinates"][:2], f["properties"]
        near = min(111 * np.hypot(lat - a, (lon - b) * np.cos(np.radians(lat))) for a, b in own)
        if -40 < lat < 33 and p.get("pop_max", 0) > 100_000 and near > 60:
            out.append((lat, lon, p.get("adm0name", "")))
    z.shuffle(out)
    return out


def presence(url: str) -> np.ndarray:
    """Building probability of one tile, averaged to 10 m. Missing values are NaN."""
    with rasterio.Env(**s.GDAL_ENV), rasterio.open("/vsicurl/" + url) as d:
        return d.read(3, out_shape=(TILE, TILE), resampling=Resampling.average, masked=True).filled(np.nan)


def radar(lat: float, lon: float, year: int, orbit: int, bbox) -> np.ndarray | None:
    """Mean of up to four images of the year from one orbit: VV and VH in decibels."""
    items = sorted((i for i in s.catalog().search(collections=["sentinel-1-rtc"], intersects={"type": "Point", "coordinates": [lon, lat]}, datetime=f"{year}-01-01/{year}-12-31").items()
                    if i.properties["sat:relative_orbit"] == orbit and {"vv", "vh"} <= set(i.assets)), key=lambda i: i.datetime)
    if len(items) < 3:
        return None
    stack = []
    for q in sorted({round(v * (len(items) - 1)) for v in (0.1, 0.37, 0.63, 0.9)}):
        a = np.stack([s._read_window_area(items[q].assets[b].href, bbox, (SIZE, SIZE), Resampling.bilinear) for b in ("vv", "vh")]).astype(np.float32)
        a[a <= 0] = np.nan
        if np.isfinite(a).mean() > 0.95:
            stack.append(a)
    return 10 * np.log10(np.clip(np.nanmean(stack, 0), 1e-4, 10)) if len(stack) >= 2 else None


def orbits(lat: float, lon: float) -> list[int]:
    """Relative orbits that exist in both years, the most frequent first."""
    seen = []
    for y in YEARS:
        n = {}
        for i in s.catalog().search(collections=["sentinel-1-rtc"], intersects={"type": "Point", "coordinates": [lon, lat]}, datetime=f"{y}-01-01/{y}-12-31").items():
            o = i.properties["sat:relative_orbit"]
            n[o] = n.get(o, 0) + 1
        seen.append(n)
    return sorted(set(seen[0]) & set(seen[1]), key=lambda o: -min(seen[0][o], seen[1][o]))


def window(lat: float, lon: float, country: str, seed: int) -> str:
    part = "test" if country in TEST_COUNTRIES else "train"
    done = D / part / f"{lat:.3f}_{lon:.3f}.npz"
    if done.exists():
        return "there"
    z = np.random.default_rng(seed)
    epsg = str((32600 if lat >= 0 else 32700) + s.utm_zone(lon))
    (x,), (y,) = transform("EPSG:4326", f"EPSG:{epsg}", [lon], [lat])
    for name in manifests().get(epsg, []):
        a = tiles(name)
        key = next((k for k in a if k[0] <= x < k[0] + 12500 and k[1] - 12500 < y <= k[1]), None)
        if key:
            b = tiles(name.replace("2018_06_30", "2023_06_30"))
            break
    else:
        return "no building map"
    if key not in b:
        return "no building map"
    old, new = presence(a[key]), presence(b[key])
    label = np.full(old.shape, 255, np.uint8)
    label[(np.abs(new - old) < 0.1) | ((old > NEW) & (new > NONE))] = 0  # unchanged, including buildings that are still there
    label[(old < NONE) & (new > NEW)] = 1
    # single scattered pixels inside dense quarters are mostly noise in the building map
    n, parts, stats, _ = cv2.connectedComponentsWithStats((label == 1).astype(np.uint8), connectivity=8)
    small = stats[:, cv2.CC_STAT_AREA] < 5
    small[0] = False
    label[small[parts]] = 255
    label[np.isnan(old) | np.isnan(new)] = 255
    places = [(int(r), int(c)) for r, c in zip(z.integers(0, TILE - SIZE, 24), z.integers(0, TILE - SIZE, 24))]
    share = [(label[r:r + SIZE, c:c + SIZE] == 1).mean() for r, c in places]
    # The test takes the window as it comes, also without construction, as in the app. Training prefers construction but also needs quiet places
    quiet = part == "test" or z.random() < QUIET
    r, c = places[0] if quiet else places[int(np.argmax(share))]
    label = label[r:r + SIZE, c:c + SIZE]
    if (label != 255).mean() < 0.3:
        return "building map unclear"
    if not quiet and (label == 1).sum() < 30:
        return "no construction"
    # centre of the window, then everything is read on the app's own grid
    (clon,), (clat,) = transform(f"EPSG:{epsg}", "EPSG:4326", [key[0] + (c + SIZE / 2) * 10], [key[1] - (r + SIZE / 2) * 10])
    bbox = s.bbox_around_point(clat, clon, RADIUS)
    images = [s.load_image_for(clat, clon, year, RADIUS, "sentinel2", min_valid=0.97) for year in YEARS]
    if any(i is None or i["meta"]["valid_share"] < 0.85 for i in images):
        return "clouds"
    with rasterio.MemoryFile() as m:
        geo = rasterio.Affine(10, 0, key[0] + c * 10, 0, -10, key[1] - r * 10)
        with m.open(driver="GTiff", width=SIZE, height=SIZE, count=1, dtype="uint8", crs=f"EPSG:{epsg}", transform=geo) as d:
            d.write(np.where(label == 255, 0, label + 1).astype(np.uint8), 1)  # 0 = unknown, 1 = unchanged, 2 = new
        with m.open() as d:
            grid = s._grid(clat, clon)
            x0, y0, x1, y1 = rasterio.warp.transform_bounds("EPSG:4326", grid, *bbox, densify_pts=21)
            w = rasterio.windows.from_bounds(x0, y0, x1, y1, transform=d.transform)
            q = d.read(1, window=Window(w.col_off, w.row_off, w.width, w.height), out_shape=(SIZE, SIZE), boundless=True, fill_value=0, resampling=Resampling.nearest)
    target = np.where(q == 0, 255, q - 1).astype(np.uint8)
    sar = None
    for o in orbits(clat, clon)[:3]:
        pair = [radar(clat, clon, year, o, bbox) for year in YEARS]
        if all(p is not None for p in pair):
            sar = np.stack(pair).astype(np.float16)
            break
    bands = [np.stack([i["bands"][n] for n in ("blue", "green", "red", "nir", "swir", "swir2")]).astype(np.float16) for i in images]
    tmp = done.with_suffix(".part")
    with open(tmp, "wb") as f:
        np.savez(f, before=bands[0], after=bands[1], radar=sar if sar is not None else np.zeros((0,), np.float16), target=target, lat=clat, lon=clon, country=country,
                 dates=[i["meta"]["date"] for i in images])
    tmp.replace(done)
    return "new" if sar is not None else "new, without radar"


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 900
    minutes = float(sys.argv[2]) if len(sys.argv) > 2 else 1e9
    test_count = int(sys.argv[3]) if len(sys.argv) > 3 else 80
    for part in ("train", "test"):
        (D / part).mkdir(parents=True, exist_ok=True)
    t0, z = time.time(), np.random.default_rng(5)
    todo = cities(z)
    # three places per city: the city itself, then about 12 km to the side, where cities grow
    todo = [(la + north, lo + east, c) for north, east in ((0, 0), (0.11, 0.02), (-0.03, -0.12)) for la, lo, c in todo]
    test, train = [c for c in todo if c[2] in TEST_COUNTRIES], [c for c in todo if c[2] not in TEST_COUNTRIES]
    have = {p: len(list((D / p).glob("*.npz"))) for p in ("train", "test")}
    want = {"train": count, "test": test_count}
    print(len(train), "training places,", len(test), "test places,", sum(map(len, manifests().values())), "building maps, already there:", have, flush=True)
    stats, no = {}, 0
    with ThreadPoolExecutor(int(os.environ.get("ATOM_THREADS", 24))) as pool:
        while (train and have["train"] < want["train"]) or (test and have["test"] < want["test"]):
            # each round takes from both lists, so that the test fills up alongside, and skips a list whose quota is reached
            batch = [(c, "test") for c in test[:12]] if have["test"] < want["test"] else []
            batch += [(c, "train") for c in train[:36 - len(batch)]] if have["train"] < want["train"] else []
            test, train = test[12:] if have["test"] < want["test"] else test, train[36:] if have["train"] < want["train"] else train
            running = {pool.submit(lambda c=c, q=no + k: retry(lambda: window(*c, q), 3)): part for k, (c, part) in enumerate(batch)}
            no += len(batch)
            for f in as_completed(running):
                if f.cancelled():
                    continue
                if time.time() - t0 > minutes * 60:
                    for g in running:
                        g.cancel()
                try:
                    r = f.result()
                except Exception as e:
                    r = type(e).__name__
                    print("  ", repr(e)[:110], flush=True)
                stats[r] = stats.get(r, 0) + 1
                have[running[f]] += r.startswith("new")
            print(f"{have} after {(time.time() - t0) / 60:.0f} min", stats, flush=True)
            if time.time() - t0 > minutes * 60:
                break
    n = {p: len(list((D / p).glob("*.npz"))) for p in ("train", "test")}
    print("done", n, flush=True)
    if n["test"] < min(40, test_count) or not n["train"]:
        sys.exit("Too few windows, above all for the test. Run this script again, finished ones are kept.")
