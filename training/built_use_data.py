"""Training data for residential and commercial areas: Sentinel-2 images with the EU's map of building use in 2018.

  built_use_data.py [windows per region] [minutes]     stops after that time, finished windows are kept

The map (GHSL BUILT-C MSZ, 10 m, CC BY 4.0) marks open areas, residential and non-residential buildings inside settlements. The EU derived
it from images, so it is an estimate itself. Stored labels: 0 = no buildings, 1 = residential, 2 = non-residential, 255 = unknown.
(The simpler FUN map does not work here: its class 1 also covers fields and forest.) Each region is a square of 1,000 km. Two regions on other continents are only used for the test.
Windows near the app's own locations are left out, so that the app can be checked there independently.
"""
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.warp import transform

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from atom import watchlist  # noqa: E402
from atom.development import test_locations  # noqa: E402
from atom.sources import ghsl, satellite as s  # noqa: E402

D = ROOT / "data/training/built_use"
NAME = "GHS_BUILT_C_MSZ_E2018_GLOBE_R2023A_54009_10"
TO = np.full(256, 255, np.uint8)
TO[[0, 1, 2, 3, 4, 5]] = 0  # outside settlements, open areas with little to much vegetation, water, roads
TO[11:16], TO[21:26] = 1, 2  # buildings in five height classes
# a place inside each region, only to find the right square
REGIONS = {"train": [("Germany", 50.1, 8.7), ("Texas", 32.8, -96.8), ("Poland", 52.2, 21.0), ("East China", 31.3, 120.6), ("Mexico", 20.6, -100.4), ("India, north", 28.5, 77.2), ("US Midwest", 41.8, -87.9), ("Brazil", -23.5, -46.8)],
           "test": [("Spain", 40.4, -3.7), ("Vietnam and Thailand", 13.7, 100.7)]}
SIZE, RADIUS, COARSE = 512, 2.56, 32


def retry(f, n=4):
    for i in range(n):
        try:
            return f()
        except Exception:
            if i == n - 1:
                raise
            time.sleep(3 + 5 * i)


def region_map(lat: float, lon: float) -> Path:
    """Download the map of one region. The EU server is slow, so continue after interruptions."""
    f = f"{NAME}_V1_0_{ghsl.tile(lat, lon)}"
    tif, z = D / f"{f}.tif", D / f"{f}.part"
    if tif.exists():
        return tif
    url = f"{ghsl.BASE}GHS_BUILT_C_GLOBE_R2023A/{NAME}/V1-0/tiles/{f}.zip"
    for attempt in range(30):
        have = z.stat().st_size if z.exists() else 0
        try:
            with requests.get(url, stream=True, timeout=(10, 90), headers={"Range": f"bytes={have}-"} if have else {}) as r:
                if r.status_code != 416:
                    r.raise_for_status()
                    with open(z, "ab" if r.status_code == 206 else "wb") as out:
                        for b in r.iter_content(1 << 20):
                            out.write(b)
            break
        except requests.RequestException as e:
            print(f.split("_")[-2:], f"{have >> 20} MB", type(e).__name__, flush=True)
            time.sleep(10)
    with zipfile.ZipFile(z) as a, a.open(f"{f}.tif") as src, open(tif.with_suffix(".tmp"), "wb") as out:
        while b := src.read(1 << 22):
            out.write(b)
    tif.with_suffix(".tmp").replace(tif)
    z.unlink()
    return tif


def windows(tif: Path, count: int, z) -> list[tuple[float, float]]:
    """Centres of windows with buildings. Those with many commercial buildings are drawn more often."""
    with rasterio.open(tif) as d:
        a = TO[d.read(1, out_shape=(d.height // COARSE, d.width // COARSE), resampling=Resampling.nearest)]
        geo, crs = d.transform, d.crs
    n = SIZE // COARSE
    h, w = a.shape[0] // n, a.shape[1] // n
    b = a[:h * n, :w * n].reshape(h, n, w, n).swapaxes(1, 2).reshape(h, w, n * n)
    living, work = (b == 1).mean(-1), (b == 2).mean(-1)
    ok = np.argwhere((living + work > 0.04) & ((b != 255).mean(-1) > 0.95))
    if not len(ok):
        return []
    p = 0.05 + work[tuple(ok.T)]
    pick = ok[z.choice(len(ok), min(count * 2, len(ok)), replace=False, p=p / p.sum())]
    xs, ys = geo.c + (pick[:, 1] + 0.5) * n * COARSE * geo.a, geo.f + (pick[:, 0] + 0.5) * n * COARSE * geo.e
    lons, lats = transform(crs, "EPSG:4326", xs.tolist(), ys.tolist())
    own = [(o["lat"], o["lon"]) for o in watchlist.load_places() + test_locations()]
    far = [(la, lo) for la, lo in zip(lats, lons) if min(111 * np.hypot(la - a, (lo - b) * np.cos(np.radians(la))) for a, b in own) > 12]
    return far[:count]


def window(part: str, tif: Path, lat: float, lon: float) -> str:
    path = D / part / f"{lat:.4f}_{lon:.4f}.npz"
    if path.exists():
        return "there"
    image = None
    for year in (2018, 2019):
        image = s.load_image_for(lat, lon, year, RADIUS, "sentinel2", min_valid=0.97)
        if image and image["meta"]["valid_share"] > 0.9:
            break
    if not image or image["meta"]["valid_share"] <= 0.9:
        return "clouds"
    label = TO[s._read_window_area(str(tif), s.bbox_around_point(lat, lon, RADIUS), (SIZE, SIZE), Resampling.nearest)]
    bands = np.stack([image["bands"][b] for b in ("blue", "green", "red", "nir", "swir", "swir2")]).astype(np.float16)
    tmp = path.with_suffix(".part")
    with open(tmp, "wb") as f:
        np.savez(f, image=bands, label=label, lat=lat, lon=lon, date=image["meta"]["date"])
    tmp.replace(path)
    return "new"


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 220
    minutes = float(sys.argv[2]) if len(sys.argv) > 2 else 1e9
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else 99  # only the first regions of each part, for a quick test
    for part in REGIONS:
        (D / part).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    # test regions second and third, so that they are there even if time runs out
    todo = [("train", r) for r in REGIONS["train"][:limit]]
    todo[1:1] = [("test", r) for r in REGIONS["test"][:limit]]
    with ThreadPoolExecutor(2) as loader, ThreadPoolExecutor(16) as pool:
        maps = [(part, name, loader.submit(region_map, lat, lon)) for part, (name, lat, lon) in todo]
        for k, (part, name, f) in enumerate(maps):
            if time.time() - t0 > minutes * 60:
                for *_, g in maps[k:]:
                    g.cancel()
                break
            try:
                tif = f.result()
            except Exception as e:
                print(name, "map missing:", repr(e)[:100], flush=True)
                continue
            stats = {}
            jobs = [pool.submit(lambda a=la, b=lo: retry(lambda: window(part, tif, a, b))) for la, lo in windows(tif, count, np.random.default_rng(k))]
            for g in as_completed(jobs):
                if g.cancelled():
                    continue
                if time.time() - t0 > minutes * 60:
                    for q in jobs:
                        q.cancel()
                try:
                    r = g.result()
                except Exception as e:
                    r = type(e).__name__
                stats[r] = stats.get(r, 0) + 1
            print(f"{part} {name}: {stats} after {(time.time() - t0) / 60:.0f} min", flush=True)
    n = {p: len(list((D / p).glob("*.npz"))) for p in REGIONS}
    print("done", n, flush=True)
    if not n["train"] or not n["test"]:
        sys.exit("Too few windows. Run this script again, finished ones are kept.")
