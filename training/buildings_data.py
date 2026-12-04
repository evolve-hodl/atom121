"""Training data for buildings and paved areas on aerial images: NAIP images with the 1 m land cover map of the Chesapeake Conservancy.

  buildings_data.py [tiles] [minutes]     stops after that many tiles or minutes, finished ones are kept

Both come from the Planetary Computer, only small windows are read. Images and map are from 2013/14 and have 1 m resolution.
Training: Maryland and Pennsylvania. Test: Delaware, which the model never sees. Virginia is left out because the map lacks
buildings there. Windows with many buildings are drawn more often, half of the rest are anywhere.
Licences: NAIP public domain, land cover map CDLA-Permissive 1.0 (as published on LILA BC), with credit to the Chesapeake Conservancy.
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import planetary_computer
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform, transform_bounds
from rasterio.windows import Window

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from atom.sources import satellite as s  # noqa: E402

D = ROOT / "data/training/buildings"
SIZE, COARSE = 768, 16
STATES = {"md": "train", "pa": "train", "de": "test"}
# rough boxes to look for map tiles: Maryland with Delaware, Pennsylvania
BOXES = [(-77.7, 38.3, -75.05, 39.72), (-78.5, 39.73, -75.7, 41.2)]


def retry(f, n=4):
    for i in range(n):
        try:
            return f()
        except Exception:
            if i == n - 1:
                raise
            time.sleep(2 + 4 * i)


def link(item, asset: str) -> str:
    """Access links expire after about an hour, so each one is signed again right before use."""
    return planetary_computer.sign(item.assets[asset].href.split("?")[0])


def map_tiles() -> list:
    items = {}
    for box in BOXES:
        for i in retry(lambda: list(s.catalog().search(collections=["chesapeake-lc-13"], bbox=box).items())):
            items[i.id] = i
    return list(items.values())


def candidates(item, z) -> list[tuple]:
    """Corner pixels of windows in one map tile, preferably where the coarse view shows buildings."""
    with rasterio.Env(**s.GDAL_ENV), rasterio.open(link(item, "data")) as d:
        h, w = d.height // COARSE, d.width // COARSE
        a = d.read(1, out_shape=(h, w), resampling=Resampling.nearest)
    n = SIZE // COARSE
    rows = [(r, c) for r in range(0, h - n + 1, n) for c in range(0, w - n + 1, n) if (a[r:r + n, c:c + n] != 0).mean() > 0.95]
    if not rows:
        return []
    built = np.array([np.isin(a[r:r + n, c:c + n], [7, 8]).mean() for r, c in rows])
    many = z.choice(len(rows), min(6, len(rows)), replace=False, p=(built + 1e-4) ** 1.5 / ((built + 1e-4) ** 1.5).sum())
    anywhere = z.choice(len(rows), min(2, len(rows)), replace=False)
    return [(item, rows[i][0] * COARSE, rows[i][1] * COARSE) for i in dict.fromkeys([*many, *anywhere])]


def tile(job) -> str:
    item, r, c = job
    name = f"{item.id.split('_', 3)[-1]}_{r}_{c}.npz"
    found = next(iter(D.glob(f"*/{name}")), None)
    if found:
        return "there"
    with rasterio.Env(**s.GDAL_ENV), rasterio.open(link(item, "data")) as d:
        w = Window(c, r, SIZE, SIZE)
        label, geo, crs = d.read(1, window=w), d.window_transform(w), d.crs
        (lon,), (lat,) = transform(crs, "EPSG:4326", [geo.c + SIZE / 2], [geo.f - SIZE / 2])
        bbox = transform_bounds(crs, "EPSG:4326", geo.c, geo.f - SIZE, geo.c + SIZE, geo.f)
    images = [i for i in s.catalog().search(collections=["naip"], bbox=bbox, datetime="2013-01-01/2014-12-31").items() if i.id[:2] in STATES]
    if not images:
        return "no image"
    best = min(images, key=lambda i: abs((i.bbox[0] + i.bbox[2]) / 2 - lon) + abs((i.bbox[1] + i.bbox[3]) / 2 - lat))
    with rasterio.Env(**s.GDAL_ENV), rasterio.open(link(best, "image")) as d, WarpedVRT(d, crs=crs, transform=geo, width=SIZE, height=SIZE, resampling=Resampling.bilinear) as v:
        image = v.read()
    empty = (image == 0).all(0)
    if empty.mean() > 0.3:
        return "edge of image"
    label = np.where(empty, 0, label).astype(np.uint8)
    part = D / STATES[best.id[:2]]
    tmp = part / (name + ".part")
    with open(tmp, "wb") as f:
        np.savez(f, image=image, label=label, lat=lat, lon=lon, date=best.datetime.date().isoformat())
    tmp.replace(part / name)
    return "new"


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 3500
    minutes = float(sys.argv[2]) if len(sys.argv) > 2 else 1e9
    for part in ("train", "test"):
        (D / part).mkdir(parents=True, exist_ok=True)
    t0, z = time.time(), np.random.default_rng(3)
    items = map_tiles()
    z.shuffle(items)
    # Delaware is small. Spread its map tiles over the first rounds, so that there are enough test tiles even if time runs out
    inside = lambda i: -75.75 < (i.bbox[0] + i.bbox[2]) / 2 < -75.05 and 38.46 < (i.bbox[1] + i.bbox[3]) / 2 < 39.6
    delaware, other = [i for i in items if inside(i)], [i for i in items if not inside(i)]
    items = []
    while other:
        items += delaware[:4] + other[:20]
        delaware, other = delaware[4:], other[20:]
    print(len(items), "map tiles", flush=True)
    stats, done = {}, 0
    with ThreadPoolExecutor(24) as pool:
        for start in range(0, len(items), 24):
            jobs = []
            for item, seed in [(i, int(z.integers(1 << 31))) for i in items[start:start + 24]]:
                jobs.append(pool.submit(lambda i=item, q=seed: retry(lambda: candidates(i, np.random.default_rng(q)))))
            windows = []
            for f in jobs:
                try:
                    windows += f.result()
                except Exception as e:
                    stats["map error"] = stats.get("map error", 0) + 1
                    print("map", repr(e)[:90], flush=True)
            running = [pool.submit(lambda j=j: retry(lambda: tile(j))) for j in windows[:max(count - done, 0)]]
            for f in as_completed(running):
                if f.cancelled():
                    continue
                if time.time() - t0 > minutes * 60:  # what is already running may finish
                    for g in running:
                        g.cancel()
                try:
                    r = f.result()
                except Exception as e:
                    r = "error"
                    print("tile", repr(e)[:90], flush=True)
                stats[r] = stats.get(r, 0) + 1
                done += r in ("new", "there")
            print(f"{done} tiles after {(time.time() - t0) / 60:.0f} min", stats, flush=True)
            if done >= count or time.time() - t0 > minutes * 60:
                break
    n = {p: len(list((D / p).glob("*.npz"))) for p in ("train", "test")}
    print("done", n, flush=True)
    if n["train"] < min(count, 400) * 0.5 or not n["test"]:
        sys.exit("Too few tiles. Run this script again, finished ones are kept.")
