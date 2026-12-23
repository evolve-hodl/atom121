"""Step 11: two more facts for the pages of the finds, measured on the marked pixels.

history.json   built-up land in 2000, 2005, 2010, 2015 and 2020, km², for towns, sites and coasts. Source: GLAD GLCLUC v2, University of
               Maryland, from Landsat images with 30 m (CC BY 4.0)
before.json    what the land was in 2018 where the outline comes from the register of solar parks. Source: the yearly maps of scan.py
"""
import concurrent.futures as cf
import json
import os
import sys

import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform
from rasterio.windows import Window

import base
import look
import scan

GLAD = "/vsicurl/https://storage.googleapis.com/earthenginepartners-hansen/GLCLU2000-2020/v2/{}/{}.tif"
NET = dict(base.NET, CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", GDAL_CACHEMAX=64)
STEP, SIDE, BUILT = 0.00025, 40000, 250  # degrees of a pixel, pixels of a tile, value of built-up land


def marked(i, epsg):
    """The marks as they are in the picture for the map, and their box in metres."""
    corners = json.load(open(f"pics/{i}.json"))["corners"]
    return np.array(Image.open(f"pics/{i}-mark.png")) > 0, look.box(corners, epsg)


def history(i, epsg, km2, pool, most=350):
    """The share of built-up land on up to 350 marked pixels drawn at random, times the size of the find."""
    m, (x0, y0, x1, y1) = marked(i, epsg)
    r, c = np.nonzero(m)
    if len(r) > most:
        k = np.random.default_rng(i).choice(len(r), most, replace=False)
        r, c = r[k], c[k]
    lon, lat = map(np.array, transform(epsg, 4326, x0 + (c + 0.5) * (x1 - x0) / m.shape[1], y1 - (r + 0.5) * (y1 - y0) / m.shape[0]))
    top, left = np.ceil(lat / 10).astype(int) * 10, np.floor(lon / 10).astype(int) * 10
    total = np.zeros(5)
    for t, l in set(zip(top.tolist(), left.tolist())):
        here = (top == t) & (left == l)
        row, column = (np.clip((v / STEP).astype(int), 0, SIDE - 1) for v in (t - lat[here], lon[here] - l))
        window = Window(column.min(), row.min(), np.ptp(column) + 1, np.ptp(row) + 1)
        name = f"{abs(t):02d}{'N' if t >= 0 else 'S'}_{abs(l):03d}{'E' if l >= 0 else 'W'}"

        def read(year):
            def once():
                with rasterio.Env(**NET), rasterio.open(GLAD.format(year, name)) as d:
                    return d.read(1, window=window)[row - row.min(), column - column.min()]

            return (base.again(once, times=4) == BUILT).sum()

        total += list(pool.map(read, (2000, 2005, 2010, 2015, 2020)))
    return [round(float(v), 3) for v in total / len(lat) * km2]


def before(i, epsg, lat):
    m, (x0, y0, x1, y1) = marked(i, epsg)
    tile = f"{epsg % 100:02d}{base.BANDS[min(19, int((lat + 80) // 8))]}"

    def once():
        with rasterio.Env(**NET), rasterio.open(f"{scan.URL}{tile}_{base.YEARS[0]}.tif") as d:
            with WarpedVRT(d, crs=f"EPSG:{epsg}", transform=from_bounds(x0, y0, x1, y1, m.shape[1], m.shape[0]), width=m.shape[1], height=m.shape[0], resampling=Resampling.nearest, nodata=0) as v:
                return v.read(1)

    group = scan.GROUP[base.again(once)[m]]
    share = np.bincount(group[group < 8], minlength=8) / max(1, (group < 8).sum())
    return {name: round(float(s), 3) for name, s in zip(base.CLASSES, share) if s >= 0.03}


def fill(path, A, measure, threads):
    """Measures what is not in the file yet."""
    done = json.load(open(path)) if os.path.exists(path) else {}
    A = A[~A.index.astype(str).isin(done)]
    with cf.ThreadPoolExecutor(threads) as side:
        jobs = {side.submit(measure, i, o): i for i, o in zip(A.index, A.itertuples())}
        for n, job in enumerate(cf.as_completed(jobs), 1):
            if job.exception():
                print(jobs[job], repr(job.exception())[:200], flush=True)
            else:
                done[str(jobs[job])] = job.result()
            if n % 100 == 0 or n == len(jobs):
                json.dump(done, open(path, "w"))
                print(path, n, "of", len(jobs), flush=True)


if __name__ == "__main__":
    A = pd.read_parquet(sys.argv[1] if len(sys.argv) > 1 else "finds.parquet")
    with cf.ThreadPoolExecutor(40) as pool:
        fill("history.json", A[A.kind.isin(["city", "site", "coast", "razed"])], lambda i, o: history(i, o.epsg, o.km2, pool), 10)
    fill("before.json", A[A.src == "register"], lambda i, o: before(i, o.epsg, o.lat), 16)
