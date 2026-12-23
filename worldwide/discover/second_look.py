"""Step 6: a second look with data that knows nothing of the first. Did the marked land change more than the land around it?

Source: AlphaEarth Foundations satellite embeddings, Google and Google DeepMind (CC BY 4.0). They describe every place in every year
with 64 numbers that form a direction. The further the directions of 2018 and 2025 lie apart, the more a place has changed.
Reduced copies with pixels of 160 m are compared, 320 m for areas of 8 km² and more.

Writes look.parquet: d_in and d_out, the change on the marked land and around it (0 = none, medians), above, the share of the marked
pixels that changed more than 90 % of the surroundings, and now, the direction of the marked land in 2025.
"""
import collections
import concurrent.futures as cf
import os
import sys
import threading

import numpy as np
import pandas as pd
import rasterio
import shapely
from rasterio.features import rasterize
from rasterio.transform import from_origin

import base
import scan

URL = "/vsicurl/https://s3.us-west-2.amazonaws.com/us-west-2.opendata.source.coop/"
LEVEL = {160: 3, 320: 4}  # size of a pixel in metres -> reduced copy in the file
NONE = -128
Area = collections.namedtuple("Area", "id tile epsg fam km2 x0 y0 x1 y1 wkb")


class Embeddings:
    """Whole files, the last few stay in memory. When several threads want the same file, it is read once."""

    def __init__(self, keep=48):
        index = pd.read_parquet("sources/embeddings.parquet")
        self.index = dict(list(index.groupby(["utm_zone", "year"])))
        self.files, self.keep, self.lock = collections.OrderedDict(), keep, threading.Lock()

    def file(self, path, level):
        def read():
            with rasterio.Env(**base.NET), rasterio.open(URL + path, overview_level=level) as d:
                a = d.read()
                return a[:, ::-1] if d.transform.e > 0 else a  # some files run from south to north

        with self.lock:
            job = self.files.get((path, level))
            if new := job is None:
                job = self.files[path, level] = cf.Future()
            self.files.move_to_end((path, level))
            while len(self.files) > self.keep:
                self.files.popitem(last=False)
        if new:
            try:
                job.set_result(base.again(read, times=6))
            except Exception as e:
                job.set_exception(e)
        return job.result()

    def box(self, zone, year, x0, y0, x1, y1, metres):
        """64 x h x w unit vectors, north up, NaN where there is nothing."""
        h, w = (y1 - y0) // metres, (x1 - x0) // metres
        out = np.full((64, h, w), NONE, np.int8)
        if (zone, year) in self.index:
            g = self.index[zone, year]
            for f in g[(g.utm_west < x1) & (g.utm_east > x0) & (g.utm_south < y1) & (g.utm_north > y0)].itertuples():
                a = self.file(f.path, LEVEL[metres])
                r, c = round((f.utm_north - y1) / metres), round((x0 - f.utm_west) / metres)  # corner of the box inside the file
                r0, r1, c0, c1 = max(0, r), min(a.shape[1], r + h), max(0, c), min(a.shape[2], c + w)
                if r1 > r0 and c1 > c0:
                    piece, place = a[:, r0:r1, c0:c1], out[:, r0 - r:r1 - r, c0 - c:c1 - c]
                    there = (piece != NONE).any(0)
                    place[:, there] = piece[:, there]
        v = (out.astype(np.float32) / 127.5) ** 2 * np.sign(out)  # as the publisher describes it
        v /= np.maximum(np.sqrt((v ** 2).sum(0, keepdims=True)), 1e-6)
        v[:, (out == NONE).any(0)] = np.nan
        return v


def compare(o, embeddings, pool):
    metres, least, most = (320, 4000, 20000) if o.km2 >= 8 else (160, 3000, 9000)
    half = min(most, max(least, 0.75 * max(o.x1 - o.x0, o.y1 - o.y0)))
    x, y = (o.x0 + o.x1) / 2, (o.y0 + o.y1) / 2
    box = x0, y0, x1, y1 = [round(v / 1280) * 1280 for v in (x - half, y - half, x + half, y + half)]
    h, w, k = (y1 - y0) // metres, (x1 - x0) // metres, metres // 40
    if o.wkb is None:
        marked, _, maps = scan.event(o.tile, o.fam, *box, pool)
        land = maps[0] > 0
    else:  # solar parks bring their own shape
        marked = rasterize([shapely.from_wkb(o.wkb)], out_shape=(h * k, w * k), transform=from_origin(x0, y1, 40, 40), dtype="uint8")
        land = np.ones_like(marked)
    marked, land = (a.reshape(h, k, w, k).mean((1, 3)) for a in (marked, land))
    zone = f"{o.epsg % 100:02d}{'N' if o.epsg < 32700 else 'S'}"
    before, now = (embeddings.box(zone, year, *box, metres) for year in (base.YEARS[0], base.YEARS[-1]))
    change = 1 - (before * now).sum(0)
    valid = np.isfinite(change) & (land > 0.99)
    # only this area, not others of its kind nearby
    north, east = y1 - (np.arange(h) + 0.5) * metres, x0 + (np.arange(w) + 0.5) * metres
    own = ((north >= o.y0 - metres) & (north <= o.y1 + metres))[:, None] & ((east >= o.x0 - metres) & (east <= o.x1 + metres))
    for share in (0.6, 0.35, 0.2):  # small and ragged areas hardly fill a pixel
        inside = valid & own & (marked >= share)
        if inside.sum() >= 8:
            break
    around = valid & (marked <= 0.03)
    if inside.sum() < 3 or around.sum() < 20:
        return dict(id=o.id)
    a, b = change[inside], change[around]
    v = now[:, inside].mean(1)
    return dict(id=o.id, d_in=float(np.median(a)), d_out=float(np.median(b)), above=float((a > np.quantile(b, 0.9)).mean()),
                now=np.round(127 * v / np.linalg.norm(v)).astype(np.int8).tobytes())


def work(areas):
    embeddings = Embeddings()
    with cf.ThreadPoolExecutor(32) as pool, cf.ThreadPoolExecutor(10) as side:
        return list(side.map(lambda a: compare(Area(*a), embeddings, pool), areas))


def todo():
    """All chosen areas and the solar parks, whose numbers start at 10,000,000. Neighbours come one after the other: they need the same files."""
    A = pd.concat([pd.read_parquet("chosen.parquet").assign(wkb=None), pd.read_parquet("solar.parquet").pipe(lambda s: s.set_index(s.index + 10_000_000))])
    A["id"] = A.index
    return A.sort_values(["epsg", "y0", "x0"], key=lambda c: c if c.name == "epsg" else c // {"y0": 164000, "x0": 82000}[c.name], kind="stable")


if __name__ == "__main__":
    A = todo()
    done = [pd.read_parquet("look.parquet")] if os.path.exists("look.parquet") else []
    if done:
        A = A[~A.id.isin(done[0].id)]
    rows = [tuple(r) for r in A[list(Area._fields)].itertuples(index=False)]
    parts = [rows[i:i + 60] for i in range(0, len(rows), 60)]
    print(len(rows), "areas to look at", flush=True)
    for n, found in enumerate(base.in_processes(work, parts, int(sys.argv[1]) if len(sys.argv) > 1 else 3), 1):
        done.append(pd.DataFrame(found))
        if n % 5 == 0 or n == len(parts):
            base.write_parquet(pd.concat(done, ignore_index=True), "look.parquet")
            print(n, "of", len(parts), flush=True)
