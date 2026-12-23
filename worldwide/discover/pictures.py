"""Step 9: three pictures of each find: 2018, 2025, and the marked pixels for the map.

pictures.py                               all of finds.parquet
pictures.py candidates.parquet 1-800      only these positions of a list
pictures.py marks                         without the two photos

A number on its own says how many processes run side by side (3). Goes on where it stopped. pics/<number>.json says what was made: corners
of the marks and of the photos, dates, share of clouds.
"""
import collections
import concurrent.futures as cf
import io
import json
import math
import os
import sys

import cv2
import numpy as np
import pandas as pd
import rasterio
import shapely
from PIL import Image
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform, transform_bounds, transform_geom

import base
import scan
import sentinel

W, H = 396, 264
PIXELS = 640  # longest side of the picture with the marks
# three steps of time: 2019 and 2020, 2021 and 2022, 2023 to 2025. Something came (magenta) or went (blue), as in web/style.css
MORE, LESS = ("#f6b3d0", "#e8559a", "#c9186b"), ("#a5d5e8", "#3da6cd", "#0087b8")
GOES = ("trees", "waterloss", "builtloss")
Find = collections.namedtuple("Find", "id tile epsg fam km2 lat lon x0 y0 x1 y1 w s e n wkb more_tiles")


def png(step, less):
    """step: 0 nothing, 1 to 3 step of time."""
    image = Image.fromarray(step.astype(np.uint8), "P")
    colours = [0, 0, 0] + [int(c[k:k + 2], 16) for c in (LESS if less else MORE) for k in (1, 3, 5)]
    image.putpalette(colours + [0] * (768 - len(colours)))
    out = io.BytesIO()
    image.save(out, "PNG", transparency=0, optimize=True)
    return out.getvalue()


def corners(epsg, x0, y0, x1, y1):
    """Longitude and latitude, clockwise from the upper left."""
    lon, lat = transform(epsg, 4326, [x0, x1, x1, x0], [y1, y1, y0, y0])
    return [[round(a, 5), round(b, 5)] for a, b in zip(lon, lat)]


def changed(o, x0, y0, x1, y1, pool):
    """Marked pixels and year of the change. Finds at the edge of a zone have pieces in the tiles of the next one."""
    if not o.more_tiles:
        return scan.event(o.tile, o.fam, x0, y0, x1, y1, pool)[:2]
    w, h = (x1 - x0) // 40, (y1 - y0) // 40

    def read(year):
        out = np.zeros((h, w), np.uint8)
        for name in [o.tile, *o.more_tiles]:
            def once():
                with rasterio.Env(**base.NET), rasterio.open(f"{scan.URL}{name}_{year}.tif") as d:
                    with WarpedVRT(d, crs=f"EPSG:{o.epsg}", transform=from_origin(x0, y1, 40, 40), width=w, height=h, resampling=Resampling.nearest, nodata=0) as v:
                        return v.read(1)

            a = base.again(once)
            out = np.where(out > 0, out, a)
        return out

    return scan.of_family(np.stack(list(pool.map(read, base.YEARS))), o.fam)


def fields(o):
    """Solar fields since 2019 inside the box, in the zone of the find, with their years."""
    shapes, tree, years = SOLAR
    i = tree.query(shapely.box(o.w, o.s, o.e, o.n), predicate="intersects")
    i = i[years[i] >= 2019]
    return [transform_geom(4326, o.epsg, shapely.geometry.mapping(shapes[k])) for k in i], years[i]


def marks(o, pool):
    """Step of time for each pixel of 40 m, or of a multiple of it for large finds, and the box in metres."""
    x0, x1 = (int(v / 200) * 200 for v in (o.x0 - 400, o.x1 + 400))
    y0, y1 = (int(v / 200) * 200 for v in (o.y0 - 400, o.y1 + 400))
    if o.wkb is None:
        marked, year = changed(o, x0, y0, x1, y1, pool)
        marked = marked > 0
        h, w = marked.shape[0] // 5, marked.shape[1] // 5  # blocks of 200 m: single pixels and tiny pieces are left out
        dense = (marked[:h * 5, :w * 5].reshape(h, 5, w, 5).sum((1, 3)) >= 9).astype(np.uint8)
        label = cv2.connectedComponents(cv2.dilate(dense, np.ones((3, 3), np.uint8)), connectivity=8)[1]
        size = np.bincount(label.ravel())
        size[0] = 0
        keep = np.zeros_like(marked)
        keep[:h * 5, :w * 5] = np.kron((size >= max(12, 0.02 * size.max()))[label], np.ones((5, 5), bool))
        step = np.where(year <= 2, 1, np.where(year <= 4, 2, 3)) * (marked & keep)
    else:
        shapes, years = fields(o)
        rows = sorted(zip(shapes, years), key=lambda p: p[1])
        step = rasterize([(p, 1 if y <= 2020 else 2 if y <= 2022 else 3) for p, y in rows], out_shape=((y1 - y0) // 40, (x1 - x0) // 40),
                         transform=from_origin(x0, y1, 40, 40), dtype="uint8", all_touched=True)
    k = max(1, math.ceil(max(step.shape) / PIXELS))
    if k > 1:
        h, w = step.shape[0] // k, step.shape[1] // k
        s = step[:h * k, :w * k].reshape(h, k, w, k).transpose(0, 2, 1, 3).reshape(h, w, k * k)
        share = np.stack([(s == v).mean(2) for v in (1, 2, 3)])
        step = np.where(share.sum(0) >= 0.4, share.argmax(0) + 1, 0)
        x1, y0 = x0 + w * k * 40, y1 - h * k * 40
    return step.astype(np.uint8), (x0, y0, x1, y1)


def frame(o, marked=None, most=40000, least=1400, w=W, h=H):
    """Box of the photos in metres: the find with some space around it, of very large ones the part with the most changed land.
    marked: the marks and their box."""
    x, y = (o.x0 + o.x1) / 2, (o.y0 + o.y1) / 2
    hx = min(most, max(least, 0.62 * max(o.x1 - o.x0, (o.y1 - o.y0) * w / h)))
    hy = hx * h / w
    if marked is not None and (o.x1 - o.x0 > 2.05 * hx or o.y1 - o.y0 > 2.05 * hy):
        step, (x0, y0, x1, y1) = marked
        n = max(1, max(step.shape) // 160)
        rows, columns = step.shape[0] // n, step.shape[1] // n
        q = (step[:rows * n, :columns * n] > 0).reshape(rows, n, columns, n).mean((1, 3)).astype(np.float32)
        sx, sy = (x1 - x0) / step.shape[1] * n, (y1 - y0) / step.shape[0] * n
        size = min(max(1, round(2 * hx / sx)), 2 * columns - 1), min(max(1, round(2 * hy / sy)), 2 * rows - 1)
        s = cv2.boxFilter(q, -1, size, normalize=False, borderType=cv2.BORDER_CONSTANT)
        i, j = np.unravel_index(s.argmax(), s.shape)
        x, y = x0 + (j + 0.5) * sx, y1 - (i + 0.5) * sy
    return x - hx, y - hy, x + hx, y + hy


def by_hand(o):
    """Other years or another part of the find, where the first pictures showed clouds or little of the change (frames.csv). Year 0
    where none was good enough."""
    q = FRAMES[(np.hypot(FRAMES.lat - o.lat, FRAMES.lon - o.lon) < 0.003) & (FRAMES.fam == o.fam)]
    return (q.dx.iloc[0], q.dy.iloc[0], (int(q.first_year.iloc[0]), int(q.last_year.iloc[0]))) if len(q) else (0, 0, (base.FIRST, base.LAST))


def make(o, photos):
    b = transform_bounds(4326, o.epsg, o.w, o.s, o.e, o.n)  # pieces in other tiles lie outside of the box in metres
    o = o._replace(x0=min(o.x0, b[0]), y0=min(o.y0, b[1]), x1=max(o.x1, b[2]), y1=max(o.y1, b[3]))
    step, box = marks(o, POOL)
    open(f"pics/{o.id}-mark.png", "wb").write(png(step, o.fam in GOES))
    r = dict(corners=corners(o.epsg, *box))
    dx, dy, years = by_hand(o)
    if photos and years[0]:
        x0, y0, x1, y1 = frame(o, (step, box))
        dx, dy = dx * (x1 - x0), dy * (y1 - y0)
        f = x0 + dx, y0 + dy, x1 + dx, y1 + dy
        r.update(frame=corners(o.epsg, *f), wide_km=round((x1 - x0) / 1000, 1))
        for (image, date, bad), year in zip(sentinel.pair(f, o.epsg, W, H, years) or [], (base.FIRST, base.LAST)):
            Image.fromarray(image).save(f"pics/{o.id}-{year}.webp", quality=88)
            r[f"date{year}"], r[f"bad{year}"] = date, round(bad, 3)
    json.dump(r, open(f"pics/{o.id}.json", "w"))
    return r


def start():
    global POOL, SOLAR, FRAMES
    POOL = cf.ThreadPoolExecutor(24)
    G = pd.read_parquet("solar_shapes.parquet")
    shapes = shapely.from_wkb(G.wkb.values)
    SOLAR = shapes, shapely.STRtree(shapes), G.year.values
    FRAMES = pd.read_csv(base.HERE / "frames.csv")


def work(part):
    photos, rows = part
    if "POOL" not in globals():
        start()
    with cf.ThreadPoolExecutor(6) as side:
        return [f"{r[0]}: {e}" for r, e in zip(rows, side.map(lambda r: attempt(Find(*r), photos), rows)) if e]


def attempt(o, photos):
    try:
        make(o, photos)
    except Exception as e:
        return repr(e)[:200]


def rows(A):
    """The finds as plain rows, with the other tiles that hold pieces of them."""
    P = pd.read_parquet("parts.parquet", columns=["grp", "tile"]).groupby("grp").tile.unique().map(list).to_dict()
    A["id"] = A.index
    A["wkb"] = A.wkb.where(A.wkb.notna(), None)
    joined = A.joined if "joined" in A else pd.Series(None, index=A.index, dtype=object)
    pieces = [json.loads(j) if isinstance(j, str) else [i] for i, j in joined.items()]
    A["more_tiles"] = [sorted({t for i in p for t in P.get(i, [])} - {tile}) for p, tile in zip(pieces, A.tile)]
    return [tuple(r) for r in A[list(Find._fields)].itertuples(index=False)]


if __name__ == "__main__":
    args = sys.argv[1:]
    A = pd.read_parquet(next((a for a in args if a.endswith(".parquet")), "finds.parquet"))
    for a in args:
        if "-" in a:
            A = A[A.pos.between(*map(int, a.split("-")))]
    todo = rows(A[[not os.path.exists(f"pics/{i}.json") for i in A.index]].copy())
    parts = [("marks" not in args, todo[i:i + 12]) for i in range(0, len(todo), 12)]
    print(len(todo), "to do", flush=True)
    for n, errors in enumerate(base.in_processes(work, parts, next((int(a) for a in args if a.isdigit()), 3), tasks=6), 1):
        print(n, "of", len(parts), *errors, flush=True)
