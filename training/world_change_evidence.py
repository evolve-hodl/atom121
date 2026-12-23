"""Independent evidence for the training windows of world_change_data.py: did AlphaEarth see a change, and did the nights get brighter?

  world_change_evidence.py names out.npz      names: a folder with the windows, or a text file with one window per line ("lat_lon.npz",
                                              optionally followed by the two years to compare, otherwise 2018 and 2023, and by a
                                              third one if the night light has to end in another year than the embeddings)

Why: the answers of the training come from two yearly land cover maps that make mistakes of their own. At the 116 places checked by eye only 46 % of
the pixels called newly developed really were new. Where the satellite embeddings of AlphaEarth (atom/second_opinion.py) did not change, the answer
becomes "unknown" (world_change_layers.py): 73 % are right then, and 87 % of the right pixels stay.

Needs no graphics card, but a fast connection: about 60 MB per window, because the embeddings are stored in large blocks. Every block is read only
once for all windows. Stops and goes on: finished windows are kept in out.npz.

out.npz: names, lat, lon, years (one row per window)
  change         64 x 64 pixels of 40 m over the window: 1 - cosine between the embeddings of the two years, x 200 as uint8, 255 = unknown
  night          2 x 13 x 13 pixels of 15 arc seconds around the window: median of the months of both years (VIIRS, World Bank Light Every Night,
                 CC BY 4.0)
  night_centre   row and column of the window's centre in these 13 x 13 pixels
"""
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import transform, transform_bounds
from rasterio.windows import Window

W = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(W))
from atom import second_opinion as so  # noqa: E402
from atom.sources import satellite  # noqa: E402

YEARS, RADIUS, N = (2018, 2023), 1.28, 64
NIGHT = "https://globalnightlight.s3.amazonaws.com/"
BLOCK = 1024
CONNECTIONS = 128
ENV = {**so.ENV, "GDAL_CACHEMAX": 64, "VSI_CACHE": "FALSE"}  # every block is needed only once, so nothing has to stay in memory


def places(source: str) -> list[tuple[str, float, float, tuple[int, ...]]]:
    p = Path(source)
    lines = sorted(f.name for f in p.glob("*.npz")) if p.is_dir() else [v for v in p.read_text().splitlines() if v.strip()]
    out = []
    for name, *years in map(str.split, lines):
        lat, lon = map(float, name.removesuffix(".npz").split("_"))
        out.append((name, lat, lon, tuple(map(int, years)) or YEARS))
    return out


def pixel_centres(lat, lon):
    """x and y of the N x N pixels of the window on its map grid."""
    x0, y0, x1, y1 = transform_bounds("EPSG:4326", satellite._grid(lat, lon), *satellite.bbox_around_point(lat, lon, RADIUS), densify_pts=21)
    k = (np.arange(N) + 0.5) / N
    return (v.ravel() for v in np.meshgrid(x0 + k * (x1 - x0), y1 - k * (y1 - y0)))


def files_to_read(todo: dict) -> dict:
    """path -> [(number of the window, 0 or 1 for the year, rank of the file for this window)]"""
    out = {}
    for w, (_, lat, lon, years) in todo.items():
        for side, year in enumerate(years[:2]):
            for rank, path in enumerate(so.files(lat, lon, RADIUS, year)):
                out.setdefault(path, []).append((w, side, rank))
    return out


def blocks_to_read(path, jobs, todo) -> dict:
    """(row, column) of the block -> [(job, pixels of the window, their rows and columns in the block)]. The file may lie in another map zone."""
    with rasterio.Env(**ENV), rasterio.open(f"/vsicurl/{so.SOURCE}{path}", overview_level=so.OVERVIEW) as s:
        inverse, crs, h, w = ~s.transform, s.crs, s.height, s.width
    out = {}
    for job in jobs:
        _, lat, lon, _ = todo[job[0]]
        x, y = pixel_centres(lat, lon)
        if crs != satellite._grid(lat, lon):
            x, y = map(np.array, transform(satellite._grid(lat, lon), crs, x, y))
        c, r = np.floor(inverse.a * x + inverse.c).astype(int), np.floor(inverse.e * y + inverse.f).astype(int)
        inside = np.flatnonzero((r >= 0) & (r < h) & (c >= 0) & (c < w))
        for i, j in np.unique(np.stack([r[inside], c[inside]]) // BLOCK, axis=1).T:
            k = inside[(r[inside] // BLOCK == i) & (c[inside] // BLOCK == j)]
            out.setdefault((int(i), int(j)), []).append((job, k, r[k] % BLOCK, c[k] % BLOCK))
    return out


def read_file(path, jobs, todo, connections) -> dict:
    """job -> the 64 stored numbers of the window's pixels, NONE where this file has nothing."""
    blocks = blocks_to_read(path, jobs, todo)
    out = {job: np.full((64, N * N), so.NONE, np.int8) for parts in blocks.values() for job, *_ in parts}

    def layers(k):  # layers k to k + 7, one connection each because they are stored one after the other
        for attempt in range(6):
            try:
                with rasterio.Env(**ENV), rasterio.open(f"/vsicurl/{so.SOURCE}{path}", overview_level=so.OVERVIEW) as s:
                    for (i, j), parts in blocks.items():
                        part = Window(j * BLOCK, i * BLOCK, min(BLOCK, s.width - j * BLOCK), min(BLOCK, s.height - i * BLOCK))
                        v = s.read(list(range(k + 1, k + 9)), window=part)
                        for job, pixels, r, c in parts:
                            out[job][k:k + 8, pixels] = v[:, r, c]
                return
            except rasterio.errors.RasterioIOError:
                if attempt == 5:
                    raise
                time.sleep(1 + 2 * attempt)
    if blocks:
        list(connections.map(layers, range(0, 64, 8)))
    return out


def join(parts: list[np.ndarray]) -> np.ndarray:
    """Pieces of one window and year from several files -> unit vectors. Where files overlap, the first one counts."""
    out = np.full((64, N * N), so.NONE, np.int8)
    for a in parts:
        gaps = (out == so.NONE).any(0) & (a != so.NONE).all(0)
        out[:, gaps] = a[:, gaps]
    return so.unit_vectors(out)


def night(todo) -> tuple[np.ndarray, np.ndarray]:
    """Median night light of the twelve months of both years around every window, and where the window's centre lies in it."""
    def month(year, m):
        text = urllib.request.urlopen(f"{NIGHT}?list-type=2&prefix=composites/npp_{year}{m:02d}", timeout=60).read().decode()
        return next((k for k in re.findall("<Key>([^<]*)", text) if "slcorr" in k and k.endswith("avg_rade9.tif")), None)
    out, centre = np.full((len(todo), 2, 12, 13, 13), np.nan, np.float32), np.zeros((len(todo), 2), np.float32)
    members = {}
    for i, p in enumerate(todo):
        for side, year in enumerate((p[3][0], p[3][-1])):
            members.setdefault(year, []).append((i, side))

    def read(job):
        year, m, part = job
        path = month(year, m)
        if path is None:  # a few months are missing in the archive, for example August 2021
            return
        with rasterio.Env(**ENV), rasterio.open("/vsicurl/" + NIGHT + path) as s:
            for i, side in part:
                c, r = ~s.transform * (todo[i][2], todo[i][1])
                centre[i] = r % 1 + 5.5, c % 1 + 5.5
                for _ in range(4):
                    try:
                        out[i, side, m - 1] = s.read(1, window=((int(r) - 6, int(r) + 7), (int(c) - 6, int(c) + 7)), boundless=True, fill_value=np.nan)
                        break
                    except rasterio.errors.RasterioIOError:
                        time.sleep(1)
    with ThreadPoolExecutor(48) as pool:
        list(pool.map(read, [(y, m, v[k::4]) for y, v in members.items() for m in range(1, 13) for k in range(4)]))
    return np.nanmedian(out, 2), centre


def main():
    todo, target = places(sys.argv[1]), Path(sys.argv[2])
    change = np.full((len(todo), N, N), 255, np.uint8)
    lights = centre = None
    if target.exists():  # goes on where it stopped
        with np.load(target) as d:
            row = {str(n): k for k, n in enumerate(d["names"])}
            if all(p[0] in row for p in todo):
                k = [row[p[0]] for p in todo]
                change, lights, centre = d["change"][k], d["night"][k], d["night_centre"][k]
    if lights is None:
        lights, centre = night(todo)
    left = {i: p for i, p in enumerate(todo) if (change[i] == 255).all()}
    jobs = files_to_read(left)
    print(f"{len(todo)} windows, {len(left)} still to do, {len(jobs)} files", flush=True)

    def save():
        part = target.with_suffix(".part.npz")
        np.savez_compressed(part, names=[p[0] for p in todo], lat=[p[1] for p in todo], lon=[p[2] for p in todo], years=[p[3][:2] for p in todo], change=change, night=lights, night_centre=centre)
        part.replace(target)
    missing = {}  # files that a window still waits for
    for v in jobs.values():
        for w in {j[0] for j in v}:
            missing[w] = missing.get(w, 0) + 1
    t0, pieces = time.time(), {}
    with ThreadPoolExecutor(CONNECTIONS) as connections, ThreadPoolExecutor(CONNECTIONS // 8) as pool:
        running = {pool.submit(read_file, path, v, left, connections): path for path, v in jobs.items()}
        for i, f in enumerate(as_completed(running), 1):
            try:
                pieces |= f.result()
            except Exception as e:  # its windows stay open, the next start tries again
                print("failed:", running[f], repr(e)[:200], flush=True)
                continue
            for w in {j[0] for j in jobs[running[f]]}:
                missing[w] -= 1
                if missing[w] == 0:
                    a, b = (join([pieces.pop(k) for k in sorted(k for k in pieces if k[:2] == (w, side))]) for side in (0, 1))
                    c = 1 - (a * b).sum(0)
                    change[w] = np.where(np.isfinite(c), np.clip(np.round(c * 200), 0, 254), 255).reshape(N, N)
            if i % 100 == 0 or i == len(jobs):
                save()
                print(f"{i}/{len(jobs)} files, {(time.time() - t0) / 60:.0f} min, {(change != 255).any((1, 2)).sum()} windows ready", flush=True)
    save()


if __name__ == "__main__":
    main()
