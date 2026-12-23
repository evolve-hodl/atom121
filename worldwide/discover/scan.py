"""Step 2: one pass over the yearly maps of all land. Which pixels changed for good, and when?

Source: Impact Observatory annual land cover, 10 m, 2018 to 2025 (CC BY 4.0). The files carry a reduced copy with 40 m
pixels (every fourth pixel in both directions, unchanged), which is read here: about 87 billion points on land per year.

A change counts only if it lasted: the first class is gone or the last class is there from one year on until 2025, with at
most one year out of line. Single wrong years, clouds and seasons drop out this way. For every tile this writes
  cells    per square of 5 km: land cover of each year, lasting gains and losses per class and year
  obj      connected areas with the same direction of change: size, years, classes before and after, position
"""
import concurrent.futures as cf
import os
import random
import sys
import time

import cv2
import numba as nb
import numpy as np
import rasterio
from rasterio.windows import Window

import base

URL = "/vsicurl/https://io-10m-annual-lulc.s3.us-west-2.amazonaws.com/"
CELL = 128  # pixels of 40 m along a square of about 5 km
BLOCK = 5  # areas are joined on blocks of 200 m
NO = 255

GROUP = np.full(256, NO, np.uint8)  # class in the file -> position in base.CLASSES
for value, group in {1: 0, 2: 1, 4: 2, 5: 3, 7: 4, 8: 5, 9: 6, 11: 7}.items():
    GROUP[value] = group


def steps():
    """The eight years as bits, 1 = class present -> year of a lasting step from absent to present (1 = 2019), 0 = none."""
    table = np.zeros(256, np.uint8)
    for m in range(256):
        present = [(m >> t) & 1 for t in range(8)]
        if present[0] or not present[7]:
            continue
        wrong, k = min((sum(present[t] != (t >= k) for t in range(8)), k) for k in range(1, 8))
        if wrong == 0 or (wrong == 1 and 2 <= k <= 6 and present[6]):
            table[m] = k
    return table


STEP = steps()
# per family: changed pixels an area needs at least, and changed pixels a block needs to count as changed (of 25)
SMALLEST = np.array([100, 300, 300, 625, 1250, 150, 300])
DENSE = np.array([10, 10, 10, 12, 12, 10, 10])


@nb.njit(cache=True)
def kernel(a, h, r0, change, cover, stable, yearly, restless, GROUP, STEP):
    """Reads h rows of all years. change: year of the gain of the last class + 8 * year of the loss of the first class.
    cover: 64 + first class + 8 * last class, 0 = not land or too few years."""
    w = a.shape[2]
    c = np.zeros(8, np.uint8)
    for i in range(h):
        ci = (i + r0) // CELL
        for j in range(w):
            x = a[0, i, j]
            same = True
            for t in range(1, 8):
                if a[t, i, j] != x:
                    same = False
                    break
            cj = j // CELL
            if same:
                g = GROUP[x]
                if g != NO:
                    stable[ci, cj, g] += 1
                    cover[i + r0, j] = 64 | g | (g << 3)
                continue
            ok = 0
            for t in range(8):
                c[t] = GROUP[a[t, i, j]]
                if c[t] != NO:
                    ok += 1
            if ok < 6:
                continue
            for t in range(1, 8):  # years without a class take that of the year before
                if c[t] == NO:
                    c[t] = c[t - 1]
            for t in range(6, -1, -1):
                if c[t] == NO:
                    c[t] = c[t + 1]
            first, last = c[0], c[7]
            is_last = not_first = turns = 0
            for t in range(8):
                yearly[ci, cj, t, c[t]] += 1
                if c[t] == last:
                    is_last |= 1 << t
                if c[t] != first:
                    not_first |= 1 << t
                if t and c[t] != c[t - 1]:
                    turns += 1
            cover[i + r0, j] = 64 | first | (last << 3)
            if first != last:
                gain, loss = STEP[is_last], STEP[not_first]
                change[i + r0, j] = gain | (loss << 3)
                if not gain and not loss:
                    restless[ci, cj] += 1
            elif turns >= 2:
                restless[ci, cj] += 1


@nb.njit(cache=True)
def families(gain, loss, first, last):
    """One bit for each direction of change (base.FAMILIES) that a pixel belongs to."""
    f = 0
    if gain:
        if last == 4:
            f |= 1  # built-up land
        elif last == 0:
            f |= 2  # water
        elif last == 3 and (first == 7 or first == 5):
            f |= 8  # farmland on grass or bare ground
        elif last == 5 and first in (1, 2, 3, 7):
            f |= 32  # bare ground where something grew
    if loss:
        if first == 0:
            f |= 4  # water gone
        elif first == 1 and last in (2, 3, 5, 7):
            f |= 16  # trees gone
        elif first == 4:
            f |= 64  # built-up land gone
    return f


@nb.njit(cache=True)
def count(change, cover, gains, losses, pairs, blocks):
    H, W = change.shape
    for i in range(H):
        ci = i // CELL
        for j in range(W):
            v = np.int64(change[i, j])
            if not v:
                continue
            gain, loss = v & 7, v >> 3
            w = np.int64(cover[i, j])
            first, last = w & 7, (w >> 3) & 7
            cj = j // CELL
            if gain:
                gains[ci, cj, last, gain - 1] += 1
            if loss:
                losses[ci, cj, first, loss - 1] += 1
            pairs[ci, cj, first, last] += 1
            f = families(gain, loss, first, last)
            for q in range(7):
                if f >> q & 1:
                    blocks[q, i // BLOCK, j // BLOCK] += 1


@nb.njit(cache=True)
def measure(change, cover, label, q, years, before, after, moments, box, land):
    H, W = change.shape
    for i in range(H):
        bi = i // BLOCK
        for j in range(W):
            o = label[bi, j // BLOCK]
            if not o:
                continue
            if cover[i, j]:
                land[o] += 1
            v = np.int64(change[i, j])
            if not v:
                continue
            gain, loss = v & 7, v >> 3
            w = np.int64(cover[i, j])
            first, last = w & 7, (w >> 3) & 7
            if families(gain, loss, first, last) >> q & 1:
                years[o, (gain if q in (0, 1, 3, 5) else loss) - 1] += 1
                before[o, first] += 1
                after[o, last] += 1
                moments[o, 0] += i
                moments[o, 1] += j
                moments[o, 2] += i * i
                moments[o, 3] += j * j
                moments[o, 4] += i * j
                box[o, 0] = min(box[o, 0], i)
                box[o, 1] = min(box[o, 1], j)
                box[o, 2] = max(box[o, 2], i)
                box[o, 3] = max(box[o, 3], j)


def objects(change, cover, blocks):
    """Connected areas of each family. One row each: family, km² per year, classes before and after, moments, box, land, blocks."""
    rows = []
    for q in range(7):
        hot = (blocks[q] >= DENSE[q]).astype(np.uint8)
        n, label = cv2.connectedComponents(cv2.dilate(hot, np.ones((3, 3), np.uint8)), connectivity=8)
        size = np.bincount(label.ravel(), weights=blocks[q].ravel(), minlength=n)
        keep = size >= SMALLEST[q]
        keep[0] = False
        if not keep.any():
            continue
        new = np.zeros(n, np.int32)
        new[keep] = np.arange(1, keep.sum() + 1)
        label, n = new[label], keep.sum() + 1
        years, before, after = np.zeros((n, 7), np.int64), np.zeros((n, 8), np.int64), np.zeros((n, 8), np.int64)
        moments, box, land = np.zeros((n, 5)), np.zeros((n, 4), np.int64), np.zeros(n, np.int64)
        box[:, :2] = 1 << 30
        measure(change, cover, label, q, years, before, after, moments, box, land)
        used = np.bincount(label.ravel(), weights=hot.ravel(), minlength=n)
        rows.append(np.c_[np.full(n - 1, q), years[1:], before[1:], after[1:], moments[1:], box[1:], land[1:], used[1:]])
    return np.concatenate(rows) if rows else np.zeros((0, 1 + 7 + 8 + 8 + 5 + 4 + 2))


def tile(name):
    path = f"scan/{name}.npz"
    if os.path.exists(path):
        return name, "there"
    start = time.time()

    def open_(y):
        return rasterio.open(f"{URL}{name}_{y}.tif", overview_level=1)

    with rasterio.Env(**base.NET):
        files = [open_(y) for y in base.YEARS]
    H, W = files[0].shape
    place, epsg = files[0].transform, files[0].crs.to_epsg()
    if any(d.shape != (H, W) or d.transform != place for d in files):
        return name, "the years do not cover the same grid"
    change, cover = np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8)
    nh, nw = -(-H // CELL), -(-W // CELL)
    stable, yearly, restless = np.zeros((nh, nw, 8), np.int32), np.zeros((nh, nw, 8, 8), np.int32), np.zeros((nh, nw), np.int32)
    rows = 1536
    a = np.zeros((8, rows, W), np.uint8)

    def read(t, r, h):
        def once():
            try:
                with rasterio.Env(**base.NET):
                    files[t].read(1, window=Window(0, r, W, h), out=a[t, :h])
            except Exception:
                with rasterio.Env(**base.NET):
                    files[t] = open_(base.YEARS[t])
                raise

        base.again(once)

    with cf.ThreadPoolExecutor(8) as pool:
        for r in range(0, H, rows):
            h = min(rows, H - r)
            list(pool.map(lambda t: read(t, r, h), range(8)))
            if a[:, :h].any():
                kernel(a, h, r, change, cover, stable, yearly, restless, GROUP, STEP)
    a = None  # 270 MB that the next step can use
    yearly += stable[:, :, None, :]
    gains, losses, pairs = np.zeros((nh, nw, 8, 7), np.int32), np.zeros((nh, nw, 8, 7), np.int32), np.zeros((nh, nw, 8, 8), np.int32)
    blocks = np.zeros((7, -(-H // BLOCK), -(-W // BLOCK)), np.uint8)
    count(change, cover, gains, losses, pairs, blocks)
    found = objects(change, cover, blocks)
    used = np.argwhere(yearly[:, :, 0].sum(-1) > 0)
    i, j = used.T
    small = lambda x: x[i, j].astype(np.uint16)
    part = f"{path}.{os.getpid()}.npz"
    np.savez_compressed(part, cells=used.astype(np.int16), per=small(yearly), unst=small(restless), gain=small(gains), loss=small(losses), pair=small(pairs),
                        obj=found, shape=(H, W), tf=np.array(tuple(place)[:6]), epsg=epsg)
    os.replace(part, path)
    return name, f"{H}x{W}, {time.time() - start:.0f} s, {len(used)} squares, {len(found)} areas"


def event(name, family, x0, y0, x1, y1, pool):
    """The same reading for one box (metres in the zone of the tile): changed pixels of one family, year of the change, maps of all years."""
    def read(y):
        def once():
            with rasterio.Env(**base.NET), rasterio.open(f"{URL}{name}_{y}.tif", overview_level=1) as d:
                g = d.transform.a
                window = Window(round((x0 - d.transform.c) / g), round((d.transform.f - y1) / g), round((x1 - x0) / g), round((y1 - y0) / g))
                return d.read(1, window=window, boundless=True, fill_value=0)

        return base.again(once)

    maps = np.stack(list(pool.map(read, base.YEARS)))
    return *of_family(maps, family), maps


def of_family(a, family):
    n, h, w = a.shape
    change, cover = np.zeros((h, w), np.uint8), np.zeros((h, w), np.uint8)
    s = (-(-h // CELL), -(-w // CELL))
    kernel(a, h, 0, change, cover, np.zeros(s + (8,), np.int32), np.zeros(s + (8, 8), np.int32), np.zeros(s, np.int32), GROUP, STEP)
    return pick(change, cover, base.FAMILIES.index(family))


@nb.njit(nogil=True, cache=True)
def pick(change, cover, q):
    H, W = change.shape
    marked, year = np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8)
    for i in range(H):
        for j in range(W):
            v = np.int64(change[i, j])
            if v:
                gain, loss = v & 7, v >> 3
                w = np.int64(cover[i, j])
                if families(gain, loss, w & 7, (w >> 3) & 7) >> q & 1:
                    marked[i, j] = 1
                    year[i, j] = gain if q in (0, 1, 3, 5) else loss
    return marked, year


def run(processes):
    names = open("sources/tiles.txt").read().split()
    random.Random(1).shuffle(names)  # large and small ones mixed
    todo = [n for n in names if not os.path.exists(f"scan/{n}.npz")]
    print(len(todo), "of", len(names), "tiles to do", flush=True)
    for name, text in base.in_processes(tile, todo, processes, tasks=15):
        print(name, text, flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
