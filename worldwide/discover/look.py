"""Step 10: looking at the finds and writing down what is there.

look.py sheets [list] 1 180          contact sheets for these positions of the list, 18 finds each: 2018 with the marks as outline, 2025
look.py zoom [list] 4 1234 5678      sharper pictures of single finds, here 4 km to each side at most
look.py random [list] 100            numbers of finds drawn at random from those nobody has looked at, for measuring how many are right
look.py note [list] 1234 yes 5678 no       writes verdicts to verdicts.csv, "note-random" for a random sample

The list is candidates.parquet (default) or finds.parquet. Verdicts: yes, partly (only a part of the marked land changed), no (error of
the maps), natural (a river that shifts, a wet year), unclear, or the name of the kind it really is (see KINDS and SPECIAL in choose.py).
"""
import concurrent.futures as cf
import json
import os
import sys
import types

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from rasterio.warp import transform

import base
import choose
import pictures
import sentinel

NUMBER, COLUMNS, W, H = 18, 3, 264, 176
VERDICTS = {"yes", "partly", "no", "natural", "unclear", *choose.KINDS, *choose.SPECIAL}


def box(corners, epsg):
    x, y = transform(4326, epsg, [corners[0][0], corners[2][0]], [corners[0][1], corners[2][1]])
    return x[0], y[1], x[1], y[0]


def outline(image, step, marks, frame):
    """Draws the edge of the marked land. marks, frame: boxes of the marks and of the picture, x0 y0 x1 y1 in metres."""
    h, w = image.shape[:2]
    sx, sy = w / (frame[2] - frame[0]), h / (frame[3] - frame[1])
    place = np.float32([[(marks[2] - marks[0]) / step.shape[1] * sx, 0, (marks[0] - frame[0]) * sx], [0, (marks[3] - marks[1]) / step.shape[0] * sy, (frame[3] - marks[3]) * sy]])
    q = cv2.warpAffine((step > 0).astype(np.uint8) * 255, place, (w, h), flags=cv2.INTER_AREA if place[0, 0] < 1 else cv2.INTER_NEAREST)
    q = cv2.morphologyEx((q > 90).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    edges = cv2.findContours(q, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    return cv2.drawContours(image.copy(), [c for c in edges if len(c) > 6], -1, (255, 0, 90), 1)


def title(i, o, r, km):
    dates = " ".join(r.get(f"date{y}") or "" for y in (base.FIRST, base.LAST))
    text = f"{i} {o.kind} {o.km2:.1f} km2 sure {o.sure}  {o.t_name[:18]} {o.t_km:.0f} km {o.a3}  {dates}  {km:.0f} km wide"
    return text.encode("ascii", "replace").decode()


def cell(i, o):
    path = f"pics/{i}.json"
    r = json.load(open(path)) if os.path.exists(path) else {}
    images = [np.full((H, W, 3), 90, np.uint8)] * 2
    if f"date{base.FIRST}" in r:
        images = [cv2.resize(np.array(Image.open(f"pics/{i}-{y}.webp")), (W, H), interpolation=cv2.INTER_AREA) for y in (base.FIRST, base.LAST)]
        images[0] = outline(images[0], np.array(Image.open(f"pics/{i}-mark.png")), box(r["corners"], o.epsg), box(r["frame"], o.epsg))
    bar = np.zeros((14, 2 * W, 3), np.uint8)
    cv2.putText(bar, title(i, o, r, r.get("wide_km", 0)), (3, 11), 0, 0.34, (255, 255, 255), 1, cv2.LINE_AA)
    return cv2.copyMakeBorder(np.vstack([bar, np.hstack(images)]), 0, 4, 0, 5, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def sheets(A, first, last):
    A = A[A.pos.between(first, last)].sort_values("pos")
    for k in range(0, len(A), NUMBER):
        q = A.iloc[k:k + NUMBER]
        cells = [cell(i, o) for i, o in zip(q.index, q.itertuples())]
        cells += [np.full_like(cells[0], 255)] * (-len(cells) % COLUMNS)
        path = f"sheets/{q.pos.iloc[0]:05d}.jpg"
        Image.fromarray(np.vstack([np.hstack(cells[r:r + COLUMNS]) for r in range(0, len(cells), COLUMNS)])).save(path, quality=84)
        print(path, *q.index)


def zoom(i, o, half):
    r = json.load(open(f"pics/{i}.json"))
    step, marks = np.array(Image.open(f"pics/{i}-mark.png")), box(r["corners"], o.epsg)
    w, h = 800, 533
    x0, y0, x1, y1 = marks
    f = pictures.frame(types.SimpleNamespace(x0=x0, y0=y0, x1=x1, y1=y1), (step, marks), half, half if x1 - x0 > 2 * half else 1400, w, h)
    found = sentinel.pair(f, o.epsg, w, h)
    if not found:
        return f"{i}: no picture"
    (before, a, _), (after, b, _) = found
    before = outline(before, step, marks, f)
    cv2.putText(before, title(i, o, {f"date{base.FIRST}": a, f"date{base.LAST}": b}, (f[2] - f[0]) / 1000), (6, 18), 0, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
    Image.fromarray(np.hstack([before, after])).save(f"zoom/{i}.jpg", quality=88)
    return f"zoom/{i}.jpg"


def note(A, pairs, random):
    wrong = [v for _, v in pairs if v not in VERDICTS]
    if wrong:
        sys.exit(f"unknown verdicts: {wrong}")
    path = base.HERE / "verdicts.csv"
    V = pd.read_csv(path)
    new = pd.DataFrame([dict(fam=A.fam[i], lat=round(A.lat[i], 4), lon=round(A.lon[i], 4), km2=round(A.km2[i], 2), whole=int(i >= 20_000_000), random=random, other_name=0, verdict=v) for i, v in pairs])
    V = pd.concat([V, new]).drop_duplicates(["fam", "lat", "lon", "km2", "whole"], keep="last")  # the last look counts
    V.sort_values(["whole", "fam", "lat", "lon"]).to_csv(path, index=False)
    print(len(new), "written,", len(V), "in all")


if __name__ == "__main__":
    what, *args = sys.argv[1:]
    A = pd.read_parquet(args.pop(0) if args[0].endswith(".parquet") else "candidates.parquet")
    if what == "sheets":
        sheets(A, int(args[0]), int(args[1]))
    elif what == "zoom":
        with cf.ThreadPoolExecutor(3) as side:
            print(*side.map(lambda i: zoom(i, next(A.loc[[i]].itertuples()), 1000 * float(args[0])), map(int, args[1:])), sep="\n")
    elif what == "random":
        A = A[A.verdict.isna() & choose.safe(A)]
        print(*A.sample(int(args[0])).index)
    elif what.startswith("note"):
        note(A, [(int(i), v) for i, v in zip(args[::2], args[1::2])], int(what == "note-random"))
