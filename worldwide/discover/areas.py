"""Step 3: from tiles to areas. Collects what scan.py found, joins the pieces of one development, also across the borders of the
tiles, and ranks every square of 5 km among all squares in the same part of the world that looked alike in 2018."""
import glob
import os

import numpy as np
import pandas as pd
import shapely
from rasterio.warp import transform

import base
import places

PX = 0.0016  # km² of a pixel of 40 m
# smallest area that is kept, km², and the gap in km across which pieces of the same kind are joined
SMALLEST = dict(built=0.8, farmland=6, water=2, waterloss=3, trees=8, bare=0.8, builtloss=0.8)
GAP = dict(built=0.7, farmland=0.7, water=0.3, waterloss=0.3, trees=0.5, bare=0.5, builtloss=0.5)
BEFORE_AFTER = ["from_" + c for c in base.CLASSES] + ["to_" + c for c in base.CLASSES]


def squares_of(tile, d):
    """One row for each square of 5 km: land cover at the start, change of each family, km²."""
    a, _, c, _, g, f = d["tf"]
    i, j = d["cells"].T
    lon, lat = transform(int(d["epsg"]), 4326, c + (j + 0.5) * 128 * a, f + (i + 0.5) * 128 * g)
    cover = d["per"].astype(np.float32) * PX
    gain, loss, pair = d["gain"] * PX, d["loss"] * PX, d["pair"] * PX
    k = pd.DataFrame(dict(tile=tile, i=i, j=j, lat=lat, lon=lon, land=cover[:, 0].sum(1)))
    for t, name in enumerate(base.CLASSES):
        k["c0_" + name] = cover[:, :3, t].mean(1)  # mean of 2018 to 2020
    k["built"] = gain[:, 4].sum(1)
    k["water"] = gain[:, 0].sum(1)
    k["waterloss"] = loss[:, 0].sum(1)
    k["farmland"] = pair[:, 7, 3] + pair[:, 5, 3]
    k["trees"] = pair[:, 1, [2, 3, 5, 7]].sum(1)
    k["bare"] = pair[:, [1, 2, 3, 7], 5].sum(1)
    k["builtloss"] = loss[:, 4].sum(1)
    return k.astype({q: np.float32 for q in k.columns if q not in ("tile", "i", "j")})


def objects_of(tile, d):
    """One row for each connected area, in the metres of the UTM zone of the tile. The columns of obj are described in scan.objects()."""
    a, _, c, _, g, f = d["tf"]
    o = d["obj"]
    pixels = o[:, 1:8].sum(1)
    y, x = o[:, 24] / pixels, o[:, 25] / pixels
    lon, lat = transform(int(d["epsg"]), 4326, c + (x + 0.5) * a, f + (y + 0.5) * g)
    q = pd.DataFrame(dict(tile=tile, epsg=int(d["epsg"]), fam=[base.FAMILIES[int(v)] for v in o[:, 0]], lat=lat, lon=lon, km2=pixels * PX, blocks=o[:, 34],
                          x0=c + o[:, 30] * a, y0=f + (o[:, 31] + 1) * g, x1=c + (o[:, 32] + 1) * a, y1=f + o[:, 29] * g))
    for t, column in enumerate(base.CHANGE):
        q[column] = o[:, 1 + t] * PX
    for t, name in enumerate(base.CLASSES):
        q["from_" + name] = o[:, 8 + t] / pixels
        q["to_" + name] = o[:, 16 + t] / pixels
    return q


def collect():
    objects, squares = [], []
    for path in sorted(glob.glob("scan/*.npz")):
        tile = os.path.basename(path)[:-4]
        if "." in tile:  # left over from a run that was stopped
            continue
        d = np.load(path)
        if len(d["cells"]):
            squares.append(squares_of(tile, d))
        if len(d["obj"]):
            objects.append(objects_of(tile, d))
    return pd.concat(objects, ignore_index=True), pd.concat(squares, ignore_index=True)


def boxes(O):
    """Bounding boxes in degrees: west, south, east, north."""
    lon, lat = np.empty((len(O), 4)), np.empty((len(O), 4))
    for epsg, i in O.groupby("epsg").indices.items():
        g = O.iloc[i]
        a, b = transform(int(epsg), 4326, np.stack([g.x0, g.x1, g.x0, g.x1], 1).ravel(), np.stack([g.y0, g.y0, g.y1, g.y1], 1).ravel())
        lon[i], lat[i] = np.reshape(a, (-1, 4)), np.reshape(b, (-1, 4))
    return np.stack([lon.min(1), lat.min(1), lon.max(1), lat.max(1)], 1)


def join(O, gap):
    """Joins areas whose boxes are closer than gap km, unless the result would be mostly empty or wider than 70 km. Largest pairs first."""
    B, n = boxes(O), len(O)
    k = np.cos(np.radians(O.lat.values)) * 111.32
    kx, km2 = np.maximum(k, 8), O.km2.values
    wide = shapely.box(B[:, 0] - gap / kx / 2, B[:, 1] - gap / 110.6 / 2, B[:, 2] + gap / kx / 2, B[:, 3] + gap / 110.6 / 2)
    a, b = shapely.STRtree(wide).query(wide, predicate="intersects")
    a, b = a[a < b], b[a < b]
    parent, box, size = np.arange(n), B.copy(), km2.copy()

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for p in np.argsort(-(np.minimum(km2[a], km2[b]))):
        i, j = root(a[p]), root(b[p])
        if i == j:
            continue
        both = np.r_[np.minimum(box[i, :2], box[j, :2]), np.maximum(box[i, 2:], box[j, 2:])]
        w, h = (both[2] - both[0]) * k[i], (both[3] - both[1]) * 110.6
        if (size[i] + size[j]) / (w * h) < 0.1 or max(w, h) > 70:
            continue
        if size[j] > size[i]:
            i, j = j, i
        parent[j] = i
        box[i] = both
        size[i] += size[j]
    return np.array([root(i) for i in range(n)]), box


def merge(O):
    """Areas (one row each, number grp) and the pieces they consist of."""
    O = O[(O.from_snow + O.to_snow < 0.3) & (O.km2 >= O.fam.map(SMALLEST) / 4)].reset_index(drop=True)
    O["grp"] = -1
    found, start = [], 0
    for family, g in O.groupby("fam"):
        r, b = join(g.reset_index(drop=True), GAP[family])
        O.loc[g.index, "grp"] = r + start
        b = pd.DataFrame(b, columns=["w", "s", "e", "n"]).assign(grp=np.arange(len(g)) + start)
        found.append(b[b.grp.isin(np.unique(r) + start)])
        start += len(g)
    A = O.groupby("grp").agg(fam=("fam", "first"), km2=("km2", "sum"), parts=("km2", "size"), blocks=("blocks", "sum"), **{y: (y, "sum") for y in base.CHANGE})
    A[BEFORE_AFTER] = O[BEFORE_AFTER].mul(O.km2, axis=0).assign(grp=O.grp).groupby("grp").sum().div(A.km2, axis=0)
    largest = O.loc[O.groupby("grp").km2.idxmax()].set_index("grp")[["tile", "epsg", "lat", "lon", "x0", "y0", "x1", "y1"]]
    A = A.join(largest).join(pd.concat(found).set_index("grp"))
    A = A[A.km2 >= A.fam.map(SMALLEST)].sort_values("km2", ascending=False).reset_index()
    return A, O[O.grp.isin(A.grp)]


def compare(K):
    """Rank of every square among all that had the same main cover and density of buildings in the same part of the world, 1 = most change."""
    K = K[K.land > 6].reset_index(drop=True)
    grid = pd.DataFrame(dict(a=(K.lat * 4).round().astype(int), o=(K.lon * 4).round().astype(int)))
    unique = grid.drop_duplicates().reset_index(drop=True)
    found = places.places(unique.a.values / 4, unique.o.values / 4)
    K["sub"] = grid.merge(unique.assign(sub=found["sub"].values), on=["a", "o"], how="left")["sub"].values
    K["dens"] = np.digitize(K.c0_built / K.land, [0.002, 0.01, 0.05, 0.2])
    names = ["water", "trees", "crops", "bare", "range"]
    K["cover"] = np.array(names)[K[["c0_" + c for c in names]].values.argmax(1)]
    alike = K.groupby(["sub", "dens", "cover"], sort=False, observed=True)
    K["n"] = alike.land.transform("size")
    for f in base.FAMILIES:
        K["r_" + f] = alike[f].rank(method="min", ascending=False)
    return K


if __name__ == "__main__":
    O, K = collect()
    print(len(O), "changed areas,", len(K), "squares,", round(K.land.sum() / 1e6, 1), "million km²")
    K[["lat", "lon", "land", "c0_built", "c0_water"]].to_parquet("cells.parquet")
    A, P = merge(O)
    A.to_parquet("areas.parquet")
    P.to_parquet("parts.parquet")
    print(len(A), "are large enough")
    del O, P, A
    compare(K)[["tile", "i", "j", "sub", "dens", "cover", "n"] + ["r_" + f for f in base.FAMILIES]].to_parquet("squares.parquet")
