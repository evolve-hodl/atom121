"""Step 8: the kind of each area, what was seen in the pictures, and the order of the list.

What somebody saw in the pictures (verdicts.csv, see look.py) decides first: confirmed areas stay, all others that were looked at are
out. Areas nobody has looked at stay only if both sources agree and their kind is one that the maps seldom get wrong.

Writes candidates.parquet, all confirmed areas in the order in which it is worth looking at them, and finds.parquet, the final list.
"""
import json

import numpy as np
import pandas as pd
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import base

KINDS = "solar mine site coast city water dry farm clearing forest razed lava".split()  # the more telling ones first
# seen as something that the maps count as farmland: greenhouses and covered ponds, plantations of trees
SPECIAL = {"cover": "farm", "wood": "farm"}
RIGHT = {"yes", "partly", *KINDS, *SPECIAL}
GAP = dict(water=14, dry=14, razed=16)  # km between pieces of one lake or of one wave of demolition


def verdicts(A, whole=0, column="verdict"):
    """What was seen in the pictures, empty where nobody has looked. A verdict holds for the same family at the same place and with
    about the same size, so it lapses when an area has grown. whole: verdicts on areas that join() has put together. The column
    other_name is 1 where the plant that the register lists there turned out to be only a small part of what is new."""
    V = pd.read_csv(base.HERE / "verdicts.csv")
    out = pd.Series(None, index=A.index, dtype=object)
    for family, q in V[V.whole == whole].groupby("fam"):
        a = A[A.fam == family]
        if not len(a):
            continue
        near, i = cKDTree(base.xyz(a.lat, a.lon)).query(base.xyz(q.lat, q.lon), distance_upper_bound=0.3 / base.EARTH)
        q, i = q[np.isfinite(near)], i[np.isfinite(near)]
        same = np.abs(np.log(a.km2.values[i] / q.km2.values)) < 0.1
        out[a.index[i[same]]] = q[column].values[same]
    return out


def kinds(A):
    """Kind of each area and where that comes from: the maps, a register, or the likeness to registered solar parks."""
    built, gone, trees = A.fam == "built", A.fam == "waterloss", A.fam == "trees"
    kind = np.select(
        [built & (A.from_water + A.from_flood >= 0.5), built & (A.near >= 0.03), built, gone & (A.to_built + A.to_bare >= 0.6) & (A.to_built >= 0.25), gone,
         A.fam == "farmland", A.fam == "water", A.fam == "builtloss", A.fam == "bare", trees & (A.to_crops >= 0.4), trees],
        ["coast", "city", "site", "coast", "dry", "farm", "water", "razed", "mine", "clearing", "forest"], "solar")
    listed = [json.loads(x) for x in A.listed]
    new = lambda x: (x["start"] or 0) >= 2019 or (x["start"] != x["start"] and x["state"] in ("operating", "construction"))
    parks = np.array([any(x["what"] == "solar park" and new(x) for x in l) for l in listed])
    mines = np.array([any(x["what"] in ("coal mine", "iron ore mine") for x in l) for l in listed])
    empty = built & (A.near < 0.02)
    may = A.fam.isin(["water", "farmland", "bare"]) | empty  # what the maps make of solar parks
    registered = (A.src == "register") | (A.solar >= 0.35) | may & parks & (A.k_solar >= 0.33)
    alike = may & (A.k_solar >= 0.6)
    mine = ((A.fam == "bare") | empty) & mines
    return (np.select([registered | alike, mine], ["solar", "mine"], kind), np.select([registered, alike, mine], ["register", "alike", "register"], "map"))


def doubles(A, seen):
    """Areas to drop because another one shows the same development: solar parks come in from the register and from the maps, new
    fields and cleared forest can lie on top of each other. An area that was confirmed in the pictures is never dropped for one that was not."""
    size, boxes = (A.e - A.w) * (A.n - A.s), shapely.box(A.w.values, A.s.values, A.e.values, A.n.values)
    i, j = shapely.STRtree(boxes).query(boxes, predicate="intersects")
    i, j = i[i < j], j[i < j]
    area = shapely.area(boxes)
    share = shapely.area(shapely.intersection(boxes[i], boxes[j])) / np.minimum(area[i], area[j])
    out = set()
    for k in np.argsort(-share, kind="stable"):
        a, b = A.index[i[k]], A.index[j[k]]
        if share[k] < 0.5 or a in out or b in out:
            continue
        ka, kb, ratio = A.kind[a], A.kind[b], size[a] / size[b]
        alike = 0.3 <= ratio <= 3.3 or "solar" in (ka, kb) and share[k] > 0.6 and 0.15 <= ratio <= 6.7
        if ka != kb and not alike:
            continue
        if (a in seen) != (b in seen):
            keep = a in seen
        elif ka == kb:
            keep = A.km2[a] >= A.km2[b]
        else:
            keep = KINDS.index(ka) < KINDS.index(kb)
        out.add(b if keep else a)
    return out


def score(A):
    """Half size among its kind, 30 % how rare such a change is there, 20 % whether it is getting faster."""
    size = A.groupby("kind").km2.transform(lambda q: 1 - np.log(q.rank(ascending=False)) / np.log(len(q) + 1))
    peers = [json.loads(p) if isinstance(p, str) else None for p in A.peer]
    rare = np.array([min(1.0, -np.log10(max(p[0], 1) / p[1]) / np.log10(p[1])) if p and p[1] > 50 else 0.5 for p in peers])
    y = A[base.CHANGE].to_numpy(float)
    early, late = y[:, :4].sum(1) / 4, y[:, 4:].sum(1) / 3
    faster = np.clip((late - early) / np.maximum(late + early, 1e-6) * 0.5 + 0.5, 0, 1)
    return 0.5 * size + 0.3 * rare + 0.2 * faster


def order(A):
    """Position in the list. Kinds and countries that have just been shown wait a little, so that the first pages show the variety of the world."""
    value, kind, country = A.score.values, A.kind.values, A.a3.astype(str).values
    shown = [{k: 0.0 for k in set(kind)}, {c: 0.0 for c in set(country)}]
    left, position = np.ones(len(A), bool), np.zeros(len(A), int)
    for n in range(len(A)):
        v = value
        if n < 1500:
            v = value / (1 + 0.30 * np.array([shown[0][k] for k in kind]) + 0.45 * np.array([shown[1][c] for c in country]))
        i = int(np.where(left, v, -1).argmax())
        left[i], position[i] = False, n + 1
        for d, key in zip(shown, (kind[i], country[i])):
            for k in d:
                d[k] *= 0.93
            d[key] += 1
    return position


def safe(A):
    """Areas that may stay although nobody has looked at them."""
    return ~A.wide.astype(bool) & ((A.source == "register") | (A.source == "map") & (A.sure >= 2) & (A.kind != "mine"))


def pick(A):
    """seen: 1 confirmed in the pictures, 0.5 only in part, 0 nobody has looked."""
    named = A.verdict.replace(SPECIAL)
    own = named.isin(KINDS)  # the kind that was seen, where it is another one
    A = A.assign(seen=np.select([own | (named == "yes"), named == "partly"], [1.0, 0.5], 0.0), auto=A.kind, kind=named.where(own, A.kind))
    stay = (A.seen > 0) | A.verdict.isna() & safe(A.assign(kind=A.auto))
    A.loc[(A.seen > 0) & ((A.source != "register") | own), "source"] = "seen"
    return A[stay].copy()


def join(A):
    """Pieces of one lake or one wave of demolition become one find: same kind, close to each other, change in the same years."""
    whole, gone = [], set()
    for kind, gap in GAP.items():
        Q = A[A.kind == kind]
        c = np.cos(np.radians(Q.lat.values))
        boxes = shapely.box(Q.w.values * c, Q.s.values, Q.e.values * c, Q.n.values)
        i, j = shapely.STRtree(boxes).query(boxes, predicate="dwithin", distance=gap / 111)
        y = Q[base.CHANGE].to_numpy(float)
        y = y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-9)
        near = ((y[i] * y[j]).sum(1) >= (0.5 if kind == "razed" else 0.75)) & (i != j)
        label = connected_components(coo_matrix((np.ones(near.sum()), (i[near], j[near])), (len(Q), len(Q))), directed=False)[1]
        for _, q in Q.groupby(label):
            lat = np.average(q.lat, weights=q.km2)
            if len(q) < 2 or max((q.e.max() - q.w.min()) * np.cos(np.radians(lat)), q.n.max() - q.s.min()) * 111 > 260:
                continue
            m = q.loc[q.km2.idxmax()].copy()
            for column in [f"{side}_{x}" for side in ("from", "to") for x in base.CLASSES] + ["d_in", "d_out", "d_reg", "near", "seen"]:
                m[column] = np.average(q[column], weights=q.km2)
            m[base.CHANGE + ["km2"]] = q[base.CHANGE + ["km2"]].sum()
            zone = q[q.epsg == m.epsg]
            for rows, low, high in ((q, "ws", "en"), (zone, ("x0", "y0"), ("x1", "y1"))):
                for a, b in zip(low, high):
                    m[a], m[b] = rows[a].min(), rows[b].max()
            m["sure"], m["wide"] = q.sure.max(), bool(q.wide.all())
            m["joined"] = json.dumps([int(x) for x in q.index])
            m["listed"] = json.dumps(list({x["name"]: x for l in q.listed for x in json.loads(l)}.values()))
            peers = [json.loads(p) for p in q.peer if isinstance(p, str)]
            m["peer"] = json.dumps(min(peers, key=lambda p: p[0] / p[1])) if peers else None
            m["seen"], m["verdict"] = float(m.seen >= 0.5), None
            m["source"] = "seen" if m.seen else m.source
            m.name = 20_000_000 + int(q.index.min())
            whole.append(m)
            gone |= set(q.index)
    A = pd.concat([A[~A.index.isin(gone)].assign(joined=None), pd.DataFrame(whole)])
    # some were looked at as a whole
    W = A[A.joined.notna()]
    seen = verdicts(W, whole=1).dropna()
    A.loc[seen.index, "verdict"] = seen
    seen = seen.replace(SPECIAL)
    A.loc[seen.index, "seen"], A.loc[seen.index, "source"] = np.where(seen == "partly", 0.5, 1.0), "seen"
    own = seen[seen.isin(KINDS)]
    A.loc[own.index, "kind"] = own
    return A.drop(index=seen.index[~seen.isin(RIGHT)])


if __name__ == "__main__":
    A = pd.read_parquet("described.parquet")
    A["verdict"], A["other_name"] = verdicts(A), verdicts(A, column="other_name") == 1
    A["kind"], A["source"] = kinds(A)
    A = A[~A.index.isin(doubles(A, set(A.index[A.verdict.isin(RIGHT)])))].copy()
    A["score"] = score(A) * A.sure.map({0: 0.75, 1: 0.7, 2: 0.9, 3: 1.0})
    A["pos"] = -1
    A.loc[~A.wide, "pos"] = order(A[~A.wide])
    A.to_parquet("candidates.parquet")
    print(len(A), "candidates,", A.verdict.notna().sum(), "looked at")

    F = join(pick(A))
    F = F[~F.index.isin(doubles(F, set(F.index[F.seen > 0])))].copy()
    F["sure"] = np.where(F.wide, 2, np.where(F.seen == 0.5, np.minimum(F.sure, 2), F.sure)).astype(int)
    F["score"] = score(F) * F.sure.map({1: 0.7, 2: 0.9, 3: 1.0}) * np.where(F.seen > 0, 1.0, 0.8)
    F["pos"] = order(F)
    F.sort_values("pos").to_parquet("finds.parquet")
    print(len(F), "finds,", int((F.seen > 0).sum()), "confirmed in the pictures")
    print(pd.crosstab(F.kind, [F.seen > 0, F.sure]))
