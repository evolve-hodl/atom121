"""Step 7: how sure is each area, where is it, how rare is such a change there, and which plants or mines do the registers list on it?
Writes described.parquet with the areas that the second look confirms, and with those whose whole surroundings changed as well (wide)."""
import json

import numpy as np
import pandas as pd
import shapely
from scipy.spatial import cKDTree

import base
import choose_areas
import places

# change on the marked land times its ratio to the surroundings that an area needs. Bare ground is the most often wrong
NEED = dict(built=0.2, farmland=0.25, trees=0.2, water=0.2, waterloss=0.2, bare=0.32, builtloss=0.2, solar=0.1)
STATES = ["operating", "construction", "pre-construction", "operating pre-retirement", "mothballed", "in-development", "proposed", "discovered"]


def load():
    look = pd.read_parquet("look.parquet").drop_duplicates("id").set_index("id")
    solar = pd.read_parquet("solar.parquet")
    solar.index += 10_000_000
    solar[[f"{side}_{c}" for side in ("from", "to") for c in base.CLASSES]] = 0.0
    A = pd.concat([pd.read_parquet("chosen.parquet").assign(src="map", wkb=None), solar.assign(src="register", more=False, grp=solar.index)])
    A = A.join(look, how="inner")
    return A[A.d_in.notna()].copy()


def solar_share(A):
    """Share of the area that the register of solar parks covers."""
    shapes = shapely.from_wkb(pd.read_parquet("solar_shapes.parquet").wkb.values)
    boxes = shapely.box(A.w.values, A.s.values, A.e.values, A.n.values)
    i, j = shapely.STRtree(shapes).query(boxes, predicate="intersects")
    covered = np.zeros(len(A))
    np.add.at(covered, i, shapely.area(shapely.intersection(shapely.make_valid(shapes[j]), boxes[i])) * 111.3 * 110.6 * np.cos(np.radians(A.lat.values[i])))
    return covered / A.km2.values


def certain(A):
    """0 not confirmed, 1 to 3 confirmed weakly to clearly. The limits were set by looking at 135 areas: below them most were errors of the maps."""
    late = A.y2025 / A[base.CHANGE].sum(axis=1)  # a change in the last year has not lasted yet
    real = (A.ratio >= 1.35) & (A.d_in >= 0.05) & (A.ev >= A.fam.map(NEED))
    return np.select([real & (A.ev >= 1.0) & (A.above >= 0.5) & (late < 0.5), real & (A.ev >= 0.45) & (A.above >= 0.4), real], [3, 2, 1], 0)


def usual(A, near=40, far=600):
    """How much land usually changes in the wider region: median of the surroundings of the areas 40 to 600 km away. Those that
    were added later lie mostly at the edge of towns and do not count here."""
    ref = A[~A.more]
    lat, lon, d_out = np.radians(ref.lat.values), np.radians(ref.lon.values), ref.d_out.values
    out = []
    for a, o, i in zip(np.radians(A.lat.values), np.radians(A.lon.values), cKDTree(base.xyz(ref.lat, ref.lon)).query_ball_point(base.xyz(A.lat, A.lon), far / base.EARTH)):
        i = np.array(i, int)
        i = i[np.hypot(lat[i] - a, (lon[i] - o) * np.cos(a)) * base.EARTH > near]
        out.append(np.median(d_out[i]) if len(i) >= 8 else np.nan)
    return np.array(out)


def like_solar(A, k=12):
    """Share of registered solar parks among the twelve areas that look most alike in 2025. Areas within 20 km do not count."""
    v = np.stack([np.frombuffer(x, np.int8) for x in A.now]).astype(np.float32)
    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)
    lat, lon = np.radians(A.lat.values), np.radians(A.lon.values)
    ref = np.flatnonzero(A.sure >= 2)
    alike = v @ v[ref].T
    alike[np.hypot(lat[:, None] - lat[ref], (lon[:, None] - lon[ref]) * np.cos(lat)[:, None]) * base.EARTH < 20] = -1
    solar = (A.src == "register").values[ref]
    return solar[np.argsort(-alike, 1)[:, :k]].mean(1)


def listed(A):
    """Plants and mines with an exact position inside the box of the area or within 1.5 km of it, units of one plant added up."""
    G = pd.read_parquet("register.parquet")
    G = G[G.exact & G.state.isin(STATES) & (G.what != "wind farm")].reset_index(drop=True)
    tree = cKDTree(base.xyz(G.lat, G.lon))
    out = []
    for r in A.itertuples():
        c = np.cos(np.radians(r.lat))
        km = max(3.0, 0.75 * np.hypot((r.e - r.w) * 111.3 * c, (r.n - r.s) * 110.6)) + 1.5
        q = G.iloc[tree.query_ball_point(base.xyz([r.lat], [r.lon])[0], km / base.EARTH)]
        dy = 1.5 / 110.6
        dx = dy / max(0.2, c)
        q = q[q.lat.between(r.s - dy, r.n + dy) & q.lon.between(r.w - dx, r.e + dx)]
        if len(q):
            q = q.groupby(["what", "name"]).agg(size=("size", "sum"), unit=("unit", "first"), start=("start", "max"), first=("start", "min"),
                                                state=("state", lambda s: next((x for x in ("operating", "construction") if (s == x).any()), s.iloc[0])),
                                                url=("url", "first"), lat=("lat", "mean"), lon=("lon", "mean")).reset_index()
        out.append(json.dumps(q.to_dict("records")))
    return out


if __name__ == "__main__":
    A = load()
    A["ratio"] = A.d_in / A.d_out.clip(lower=0.01)
    A["ev"] = A.d_in * A.ratio
    A["solar"] = solar_share(A)
    A["sure"] = certain(A)
    # the land around changed as well: compared with the wider region instead, and only taken after a look at the pictures
    A["d_reg"] = usual(A)
    ratio = A.d_in / A.d_reg.clip(lower=0.01)
    A["wide"] = (A.sure == 0) & (A.d_in * ratio >= 0.35) & (ratio >= 2.2) & (A.src == "map")
    A = A[(A.sure > 0) | A.wide].copy()
    A["near"] = choose_areas.near(A)
    A[places.FIELDS] = places.places(A.lat.values, A.lon.values).values
    for name, column in places.towns(A.lat.values, A.lon.values).items():
        A[name] = column.values
    A["k_solar"] = like_solar(A)
    A["listed"] = listed(A)
    found = A.src == "map"
    A["peer"] = None
    A.loc[found, "peer"] = [json.dumps(p) if p else None for p in choose_areas.peers(A[found])]
    A.to_parquet("described.parquet")
    print(len(A), "areas,", int(A.wide.sum()), "of them wide")
    print(pd.crosstab(A.fam, A.sure))
