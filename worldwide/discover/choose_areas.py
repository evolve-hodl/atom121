"""Step 5: which areas get a second look. The largest of each kind, smaller ones that are rare for their surroundings, all larger
sites in open land, and every place where the register lists a new plant or mine."""
import numpy as np
import pandas as pd
import shapely
from scipy.spatial import cKDTree

import base

SMALLEST = dict(built=1.2, farmland=12, water=3, waterloss=4.5, trees=16, bare=1.0, builtloss=1.2)
# per kind: so many of the largest, then so many of the rarest among the rest
NUMBER = dict(built=(1900, 400), open=(900, 900), farmland=(1300, 300), water=(700, 200), waterloss=(450, 100), trees=(1100, 300), bare=(500, 200), builtloss=(350, 100))


def near(A, km=12):
    """Share of built-up land in 2018 around the area."""
    K = pd.read_parquet("cells.parquet")
    around = cKDTree(base.xyz(K.lat, K.lon)).query_ball_point(base.xyz(A.lat, A.lon), km / base.EARTH)
    built, land = K.c0_built.values, (K.land - K.c0_water).values
    return np.array([built[i].sum() / max(1.0, land[i].sum()) for i in around])


def peers(A):
    """The best comparison among the squares of 5 km that the largest piece of the area lies in: rank, squares compared, density, cover."""
    P = pd.read_parquet("parts.parquet")
    P = P[P.grp.isin(A.grp)]
    P = P.loc[P.groupby("grp").km2.idxmax()]
    K = pd.read_parquet("squares.parquet")
    squares = {t: g.set_index(["i", "j"]) for t, g in K[K.tile.isin(P.tile)].groupby("tile")}
    corner, best = {}, {}
    for r in P.itertuples():
        g = squares.get(r.tile)
        if g is None:
            continue
        if r.tile not in corner:
            corner[r.tile] = np.load(f"scan/{r.tile}.npz")["tf"]
        a, _, c, _, q, f = corner[r.tile]
        for i in range(int((r.y1 - f) / q // 128), int((r.y0 - f) / q // 128) + 1):
            for j in range(int((r.x0 - c) / a // 128), int((r.x1 - c) / a // 128) + 1):
                if (i, j) not in g.index:
                    continue
                k = g.loc[(i, j)]
                rank = k["r_" + r.fam]
                if rank == rank and (r.grp not in best or rank / k["n"] < best[r.grp][0] / best[r.grp][1]):
                    best[r.grp] = (int(rank), int(k["n"]), int(k["dens"]), k["cover"])
    return [best.get(g) for g in A.grp]


def new_plants(A):
    """True where a plant or mine that started since 2019 or is being built lies on the area or within 1 km of it."""
    g = pd.read_parquet("register.parquet")
    new = (g.start >= 2019) & g.state.isin(["operating", "construction", "mothballed"]) | (g.state == "construction")
    g = g[g.exact & new & ~g.what.isin(["wind farm", "solar park", "biomass plant", "oil or gas field"])]
    c = np.maximum(0.2, np.cos(np.radians(A.lat)))
    boxes = shapely.STRtree(shapely.box(A.w - 0.009 / c, A.s - 0.009, A.e + 0.009 / c, A.n + 0.009))
    j = boxes.query(shapely.points(g.lon.values, g.lat.values), predicate="intersects")[1]
    j = j[((A.e - A.w) * 111 * c).values[j] < 25]  # in a very large box a plant says nothing about the change
    return np.isin(np.arange(len(A)), j)


if __name__ == "__main__":
    A = pd.read_parquet("areas.parquet")
    A = A[A.lat < 78].reset_index(drop=True)
    big = A[A.km2 >= A.fam.map(SMALLEST)].copy()
    big["near"] = near(big)
    big["rare"] = [p[0] / p[1] if p else np.nan for p in peers(big)]
    big["g"] = np.where((big.fam == "built") & (big.near < 0.02), "open", big.fam)
    first = set()
    for kind, (largest, rarest) in NUMBER.items():
        q = big[big.g == kind]
        top = q.nlargest(largest, "km2")
        first |= set(top.grp) | set(q.drop(top.index).nsmallest(rarest, "rare").grp)
    # added after the test with known projects had shown what was missing
    more = set(big.grp[(big.fam == "built") & ((big.g == "open") | (big.rare <= 0.003) | (big.km2 >= 4.5))])
    sites = A[A.fam.isin(["built", "bare", "water"]) | (A.fam == "trees") & (A.km2 < 60)].reset_index(drop=True)
    more |= set(sites.grp[new_plants(sites)])
    A = A[A.grp.isin(first | more)].copy()
    A["more"] = ~A.grp.isin(first)
    A.index = A.grp.values  # the number of the area is the number of the find
    A.to_parquet("chosen.parquet")
    print(len(A), "areas chosen,", int(A.more.sum()), "of them by the added rules")
