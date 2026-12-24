"""Site search, step 2: one value per criterion for every square of 0.1 degree. Needs the downloads of 1_download.sh.

    python worldwide/locate/2_layers.py <folder with the downloads> [layer ...]

Every layer becomes <folder>/layer_<name>.npy, 1800 x 3600, row 0 at 90 degrees north, NaN where nothing is known.
"""
import glob
import heapq
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
from numba import njit
from rasterio import features
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from scipy import ndimage

D = Path(sys.argv[1])
H, W, GRID = 1800, 3600, from_origin(-180, 90, .1, .1)
LAT, LON = 90 - (np.arange(H) + .5) / 10, (np.arange(W) + .5) / 10 - 180
CELL_KM2 = (11.12 ** 2 * np.cos(np.radians(LAT)))[:, None]


def cells():
    z = np.load(D / "cells_0.1deg.npz")
    return {k: z[k] for k in z.files}


def grid(values, z, fill=np.nan):
    a = np.full((H, W), fill, np.float32)
    a[z["row"], z["col"]] = values
    return a


def around(a, km):
    """Sum of a over all squares whose centre is within km. Distances are true at every latitude."""
    out, a = np.zeros((H, W)), np.nan_to_num(a.astype(float))
    dy = int(km // 11.12)
    sums = np.cumsum(np.pad(np.concatenate([a, a, a], 1), ((0, 0), (1, 0))), 1)
    for r in range(H):
        for k in range(-dy, dy + 1):
            if not 0 <= r + k < H:
                continue
            half = min(int(np.sqrt(max(0, km ** 2 - (k * 11.12) ** 2)) / (11.12 * max(.02, np.cos(np.radians(LAT[r]))))), W // 2 - 1)
            i = np.arange(W) + W
            out[r] += sums[r + k, i + half + 1] - sums[r + k, i - half]
    return out


# ---------------------------------------------------------------- development
def built():
    """Growth of built-up land in % a year around the square (about 30 km), inside 2018-2021 and 2022-2025, never across the new map version."""
    z = cells()
    b = np.stack([around(grid(z["built"][:, i], z, 0), 17) for i in range(8)])
    t = np.arange(4) - 1.5
    slope = [(b[s] * t[:, None, None]).sum(0) / 5 for s in (slice(0, 4), slice(4, 8))]
    level = b.mean(0)
    land = around(grid(z["land"], z, 0), 17)
    return np.where(level > np.maximum(1, .002 * land), 100 * np.mean(slope, 0) / np.maximum(level, 1e-6), np.nan)


def light():
    """Light at night, 2023-2025 against 2018-2020 in % a year, minus the change of the median lit square, which comes from the sensor."""
    a = []
    for y in range(2018, 2026):
        with rasterio.open(D / f"light{y}.tif") as r:
            full = np.zeros((H, W), np.float32)
            top, left = round((90 - r.bounds.top) * 10), round((r.bounds.left + 180) * 10)
            h, w = round((r.bounds.top - r.bounds.bottom) * 10), round((r.bounds.right - r.bounds.left) * 10)
            part = r.read(1, out_shape=(h, w), resampling=Resampling.average)
            full[max(0, top):top + h, max(0, left):left + w] = part[max(0, -top):, max(0, -left):][:H - max(0, top), :W - max(0, left)]
        a.append(around(np.maximum(full, 0), 17))
    old, new = np.mean(a[:3], 0), np.mean(a[5:], 0)
    n = around(np.ones((H, W)), 17)
    lit = (old / n > .5) & (np.abs(LAT)[:, None] < 60)
    pct = 100 * ((np.maximum(new, 1e-6) / np.maximum(old, 1e-6)) ** (1 / 5) - 1)
    return np.where(lit, pct - np.median(pct[lit]), np.nan)


def population():
    import geopandas as gpd
    k = gpd.read_file(D / "kontur.gpkg")
    c = k.geometry.centroid.to_crs(4326)
    a = np.zeros((H, W))
    np.add.at(a, (np.clip(((90 - c.y) * 10).astype(int), 0, H - 1), np.clip(((c.x + 180) * 10).astype(int), 0, W - 1)), k["population"].to_numpy())
    return a


def people():
    """People within about 25 km."""
    return around(np.load(D / "layer_population.npy"), 25)


# ---------------------------------------------------------------- nature and risk
def plains():
    """Share of the land in river plains (SHIFT). The water would go there. Dykes are not taken into account."""
    with rasterio.open(D / "floodplain.tif") as r:
        # Twelve by twelve samples in every square, read line by line because that is how the file is stored
        part = (np.arange(W * 12) + .5) / 120 - 180
        cols = np.floor((part - r.bounds.left) / r.transform.a).astype(int)
        inside = (cols >= 0) & (cols < r.width)
        a = np.zeros((H, W), np.float32)
        for i in range(H * 12):
            line = int((r.bounds.top - (90 - (i + .5) / 120)) / -r.transform.e)
            if 0 <= line < r.height:
                hit = np.zeros(W * 12, np.float32)
                hit[inside] = r.read(1, window=rasterio.windows.Window(0, line, r.width, 1))[0][cols[inside]] == 1
                a[i // 12] += hit.reshape(W, 12).mean(1) / 12
        covered = (LAT < r.bounds.top) & (LAT > r.bounds.bottom)
    z = cells()
    share = np.clip(grid(z["land"], z) / CELL_KM2, .05, 1)
    out = 100 * np.clip(a / share, 0, 1)
    out[~covered] = np.nan
    return out


def lowland():
    """Share of the land lower than 10 m above the sea, at most 100 km from it (Terrain Tiles, zoom 7, about 1 km).

    10 m is the usual limit for low coasts. The heights include roofs and trees, so 5 m would miss Amsterdam and Miami."""
    import concurrent.futures
    import io
    import urllib.request

    from PIL import Image
    z = cells()
    settled = np.zeros((H, W), bool)
    settled[z["row"], z["col"]] = z["built"].mean(1) > 0
    coast = around(np.isnan(grid(z["land"], z)), 100) > 0
    rows, cols = np.nonzero(settled & coast)
    y = lambda la: (1 - np.arcsinh(np.tan(np.radians(la))) / np.pi) / 2 * 128
    tiles = {(int(y(LAT[r] + s * .05)), int((LON[c] + 180 + t * .05) / 360 * 128) % 128) for r, c in zip(rows, cols) for s in (-1, 1) for t in (-1, 1)}
    shapes = [f["geometry"] for f in json.load(open(D / "ne_10m_land.geojson"))["features"]]
    dry = features.rasterize([(g, 1) for g in shapes], (H * 12, W * 12), transform=from_origin(-180, 90, 1 / 120, 1 / 120), dtype="uint8")
    low, all_ = np.zeros(H * W), np.zeros(H * W)

    def tile(t):
        ty, tx = t
        for k in range(5):
            try:
                p = np.asarray(Image.open(io.BytesIO(urllib.request.urlopen(f"https://elevation-tiles-prod.s3.amazonaws.com/terrarium/7/{tx}/{ty}.png", timeout=30).read())).convert("RGB")).astype(np.float32)
                break
            except Exception as e:
                if k == 4:
                    raise e
        height = p[..., 0] * 256 + p[..., 1] + p[..., 2] / 256 - 32768
        la = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * (ty + (np.arange(256) + .5) / 256) / 128))))
        lo = (tx + (np.arange(256) + .5) / 256) / 128 * 360 - 180
        land = dry[((90 - la) * 120).astype(int)][:, ((lo + 180) * 120).astype(int)] == 1
        cell = ((90 - la) * 10).astype(int)[:, None] * W + ((lo + 180) * 10).astype(int)[None]
        return cell[land], height[land] < 10
    with concurrent.futures.ThreadPoolExecutor(32) as pool:
        for cell, under in pool.map(tile, sorted(tiles)):
            all_ += np.bincount(cell, minlength=H * W)
            low += np.bincount(cell, weights=under, minlength=H * W)
    share = (100 * low / np.maximum(all_, 1)).reshape(H, W)
    return np.where(coast, share, 0)


def flood():
    """The larger of both shares: river plains or low land by the sea."""
    return np.maximum(np.load(D / "layer_plains.npy"), np.load(D / "layer_lowland.npy"))


def _quarter(a):
    """0.25 degree ERA5 grid (centres on whole quarters, 0 to 360 east) at the centres of the squares."""
    a = np.roll(a, 720, 1)
    rows, cols = (90 - LAT) / .25, (LON + 180) / .25
    return ndimage.map_coordinates(np.concatenate([a, a[:, :1]], 1), np.meshgrid(rows, cols, indexing="ij"), order=1)


def heat():
    return _quarter(np.load(D / "climate.npz")["hot"])


def cold():
    return _quarter(np.load(D / "climate.npz")["ice"])


def quake():
    """Quakes since 1950 that were probably felt as strong here (intensity VI or more), per 50 years.
    Averaged over 75 km, because the next quake rarely repeats the last one exactly.

    Intensity from magnitude and distance after Allen, Wald and Worden (2012), without the effect of the ground."""
    import pandas as pd
    q = pd.read_csv(glob.glob(str(D / "quakes/**/gem_globcat26.csv"), recursive=True)[0], low_memory=False, usecols=["year", "longitude", "latitude", "depth", "magnitude"])
    q = q[(q.year >= 1950) & (q.magnitude >= 5)].dropna()
    # Smaller quakes are only complete since about 1975
    q = q[(q.magnitude >= 6) | (q.year >= 1975)]
    out, last = np.zeros((H, W), np.float32), q.year.max()
    for y, lo, la, de, m in q.itertuples(index=False):
        near = 1 + .078 * np.exp(m - 5)
        def felt(r):
            return 2.085 + 1.428 * m - 1.402 * np.log(np.sqrt(r ** 2 + near ** 2)) + np.where(r > 50, .209 * np.log(np.maximum(r, 50) / 50), 0)
        reach = np.arange(0, 500, 5)
        ok = reach[felt(np.hypot(reach, max(de, 5))) >= 6]
        if not len(ok):
            continue
        km = ok[-1] + 5
        rows = np.arange(max(0, int((90 - la) * 10 - km / 11.12)), min(H, int((90 - la) * 10 + km / 11.12) + 1))
        dx = np.abs((LON - lo + 180) % 360 - 180)
        cols = np.where(dx * 111.2 * np.cos(np.radians(min(85, abs(la)))) <= km + 12)[0]
        d = np.hypot((LAT[rows, None] - la) * 111.2, dx[None, cols] * 111.2 * np.cos(np.radians(LAT[rows, None])))
        out[np.ix_(rows, cols)] += (felt(np.hypot(d, max(de, 5))) >= 6) * 50 / (last - (1950 if m >= 6 else 1975) + 1)
    return around(out, 75) / around(np.ones((H, W)), 75)


def storm():
    """Tropical cyclones with hurricane winds (64 knots) whose centre passed within 100 km, per 10 years, 1980 to 2024."""
    import pandas as pd
    s = pd.read_csv(D / "ibtracs.csv", low_memory=False, usecols=["SID", "SEASON", "LAT", "LON", "USA_WIND", "WMO_WIND"])
    for c in ("SEASON", "LAT", "LON", "USA_WIND", "WMO_WIND"):
        s[c] = pd.to_numeric(s[c], errors="coerce")
    s["wind"] = s.USA_WIND.fillna(s.WMO_WIND)
    s = s[(s.SEASON >= 1980) & (s.SEASON <= 2024)].dropna(subset=["LAT", "LON"])
    out = np.zeros((H, W), np.float32)
    for _, t in s.groupby("SID"):
        w, la, lo = t.wind.to_numpy(), t.LAT.to_numpy(), t.LON.to_numpy()
        if not np.nanmax(np.append(w, 0)) >= 64:
            continue
        hit = np.zeros((H, W), bool)
        for i in range(len(t)):
            j = min(i + 1, len(t) - 1)
            for f in (0, .25, .5, .75):
                if not (w[i] + (w[j] - w[i]) * f if np.isfinite(w[j]) else w[i]) >= 64:
                    continue
                y, x = la[i] + (la[j] - la[i]) * f, lo[i] + ((lo[j] - lo[i] + 180) % 360 - 180) * f
                rows = np.arange(max(0, int((90 - y) * 10) - 9), min(H, int((90 - y) * 10) + 10))
                n = int(9 / np.cos(np.radians(y))) + 1
                cols = np.arange(int((x + 180) * 10) - n, int((x + 180) * 10) + n + 1) % W
                d = np.hypot((LAT[rows, None] - y) * 111.2, ((LON[cols] - x + 180) % 360 - 180)[None] * 111.2 * np.cos(np.radians(y)))
                hit[np.ix_(rows, cols)] |= d <= 100
        out += hit
    return out / 4.5


def fire():
    """Share of the land that burns in an average year, 2011 to 2020, without the burning of harvested fields."""
    import netCDF4
    total = 0
    files = [f for f in glob.glob(str(D / "ba/**/BA20*.nc"), recursive=True) if 2011 <= int(Path(f).stem[2:6]) <= 2020]
    assert len(files) == 120, len(files)
    for f in files:
        with netCDF4.Dataset(f) as d:
            total = total + np.nan_to_num(np.squeeze(d["Total"][:]).filled(0)) - np.nan_to_num(np.squeeze(d["Crop"][:]).filled(0))
            lat = d["lat"][:]
    a = np.asarray(total) / 10
    if lat[0] < lat[-1]:
        a = a[::-1]
    z = cells()
    land = np.add.reduceat(np.add.reduceat(np.repeat(np.repeat(grid(z["land"], z, 0) / 25, 5, 0), 5, 1), np.arange(0, H * 5, 12.5).astype(int), 0), np.arange(0, W * 5, 12.5).astype(int), 1)
    share = 100 * np.clip(a / np.maximum(land, 30), 0, 1)
    return share[(np.arange(H) * .4 + .2).astype(int)][:, (np.arange(W) * .4 + .2).astype(int)].astype(np.float32)


def water():
    """Baseline water stress, class 0 to 4 (Aqueduct 4.0 in the SBTN layers). 5 = arid and hardly used."""
    import geopandas as gpd
    w = gpd.read_file(D / "water/sbtn_son_water_v2.shp")
    order = {"Low (<10%)": 0, "Low - Medium (10-20%)": 1, "Medium - High (20-40%)": 2, "High (40-80%)": 3, "Extremely High (>80%)": 4, "Arid and Low Water Use": 5}
    w["c"] = w.bws_label.map(order)
    w = w[w.c.notna()]
    return features.rasterize(zip(w.geometry, w.c), (H, W), fill=np.nan, transform=GRID, dtype="float32")


def air():
    """Fine dust (PM2.5) in µg/m³, average of 2020 to 2022."""
    import netCDF4
    out = []
    for f in sorted(glob.glob(str(D / "pm20*.nc"))):
        with netCDF4.Dataset(f) as d:
            a, lat, lon = np.ma.filled(d["PM25"][:], np.nan), d["lat"][:], d["lon"][:]
        g = np.full((H, W), np.nan, np.float32)
        g[np.ix_(np.clip(np.floor((90 - np.asarray(lat)) * 10 + 1e-3).astype(int), 0, H - 1), np.floor((np.asarray(lon) + 180) * 10 + 1e-3).astype(int) % W)] = a
        out.append(g)
    return np.mean(out, 0)


# ---------------------------------------------------------------- reach: minutes by road
GH, GW = 2160, 4320  # the grid of the road data, 5 arc minutes


def speeds():
    """km/h in each square of the road grid, from the best kind of road in it. Off the roads walking pace, on water a slow ship."""
    def read(name):
        return np.loadtxt(D / "grip" / name, skiprows=6, dtype=np.float32)
    land = read("grip4_area_land_km2.asc") > 0
    v = np.where(land, 5.0, 20.0)
    for kind, kmh in ((5, 25), (4, 40), (3, 55), (2, 70), (1, 100)):
        v[read(f"grip4_tp{kind}_dens_m_km2.asc") > (30 if kind == 1 else 0)] = kmh
    return v


@njit(cache=True)
def minutes(v, starts, limit):
    """Fastest way from the starts to every square (Dijkstra over eight neighbours)."""
    h, w = v.shape
    out = np.full(h * w, np.inf)
    heap = [(0.0, -1)]
    heap.pop()
    for s in starts:
        out[s] = 0
        heapq.heappush(heap, (0.0, s))
    while heap:
        t, i = heapq.heappop(heap)
        if t > out[i] or t > limit:
            continue
        r, c = i // w, i % w
        ew = 9.27 * np.cos((90 - (r + .5) / 12) * np.pi / 180)
        for dr in (-1, 0, 1):
            if not 0 <= r + dr < h:
                continue
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                j = (r + dr) * w + (c + dc) % w
                n = t + 30 * np.hypot(dr * 9.27, dc * ew) * (1 / v[r, c] + 1 / v[r + dr, (c + dc) % w]) * 1.2  # roads are longer than the straight line
                if n < out[j]:
                    out[j] = n
                    heapq.heappush(heap, (n, j))
    return out.reshape(h, w)


def reach(points):
    """Minutes to the nearest of the points (lat, lon) or of the marked squares of the road grid."""
    v = speeds()
    if isinstance(points, np.ndarray):
        starts = np.flatnonzero(points)
    else:
        starts = np.unique([min(GH - 1, int((90 - la) * 12)) * GW + int((lo + 180) * 12) % GW for la, lo in points])
    t = minutes(v, starts, 1500.0)
    rows, cols = (90 - LAT) * 12 - .5, (LON + 180) * 12 - .5
    t = np.minimum(t, 1500)
    return ndimage.map_coordinates(np.pad(t, ((1, 1), (1, 1)), mode="edge"), np.meshgrid(rows + 1, cols + 1, indexing="ij"), order=1).astype(np.float32)


def city():
    p = json.load(open(D / "places.geojson"))["features"]
    return reach([(f["properties"]["LATITUDE"], f["properties"]["LONGITUDE"]) for f in p if f["properties"]["POP_MAX"] >= 500_000])


def motorway():
    a = np.loadtxt(D / "grip/grip4_tp1_dens_m_km2.asc", skiprows=6, dtype=np.float32)
    return reach(a > 30)


def rail():
    shapes = [(f["geometry"], 1) for n in ("ne_10m_railroads", "ne_10m_railroads_north_america") for f in json.load(open(D / f"{n}.geojson"))["features"] if f["geometry"]]
    return reach(features.rasterize(shapes, (GH, GW), transform=from_origin(-180, 90, 1 / 12, 1 / 12), all_touched=True).astype(bool))


def port():
    p = json.load(open(D / "ne_10m_ports.geojson"))["features"]
    return reach([(f["geometry"]["coordinates"][1], f["geometry"]["coordinates"][0]) for f in p])


def airport():
    import pandas as pd
    a = pd.read_csv(D / "airports.csv", low_memory=False)
    a = a[(a.type == "large_airport") & (a.scheduled_service == "yes")]
    return reach(list(zip(a.latitude_deg, a.longitude_deg)))


LAYERS = [built, light, population, people, plains, lowland, flood, heat, cold, quake, storm, fire, water, air, city, motorway, rail, port, airport]
if __name__ == "__main__":
    for f in LAYERS:
        if len(sys.argv) == 2 or f.__name__ in sys.argv[2:]:
            a = f().astype(np.float32)
            assert a.shape == (H, W), (f.__name__, a.shape)
            np.save(D / f"layer_{f.__name__}.npy", a)
            print(f.__name__, "known", np.isfinite(a).mean().round(3), "quantiles", np.nanquantile(a, [.01, .25, .5, .75, .99]).round(2), flush=True)
