"""A worldwide test for new construction, the same for every model.   world_test.py [sites per source] [minutes]

Every test site is a square of 2.56 km. For each site there are up to three Sentinel-2 images of the first and of the last year,
radar of both years where available, and two answers per pixel at 10 m:
  building   1 = new building, 0 = no new building, 255 = unknown,
             2 = new building on land that was already built up in the first year (Netherlands only, probably a replacement)
  developed  1 = newly developed land (also roads, car parks, cleared building sites), 0 = not, 255 = unknown
Not every source gives both answers. A source that does not know one leaves it at 255.

Sources, none of them made by this project's models:
  open_buildings  Google Open Buildings 2.5D Temporal (CC BY 4.0), 2018 against 2023, building only. Only in the ten countries that
                  are kept out of every training (TEST_COUNTRIES in new_buildings_data.py).
  netherlands     Dutch building register BAG (CC0) with the year of construction of every building, 2018 against 2023, building only.
                  The whole country is kept out of every training.
  usa             USGS LCMAP land cover (public domain), 2017 against 2021, developed only. Maryland, Pennsylvania, Delaware and
                  Virginia are left out because the building model was trained there.
Sites near the app's own places and near the OSCD cities are left out. RESERVED lists the areas that no training may use.
Finished sites are kept, so the script can be started again after a break.
"""
import faulthandler
import json
import signal
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import rasterio
import rasterio.windows
import requests
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from rasterio.vrt import WarpedVRT
from rasterio.warp import reproject, transform, transform_bounds, transform_geom

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "training")]
from atom import watchlist  # noqa: E402
from atom.development import test_locations  # noqa: E402
from atom.sources import satellite as s  # noqa: E402
import new_buildings_data as nbd  # noqa: E402
from land_cover_data import CITIES, EXCLUDED  # noqa: E402

D = ROOT / "data/world_test"
faulthandler.register(signal.SIGUSR1, all_threads=True)  # kill -USR1 shows where every thread waits
SIZE = 256
RADIUS = SIZE * 10 / 2000
NEW, NONE = nbd.NEW, nbd.NONE  # share of a 10 m pixel covered by a new building: from 0.35 new, below 0.12 not new
TILE_M = nbd.TILE * 10  # edge of a tile of the building map in metres
YEARS = {"open_buildings": (2018, 2023), "netherlands": (2018, 2023), "usa": (2017, 2021)}
CHESAPEAKE = [(-80.6, 36.5, -74.7, 42.3)]  # Maryland, Pennsylvania, Delaware, Virginia, roughly
RESERVED = {"countries": sorted(nbd.TEST_COUNTRIES | {"Netherlands"}), "note": "plus every site in data/world_test, 10 km around each"}
BAG = "https://service.pdok.nl/lv/bag/wfs/v2_0"
BUILT = {"Pand in gebruik", "Pand in gebruik (niet ingemeten)", "Verbouwing pand", "Sloopvergunning verleend"}


def grid(lat, lon):
    """The app's own pixel grid for a site: UTM, 10 m, SIZE x SIZE."""
    crs = s._grid(lat, lon)
    x0, y0, x1, y1 = transform_bounds("EPSG:4326", crs, *s.bbox_around_point(lat, lon, RADIUS), densify_pts=21)
    return crs, from_bounds(x0, y0, x1, y1, SIZE, SIZE), (x0, y0, x1, y1)


def images(lat, lon, year):
    """Up to three cloud-free images of the year, best first: (n, 6, SIZE, SIZE) float16 and their dates."""
    out, days = [], []
    for item in s.find_scenes(lat, lon, year, "sentinel2", max_clouds=40, limit=20)[:8]:
        # the cloud mask first: one small read instead of seven, and most cloudy scenes end here.
        # Reads are retried; a read that still fails stops the site, so it is not built from fewer images than it has.
        sen = s.SENSORS["sentinel2"]
        raw = nbd.retry(lambda: s._read_window_area(item.assets[sen["mask"]].href, s.bbox_around_point(lat, lon, RADIUS), (SIZE, SIZE), Resampling.nearest))
        if 1 - s._keep_bright_roofs(s._mask_invalid(raw, "sentinel2"), raw).mean() < 0.85:
            continue
        b = nbd.retry(lambda: s.load_scene(item, lat, lon, RADIUS, "sentinel2"))
        if b["meta"]["valid_share"] >= 0.85 and b["meta"]["date"] not in days:
            out.append(np.stack([b["bands"][n] for n in ("blue", "green", "red", "nir", "swir", "swir2")]).astype(np.float16))
            days.append(b["meta"]["date"])
        if len(out) == 3:
            break
    return (np.stack(out), days) if out else (None, [])


def orbits(lat, lon, years):
    seen = []
    for y in years:
        n = {}
        for i in s.catalog().search(collections=["sentinel-1-rtc"], intersects={"type": "Point", "coordinates": [lon, lat]}, datetime=f"{y}-01-01/{y}-12-31").items():
            n[i.properties["sat:relative_orbit"]] = n.get(i.properties["sat:relative_orbit"], 0) + 1
        seen.append(n)
    return sorted(set(seen[0]) & set(seen[1]), key=lambda o: -min(seen[0][o], seen[1][o]))


def radar_year(lat, lon, year, orbit, bbox):
    """As new_buildings_data.radar, but for this test's window size: mean of up to four images of one orbit, VV and VH in dB."""
    items = sorted((i for i in s.catalog().search(collections=["sentinel-1-rtc"], intersects={"type": "Point", "coordinates": [lon, lat]}, datetime=f"{year}-01-01/{year}-12-31").items()
                    if i.properties["sat:relative_orbit"] == orbit and {"vv", "vh"} <= set(i.assets)), key=lambda i: i.datetime)
    if len(items) < 3:
        return None
    stack = []
    for q in sorted({round(v * (len(items) - 1)) for v in (0.1, 0.37, 0.63, 0.9)}):
        a = np.stack([nbd.retry(lambda b=b: s._read_window_area(items[q].assets[b].href, bbox, (SIZE, SIZE), Resampling.bilinear)) for b in ("vv", "vh")]).astype(np.float32)
        a[a <= 0] = np.nan
        if np.isfinite(a).mean() > 0.95:
            stack.append(a)
    return 10 * np.log10(np.clip(np.nanmean(stack, 0), 1e-4, 10)) if len(stack) >= 2 else None


def radar(lat, lon, years):
    bbox = s.bbox_around_point(lat, lon, RADIUS)
    for o in orbits(lat, lon, years)[:3]:
        pair = [radar_year(lat, lon, y, o, bbox) for y in years]
        if all(p is not None for p in pair):
            return np.stack(pair).astype(np.float16)
    return None


def share_to_label(new, unclear=None):
    """Share of each pixel covered by new buildings -> 1, 0 or 255."""
    label = np.full(new.shape, 255, np.uint8)
    clear = (new < NONE) if unclear is None else (new < NONE) & (unclear < NONE)
    label[clear] = 0
    label[new >= NEW] = 1
    return label


# ---------------------------------------------------------------- answers per source

def building_map(lat, lon, year):
    """Building presence averaged to the site's 10 m pixels, NaN where the map has no data. None if there is no file near the site.
    Google exported the map area by area. A site can lie across several tiles, and where two areas meet every file only holds its own part,
    sometimes in the neighbouring UTM zone. So all files that touch the site are put together."""
    crs, to, (x0, y0, x1, y1) = grid(lat, lon)
    north, zone = divmod(crs.to_epsg() - 32600, 100)  # 0 and 1..60 in the north, 1 and 1..60 in the south
    total, count, files = np.zeros((SIZE, SIZE), np.float32), np.zeros((SIZE, SIZE), np.float32), 0
    for side in (0, -1, 1):
        epsg = 32600 + 100 * north + (zone - 1 + side) % 60 + 1
        a0, b0, a1, b1 = (x0, y0, x1, y1) if side == 0 else transform_bounds(crs, f"EPSG:{epsg}", x0, y0, x1, y1, densify_pts=21)
        for name in nbd.manifests().get(str(epsg), []):
            for (x, y), url in nbd.tiles(name.replace("2018_06_30", f"{year}_06_30")).items():
                if x >= a1 or x + TILE_M <= a0 or y - TILE_M >= b1 or y <= b0:
                    continue
                with rasterio.Env(**s.GDAL_ENV), rasterio.open("/vsicurl/" + url) as src:
                    if side == 0:  # same zone, so a plain window is enough
                        w = rasterio.windows.from_bounds(x0, y0, x1, y1, transform=src.transform)
                        m = src.read(3, window=w, out_shape=(SIZE, SIZE), resampling=Resampling.average, boundless=True, masked=True)
                    else:
                        with WarpedVRT(src, crs=crs, transform=to, width=SIZE, height=SIZE, resampling=Resampling.average) as v:
                            m = v.read(3, masked=True)
                known = ~np.ma.getmaskarray(m)
                total[known] += m.data[known]
                count += known
                files += 1
        if (count > 0).all():
            break
    return np.where(count > 0, total / np.maximum(count, 1), np.nan) if files else None


def open_buildings(lat, lon, years):
    old, new = (building_map(lat, lon, y) for y in years)
    if old is None or new is None:
        return None
    label = np.full(old.shape, 255, np.uint8)
    label[(np.abs(new - old) < 0.1) | ((old > NEW) & (new > NONE))] = 0
    label[(old < NONE) & (new > NEW)] = 1
    label[np.isnan(old) | np.isnan(new)] = 255
    return {"building": label}


def netherlands(lat, lon, years):
    crs, t, (x0, y0, x1, y1) = grid(lat, lon)
    rd = transform_bounds(crs, "EPSG:28992", x0, y0, x1, y1)
    features, start = [], 0
    while True:
        r = nbd.retry(lambda: requests.get(BAG, params={"service": "WFS", "version": "2.0.0", "request": "GetFeature", "typeName": "bag:pand", "outputFormat": "application/json",
                                                         "count": 1000, "startIndex": start, "bbox": ",".join(map(str, rd)) + ",urn:ogc:def:crs:EPSG::28992"}, timeout=(5, 120)).json())
        features += r["features"]
        if len(r["features"]) < 1000:
            break
        start += 1000
    if not features:
        return None
    fine = 10  # draw at 1 m, then average to 10 m

    def cover(keep):
        shapes = [(transform_geom("EPSG:28992", crs, f["geometry"]), 1) for f in features if keep(f["properties"])]
        if not shapes:
            return np.zeros((SIZE, SIZE), np.float32)
        m = rasterize(shapes, out_shape=(SIZE * fine, SIZE * fine), transform=t * t.scale(1 / fine), dtype="uint8")
        return m.reshape(SIZE, fine, SIZE, fine).mean((1, 3))
    built = lambda p: p.get("status") in BUILT and p.get("bouwjaar")
    new = cover(lambda p: built(p) and years[0] < p["bouwjaar"] < years[1])
    # finished in the first or the last year: the image may show it half built, so these pixels stay unknown
    unclear = cover(lambda p: built(p) and p["bouwjaar"] in years or p.get("status") in ("Bouw gestart", "Bouwvergunning verleend"))
    label = share_to_label(new, unclear)
    # The register keeps no demolished buildings, so a replacement looks like any new building. Impact Observatory's land
    # cover (CC BY 4.0, not made by this project) tells whether the land was already built up in the first year.
    label[(label == 1) & (built_before(lat, lon, years[0]) > 0.5)] = 2
    return {"building": label}


def built_before(lat, lon, year):
    """Share of each 10 m pixel that Impact Observatory's annual land cover shows as built area (class 7) in the year."""
    crs, t, _ = grid(lat, lon)
    items = list(s.catalog().search(collections=["io-lulc-annual-v02"], intersects={"type": "Point", "coordinates": [lon, lat]}, datetime=f"{year}-01-01/{year}-12-31").items())
    m = np.zeros((SIZE, SIZE), np.float32)
    with rasterio.Env(**s.GDAL_ENV), rasterio.open(items[0].assets["data"].href) as src:
        a = np.zeros((SIZE, SIZE), np.uint8)
        reproject(rasterio.band(src, 1), a, dst_transform=t, dst_crs=crs, resampling=Resampling.nearest)
    m[a == 7] = 1
    return m


def usa(lat, lon, years):
    crs, t, _ = grid(lat, lon)
    out = []
    for y in years:
        items = list(s.catalog().search(collections=["usgs-lcmap-conus-v13"], intersects={"type": "Point", "coordinates": [lon, lat]}, datetime=f"{y}-01-01/{y}-12-31").items())
        if not items:
            return None
        with rasterio.Env(**s.GDAL_ENV), rasterio.open(items[0].assets["lcpri"].href) as src:
            m = np.zeros((SIZE, SIZE), np.uint8)
            reproject(rasterio.band(src, 1), m, dst_transform=t, dst_crs=crs, resampling=Resampling.nearest)
        out.append(m)
    old, new = out
    label = np.where((new == 1) & (old != 1), 1, 0).astype(np.uint8)
    label[(old == 0) | (new == 0)] = 255
    return {"developed": label}


SOURCES = {"open_buildings": open_buildings, "netherlands": netherlands, "usa": usa}


# ---------------------------------------------------------------- sites

def candidates(z) -> dict[str, list[tuple]]:
    own = EXCLUDED + [(o["lat"], o["lon"]) for o in watchlist.load_places() + test_locations()]
    out = {k: [] for k in SOURCES}
    for f in nbd.retry(lambda: requests.get(CITIES, timeout=(5, 90)).json())["features"]:
        (lon, lat), p = f["geometry"]["coordinates"][:2], f["properties"]
        country = p.get("adm0name", "")
        if min(111 * np.hypot(lat - a, (lon - b) * np.cos(np.radians(lat))) for a, b in own) < 30:
            continue
        if country in nbd.TEST_COUNTRIES and p.get("pop_max", 0) > 50_000:
            source = "open_buildings"
        elif country == "United States of America" and -125 < lon < -66 and 24 < lat < 50 and not any(a <= lon <= c and b <= lat <= d for a, b, c, d in CHESAPEAKE):
            source = "usa"
        else:
            continue
        # city centre, edge and the country around it: places of every kind, chosen without looking at what changed
        for k in range(4 if source == "open_buildings" else 3):
            r, w = (0, 0) if k == 0 else (z.uniform(4, 25), z.uniform(0, 2 * np.pi))
            out[source].append((round(lat + r * np.sin(w) / 111, 4), round(lon + r * np.cos(w) / (111 * np.cos(np.radians(lat))), 4), country, ["centre", "edge", "outside"][min(k, 2)]))
    # the Netherlands: points anywhere on land, towns and countryside alike (points in the sea find no buildings and are skipped)
    out["netherlands"] = [(round(z.uniform(50.8, 53.4), 4), round(z.uniform(3.4, 7.1), 4), "Netherlands", "anywhere") for _ in range(400)]
    for v in out.values():
        z.shuffle(v)
    return out


def site(source, lat, lon, country, kind) -> str:
    done = D / source / f"{lat:.4f}_{lon:.4f}.npz"
    if done.exists():
        d = dict(np.load(done))
        if source == "netherlands" and int(d.get("version", 1)) < 2:
            d["building"], d["version"] = netherlands(lat, lon, YEARS[source])["building"], 2
            with open(done.with_suffix(".part"), "wb") as f:  # a file object, or numpy adds .npz to the name
                np.savez_compressed(f, **d)
            done.with_suffix(".part").replace(done)
            return "relabelled"
        return "there"
    years = YEARS[source]
    answer = SOURCES[source](lat, lon, years)
    if not answer:
        return "no answer here"
    building, developed = answer.get("building"), answer.get("developed")
    known = [a for a in (building, developed) if a is not None]
    if all((a != 255).mean() < 0.5 for a in known):
        return "answer mostly unknown"
    (before, days0), (after, days1) = images(lat, lon, years[0]), images(lat, lon, years[1])
    if before is None or after is None:
        return "clouds"
    sar = radar(lat, lon, years)
    empty = np.full((SIZE, SIZE), 255, np.uint8)
    tmp = done.with_suffix(".part")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, before=before, after=after, radar=sar if sar is not None else np.zeros((0,), np.float16),
                            building=building if building is not None else empty, developed=developed if developed is not None else empty,
                            dates_before=days0, dates_after=days1, years=years, version=2, lat=lat, lon=lon, country=country, kind=kind, source=source)
    tmp.replace(done)
    return "ok"


def main():
    per_source = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    minutes = float(sys.argv[2]) if len(sys.argv) > 2 else 1e9
    t0, z = time.time(), np.random.default_rng(11)
    for k in SOURCES:
        (D / k).mkdir(parents=True, exist_ok=True)
    (D / "reserved.json").write_text(json.dumps(RESERVED, indent=1))
    todo = candidates(z)
    have = {k: len(list((D / k).glob("*.npz"))) for k in SOURCES}
    print({k: len(v) for k, v in todo.items()}, "candidates, already there:", have, flush=True)
    stats = {}

    def one(k, c):
        # sources whose quota is full skip the rest of their places, without the others having to wait for a round to end
        if have[k] >= per_source or time.time() - t0 > minutes * 60:
            return "skipped"
        return nbd.retry(lambda: site(k, *c), 2)
    jobs = [(k, todo[k][i]) for i in range(max(map(len, todo.values()))) for k in SOURCES if i < len(todo[k])]
    with ThreadPoolExecutor(int(os.environ.get("ATOM_THREADS", 12))) as pool:
        running = {pool.submit(one, k, c): k for k, c in jobs}
        for n, f in enumerate(as_completed(running)):
            try:
                r = f.result()
            except Exception as e:
                r = type(e).__name__
                print("  ", running[f], repr(e)[:120], flush=True)
            if r != "skipped":
                stats[f"{running[f]}: {r}"] = stats.get(f"{running[f]}: {r}", 0) + 1
            have[running[f]] += r == "ok"
            if r != "skipped":
                print(f"{running[f]}: {r}  ->  {have} after {(time.time() - t0) / 60:.0f} min", flush=True)
    print("done", {k: len(list((D / k).glob("*.npz"))) for k in SOURCES}, stats, flush=True)


if __name__ == "__main__":
    main()
