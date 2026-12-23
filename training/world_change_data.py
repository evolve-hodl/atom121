"""Training data for one worldwide model of construction: new buildings, newly developed land and cleared land, 2018 against 2023.

  world_change_data.py [windows] [minutes]          builds windows until there are that many, or the time is up. Finished ones are kept.
  world_change_data.py reserve                       writes training/reserved_sites.json from the worldwide test (run on the Mac)

Needs no graphics card, so on Kaggle it runs in a session without one and uses none of the GPU hours.

Each window is 2.56 km on the app's own grid (256 x 256 pixels of 10 m) with three answers per pixel, 255 = unknown:
  building    Google Open Buildings 2.5D Temporal (CC BY 4.0): no building in 2018, one in 2023. Africa, South and Southeast Asia,
              Latin America only; elsewhere 255.
  developed   Impact Observatory annual land cover (CC BY 4.0): built area (class 7) in 2023 that was not built in 2018. Worldwide.
  cleared     Impact Observatory: trees, crops, rangeland or flooded vegetation in 2018, bare ground in 2023. Worldwide.
              Bare ground that is built on later counts as developed then; cleared is the early sign of a building site.
One Sentinel-2 image per year with its date and the sun's elevation and azimuth, and radar of both years where it exists.

Three quarters of the windows are moved to where the land cover shows the most new development nearby, one quarter is taken as it
comes, so that the model also sees places where nothing changes. Kept out of every window: the ten test countries, the Netherlands,
10 km around every place of the worldwide test (reserved_sites.json), and 30 km around the app's own places and the OSCD cities.
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.warp import reproject

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "training")]
from atom import watchlist  # noqa: E402
from atom.development import test_locations  # noqa: E402
from atom.sources import satellite as s  # noqa: E402
import new_buildings_data as nbd  # noqa: E402
import world_test as wt  # noqa: E402
from land_cover_data import CITIES, EXCLUDED  # noqa: E402

D = ROOT / "data/training/world_change"
RESERVED = ROOT / "training/reserved_sites.json"
YEARS = (2018, 2023)
SIZE, RADIUS = wt.SIZE, wt.RADIUS
QUIET = 0.25
BUILT, BARE = 7, 8
GREEN = [2, 4, 5, 11]  # trees, flooded vegetation, crops, rangeland
NO_DATA = [0, 10]  # no data, clouds


def reserve():
    """Every place the worldwide test uses or may still use, so that no training comes near it."""
    places = [(c[0], c[1]) for v in wt.candidates(np.random.default_rng(11)).values() for c in v]  # the same seed as world_test.py
    for p in (ROOT / "data/world_test").glob("*/*.npz"):
        d = np.load(p)
        places.append((float(d["lat"]), float(d["lon"])))
    places = sorted({(round(a, 4), round(b, 4)) for a, b in places})
    RESERVED.write_text(json.dumps({"countries": sorted(nbd.TEST_COUNTRIES | {"Netherlands"}), "km": 10, "places": places}))
    print(len(places), "places reserved")


def land_cover(lat, lon, year) -> np.ndarray:
    crs, t, _ = wt.grid(lat, lon)
    items = list(s.catalog().search(collections=["io-lulc-annual-v02"], intersects={"type": "Point", "coordinates": [lon, lat]}, datetime=f"{year}-01-01/{year}-12-31").items())
    items = [i for i in items if (i.properties.get("start_datetime") or i.properties["datetime"]).startswith(str(year))]  # never the neighbouring year
    if not items:
        raise LookupError("no land cover")
    a = np.zeros((SIZE, SIZE), np.uint8)
    with rasterio.Env(**s.GDAL_ENV), rasterio.open(items[0].assets["data"].href) as src:
        reproject(rasterio.band(src, 1), a, dst_transform=t, dst_crs=crs, resampling=Resampling.nearest)
    return a


def change(lat, lon) -> dict:
    old, new = (nbd.retry(lambda y=y: land_cover(lat, lon, y)) for y in YEARS)
    unknown = np.isin(old, NO_DATA) | np.isin(new, NO_DATA)
    developed = ((new == BUILT) & (old != BUILT)).astype(np.uint8)
    cleared = (np.isin(old, GREEN) & (new == BARE)).astype(np.uint8)
    developed[unknown], cleared[unknown] = 255, 255
    return {"developed": developed, "cleared": cleared}


BANDS = ("blue", "green", "red", "nir", "swir", "swir2")
READS = ThreadPoolExecutor(int(os.environ.get("ATOM_READS", 24)))  # single reads wait mostly on the network, so many run at once


def images(lat, lon, year):
    """One cloud-free image of the year with its date and sun (elevation, azimuth in degrees). The cloud masks (20 m, about 1 s each)
    of up to eight scenes are read at once and the clearest one is taken, so only one set of 10 m bands is downloaded."""
    sen = s.SENSORS["sentinel2"]
    box = s.bbox_around_point(lat, lon, RADIUS)
    scenes = s.find_scenes(lat, lon, year, "sentinel2", max_clouds=40, limit=20)[:8]

    def mask(item):
        raw = nbd.retry(lambda: s._read_window_area(item.assets[sen["mask"]].href, box, (SIZE, SIZE), Resampling.nearest))
        return s._keep_bright_roofs(s._mask_invalid(raw, "sentinel2"), raw)
    masks = list(READS.map(mask, scenes))
    shares = [1 - m.mean() for m in masks]
    if not scenes or max(shares) < 0.85:
        return None, [], None
    k = int(np.argmax(shares))
    item, invalid = scenes[k], masks[k]
    factor, offset = s._scaling(item, "sentinel2")
    raw = READS.map(lambda n: nbd.retry(lambda: s._read_window_area(item.assets[sen["bands"][n]].href, box, (SIZE, SIZE), Resampling.bilinear)).astype(np.float32), BANDS)
    out = []
    for r in raw:  # as load_scene
        v = r * factor + offset
        v[(r == 0) | invalid] = np.nan
        out.append(np.clip(v, -0.05, 1.5))
    p = item.properties
    sun = (90 - float(p.get("s2:mean_solar_zenith", np.nan)), float(p.get("s2:mean_solar_azimuth", np.nan)))
    return np.stack(out)[None].astype(np.float16), [item.datetime.date().isoformat()], np.array([sun])


def radar(lat, lon):
    """VV and VH in dB of both years: mean of two images per year from the orbit seen most often. 8 reads instead of up to 48."""
    box = s.bbox_around_point(lat, lon, RADIUS)
    found = {y: [i for i in s.catalog().search(collections=["sentinel-1-rtc"], intersects={"type": "Point", "coordinates": [lon, lat]}, datetime=f"{y}-01-01/{y}-12-31").items()
                 if {"vv", "vh"} <= set(i.assets)] for y in YEARS}
    count = lambda y, o: sum(i.properties["sat:relative_orbit"] == o for i in found[y])
    both = {i.properties["sat:relative_orbit"] for i in found[YEARS[0]]} & {i.properties["sat:relative_orbit"] for i in found[YEARS[1]]}
    if not both:
        return None
    o = max(both, key=lambda o: min(count(YEARS[0], o), count(YEARS[1], o)))
    picks = []
    for y in YEARS:
        items = sorted((i for i in found[y] if i.properties["sat:relative_orbit"] == o), key=lambda i: i.datetime)
        if len(items) < 2:
            return None
        picks += [(y, items[round(v * (len(items) - 1))], b) for v in (0.25, 0.75) for b in ("vv", "vh")]
    reads = list(READS.map(lambda q: nbd.retry(lambda: s._read_window_area(q[1].assets[q[2]].href, box, (SIZE, SIZE), Resampling.bilinear)).astype(np.float32), picks))
    out = []
    for k in range(2):
        a = np.stack(reads[4 * k:4 * k + 4]).reshape(2, 2, SIZE, SIZE)  # (image, band)
        a[a <= 0] = np.nan
        out.append(10 * np.log10(np.clip(np.nanmean(a, 0), 1e-4, 10)))
    r = np.stack(out)
    return r.astype(np.float16) if np.isfinite(r).mean() > 0.9 else None


def window(lat, lon, country, seed) -> str:
    done = D / "train" / f"{lat:.4f}_{lon:.4f}.npz"
    if done.exists():
        return "there"
    z = np.random.default_rng(seed)
    quiet = z.random() < QUIET
    if not quiet:  # move to the most new development among six nearby spots, at most 5 km away
        spots = [(lat, lon)] + [(lat + z.uniform(-0.045, 0.045), lon + z.uniform(-0.045, 0.045) / np.cos(np.radians(lat))) for _ in range(5)]
        scored = []
        for a, b in spots:
            try:
                scored.append(((change(a, b)["developed"] == 1).mean(), a, b))
            except Exception:
                continue
        if not scored:
            return "no land cover"
        best, lat, lon = max(scored)
        if best < 0.002:
            return "no development nearby"
        lat, lon = round(lat, 4), round(lon, 4)
        done = D / "train" / f"{lat:.4f}_{lon:.4f}.npz"
        if done.exists():  # built in an earlier session: neither load it again nor count it as new
            return "there"
    answer = change(lat, lon)
    b = nbd.retry(lambda: wt.open_buildings(lat, lon, YEARS))  # None = no map here. A failed download must not turn into "unknown" for good
    answer["building"] = b["building"] if b else np.full((SIZE, SIZE), 255, np.uint8)
    if (answer["developed"] == 1).mean() > 0.4:  # more than 40 % of 6.5 km² newly built in five years is almost always a land cover error
        return "implausible"
    if all((a != 255).mean() < 0.5 for a in answer.values()):
        return "answer mostly unknown"
    (before, d0, s0), (after, d1, s1) = images(lat, lon, YEARS[0]), images(lat, lon, YEARS[1])
    if before is None or after is None:
        return "clouds"
    sar = radar(lat, lon)
    tmp = done.with_suffix(".part")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, before=before, after=after, radar=sar if sar is not None else np.zeros((0,), np.float16), **answer,
                            dates_before=d0, dates_after=d1, sun_before=s0, sun_after=s1, years=YEARS, lat=lat, lon=lon, country=country, quiet=quiet)
    tmp.replace(done)
    return "quiet" if quiet else "construction"


def candidates(z) -> list[tuple]:
    r = json.loads(RESERVED.read_text())
    reserved = np.array(r["places"])
    own = np.array(EXCLUDED + [(o["lat"], o["lon"]) for o in watchlist.load_places() + test_locations()])
    km = lambda lat, lon, p: 111 * np.hypot(p[:, 0] - lat, (p[:, 1] - lon) * np.cos(np.radians(lat))).min()
    out, more, z2 = [], [], np.random.default_rng(22)
    for f in nbd.retry(lambda: requests.get(CITIES, timeout=(5, 90)).json())["features"]:
        (lon, lat), p = f["geometry"]["coordinates"][:2], f["properties"]
        if p.get("adm0name", "") in r["countries"] or p.get("pop_max", 0) < 50_000 or abs(lat) > 62:
            continue
        for k in range(7):  # the city, its edge, the country around it; from 3 on extra places, 3 per city are too few for 3000 windows
            g = z if k < 3 else z2
            rr, w = (0, 0) if k == 0 else (g.uniform(4, 25), g.uniform(0, 2 * np.pi))
            a, b = lat + rr * np.sin(w) / 111, lon + rr * np.cos(w) / (111 * np.cos(np.radians(lat)))
            # 15 km: the window may move up to 5 km, the reserved distance is 10 km
            if km(a, b, reserved) > r["km"] + 5 and km(a, b, own) > 30:
                (out if k < 3 else more).append((round(a, 4), round(b, 4), p.get("adm0name", "")))
    z.shuffle(out)
    z2.shuffle(more)
    return out + more  # the extra places come last, so the first ones keep their number and with it their random choices


def main():
    if "reserve" in sys.argv:
        return reserve()
    want = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    minutes = float(sys.argv[2]) if len(sys.argv) > 2 else 1e9
    (D / "train").mkdir(parents=True, exist_ok=True)
    t0, z = time.time(), np.random.default_rng(21)
    todo = candidates(z)
    have = len(list((D / "train").glob("*.npz")))
    print(len(todo), "places, already there:", have, flush=True)
    stats = {}

    def one(c, seed):
        if have >= want or time.time() - t0 > minutes * 60:
            return "skipped"
        return nbd.retry(lambda: window(*c, seed), 2)
    with ThreadPoolExecutor(int(os.environ.get("ATOM_THREADS", 16))) as pool:
        running = {pool.submit(one, c, i): c for i, c in enumerate(todo)}
        for f in as_completed(running):
            try:
                r = f.result()
            except Exception as e:
                r = type(e).__name__
            if r == "skipped":
                continue
            stats[r] = stats.get(r, 0) + 1
            have += r in ("quiet", "construction")
            if sum(stats.values()) % 20 == 0:
                print(f"{have} windows after {(time.time() - t0) / 60:.0f} min", stats, flush=True)
    print("done", len(list((D / "train").glob("*.npz"))), stats, flush=True)


if __name__ == "__main__":
    main()
