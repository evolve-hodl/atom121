"""Construction sites outlined by people, as additional answers for newly developed land next to those of world_change_answers.py.

  world_change_sites.py ANNOTATIONS WINDOWS.txt OUT.npz

ANNOTATIONS  the folder "annotations" of the IARPA SMART Heavy Construction Dataset (Johns Hopkins University Applied Physics Laboratory, MIT licence,
             github.com/pubgeo/IARPA-SMART): outlines of large construction sites with their start and end, drawn by people from satellite images
WINDOWS      a text file with the training windows there are already, one per line ("lat_lon.npz")

Why: the land cover map calls a third of these sites newly developed. Two thirds lie on land that it already called built up in 2018, for example gaps
between houses, so the answers that map and combined model agree on hardly ever contain them.

What counts: work that started from 2019 to June 2022, so after every image of 2018 and before every one of 2023. Left open are sites that may have started
earlier, later or not at all, sites under 0.8 ha, other kinds of change (solar parks, roads, single houses, floods) and one pixel on each side of every
outline. Land outside the outlines gets no answer from here: most regions were not searched completely, so a site that is missing there says nothing.

The windows keep the distances of world_change_data.candidates() to every test place, to the places of the app and to the test countries.

OUT: names, lat, lon, country, ids (the sites that count as new in the window), sites (256 x 256 per window on the grid of world_test.py: 1 = new,
255 = open, 0 = nothing known)
"""
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from rasterio.features import rasterize
from rasterio.warp import transform_bounds, transform_geom
from scipy.ndimage import binary_dilation, binary_erosion

W = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(W), str(W / "training")]
from atom import watchlist  # noqa: E402
from atom.development import test_locations  # noqa: E402
from land_cover_data import EXCLUDED  # noqa: E402
import world_test as wt  # noqa: E402

FIRST, LAST = "2019-01-01", "2022-06-30"  # start of the work
COUNTRIES = {"AE": "United Arab Emirates", "BH": "Bahrain", "BO": "Bolivia", "BR": "Brazil", "CH": "Switzerland", "CL": "Chile", "CN": "China", "CO": "Colombia", "EC": "Ecuador", "ET": "Ethiopia",
             "ID": "Indonesia", "IN": "India", "KR": "South Korea", "KW": "Kuwait", "LT": "Lithuania", "MY": "Malaysia", "NG": "Nigeria", "NZ": "New Zealand", "PE": "Peru", "PH": "Philippines",
             "PY": "Paraguay", "QA": "Qatar", "RU": "Russia", "SA": "Saudi Arabia", "SN": "Senegal", "TH": "Thailand", "TR": "Turkey", "US": "United States of America", "UY": "Uruguay",
             "VE": "Venezuela", "VN": "Vietnam", "ZA": "South Africa"}
MOST = 120  # windows per country
RESERVED_KM, OWN_KM = 12, 30  # of the window's centre. 10 km around the test places, and the window reaches almost 2 km out


def value(status: str, start: str | None, end: str | None) -> int:
    """1 = new between the images of 2018 and 2023, 255 = cannot be told, 0 = was finished before 2018."""
    if end and end < "2018-01-01":
        return 0
    return 1 if status.startswith("positive") and status != "positive_excluded" and start and FIRST <= start <= LAST else 255


def load_site(path: Path) -> dict:
    parts = json.loads(path.read_text())["features"]
    site = next(f for f in parts if f["properties"]["type"] == "site")
    p, g = site["properties"], site["geometry"]
    rings = [ring for polygon in (g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]) for ring in polygon]
    lon, lat = np.array([v[:2] for ring in rings for v in ring]).T
    return {"id": p["site_id"], "region": p["region_id"], "value": value(p["status"], p["start_date"], p["end_date"]), "outline": g,
            "box": (lon.min(), lat.min(), lon.max(), lat.max()), "lat": (lat.min() + lat.max()) / 2, "lon": (lon.min() + lon.max()) / 2}


def load_sites(folder) -> list[dict]:
    files = sorted(Path(folder).glob("*/site_models/*.geojson"))
    with ProcessPoolExecutor() as pool:
        return [s for s in pool.map(load_site, files, chunksize=500) if s["value"]]


def km(lat, lon, places: np.ndarray) -> np.ndarray:
    return 111 * np.hypot(places[:, 0] - lat, (places[:, 1] - lon) * np.cos(np.radians(lat)))


def pick(sites: list[dict], there: np.ndarray, most: int, allowed, seed: int = 31) -> list[tuple]:
    """(lat, lon, country) of new windows, up to `most` per country. The regions of a country take turns, so that one city does not take all. In each region
    the window with the most sites comes first. A site is not always in the middle of its window, and windows do not overlap each other or those there
    are already. allowed(lat, lon) says whether a window may lie there."""
    z, regions = np.random.default_rng(seed), defaultdict(list)
    for s in sites:
        if s["value"] == 1:
            regions[s["region"]].append(s)
    queues = defaultdict(dict)
    for region, some in sorted(regions.items()):
        at, spots = np.array([(s["lat"], s["lon"]) for s in some]), []
        for s in some:
            lat, lon = round(s["lat"] + z.uniform(-0.006, 0.006), 4), round(s["lon"] + z.uniform(-0.006, 0.006) / np.cos(np.radians(s["lat"])), 4)
            if allowed(lat, lon):
                spots.append((int((km(lat, lon, at) < 1.1).sum()), lat, lon))
        if spots:
            queues[COUNTRIES[region[:2]]][region] = sorted(spots)
    out, taken = [], there
    for country, waiting in sorted(queues.items()):
        have = 0
        while waiting and have < most:
            for region in sorted(waiting):
                while waiting[region] and have < most:
                    _, lat, lon = waiting[region].pop()
                    if km(lat, lon, taken).min() > 3.7:  # the diagonal of a window
                        out.append((lat, lon, country))
                        taken, have = np.vstack([taken, (lat, lon)]), have + 1
                        break
                if not waiting[region]:
                    del waiting[region]
    return out


def answer(name: str, sites: list[dict]) -> tuple[np.ndarray, list[str]]:
    """The sites on the grid of one window, and which ones count as new there."""
    crs, grid, bounds = wt.grid(*map(float, name.removesuffix(".npz").split("_")))
    x0, y0, x1, y1 = transform_bounds(crs, "EPSG:4326", *bounds)
    new, unsure = np.zeros((2, wt.SIZE, wt.SIZE), bool)
    ids = []
    for s in sites:
        a, b, c, d = s["box"]
        if c < x0 or a > x1 or d < y0 or b > y1:
            continue
        inside = rasterize([transform_geom("EPSG:4326", crs, s["outline"])], out_shape=new.shape, transform=grid).astype(bool)
        unsure |= binary_dilation(inside, np.ones((3, 3)))
        if s["value"] == 1:
            core = binary_erosion(inside, np.ones((3, 3)), border_value=1)
            new |= core
            ids += [s["id"]] * bool(core.any())
    return np.where(new, 1, np.where(unsure, 255, 0)).astype(np.uint8), ids


def main():
    sites = load_sites(sys.argv[1])
    there = np.array([tuple(map(float, line.split()[0].removesuffix(".npz").split("_"))) for line in Path(sys.argv[2]).read_text().splitlines() if line.strip()])
    reserved = json.loads((W / "training/reserved_sites.json").read_text())
    tested = np.array(reserved["places"])
    own = np.array(EXCLUDED + [(o["lat"], o["lon"]) for o in watchlist.load_places() + test_locations()])
    middle = np.array([(s["lat"], s["lon"]) for s in sites])
    free = [s for s in sites if COUNTRIES.get(s["region"][:2]) not in reserved["countries"]]
    lat, lon, country = zip(*pick(free, there, MOST, lambda lat, lon: km(lat, lon, tested).min() > RESERVED_KM and km(lat, lon, own).min() > OWN_KM))
    names = [f"{a:.4f}_{b:.4f}.npz" for a, b in zip(lat, lon)]
    y, ids = zip(*(answer(n, [sites[k] for k in np.flatnonzero(km(a, b, middle) < 15)]) for n, a, b in zip(names, lat, lon)))  # the largest sites are several km wide
    y = np.stack(y)
    keep = (y == 1).any((1, 2))
    lat, lon, country, names, ids, y = (np.array(v)[keep] for v in (lat, lon, country, names, [" ".join(v) for v in ids], y))
    np.savez_compressed(sys.argv[3], names=names, lat=lat, lon=lon, country=country, ids=ids, sites=y)
    count = {str(c): int((country == c).sum()) for c in sorted(set(country), key=lambda c: -(country == c).sum())}
    print(f"{len(names)} windows with {len({v for w in ids for v in w.split()})} new sites, {(y == 1).mean():.2%} of the land new, {(y == 255).mean():.2%} open, {count}")


if __name__ == "__main__":
    main()
