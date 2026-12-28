"""Builds static/known/solar_parks.npz: outlines, years and names of the solar parks of the world, for atom/sources/solar_parks.py. No training.

  .venv/bin/python worldwide/solar_parks.py [FOLDER]      FOLDER keeps the downloads (about 420 MB), by default data/solar_parks_build

Three registers are laid over each other, because none of them is reliable on its own:
  outlines  Global Renewables Watch, Microsoft (MIT), found in satellite images until mid-2024. Outlines taken from OpenStreetMap are left out (ODbL)
  years     Global Facility-Level Solar Photovoltaic Inventory, Song and Feng 2026 (CC BY 4.0), a second scan of satellite images until 2024
  names     Global Solar Power Tracker of February 2026, Global Energy Monitor (CC BY 4.0), put together by people from reports. Rows that come from
            TransitionZero or wiki-solar are left out, their licences do not allow commercial use

An outline stays if at least one of the other two registers knows a park there. Every register keeps its own year. Which parks are new in a period is
decided in the app, where at least two of them have to agree.
"""
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "static" / "known" / "solar_parks.npz"
FOLDER = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "data" / "solar_parks_build"
SOURCES = {
    "outlines.gpkg": "https://github.com/microsoft/global-renewables-watch/releases/download/v1.0/solar_all_2024q2_v1.gpkg",
    "years.csv": "https://zenodo.org/api/records/18794231/files/global_pv_facility_inventory.csv/content",
    "names.parquet": "https://s3.us-west-2.amazonaws.com/us-west-2.opendata.source.coop/portolan-mirrors/global-energy-monitor-catalog/solar/solar.parquet",
}
R = 6378137.0
FIRST = 2017  # both scans of satellite images start here, so their 2017 means "2017 or before"
SIMPLER = 10  # metres that an outline may move when points are left out
SAME_PARK = 200  # metres between outlines of one park
NEAR_YEAR, NEAR_NAME = 100, 500  # metres between an outline and the entry of another register that means the same park. Reports are less exact


def fetch(name: str) -> Path:
    path = FOLDER / name
    if not path.exists():
        print("loading", name, flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(SOURCES[name], f"{path}.part")
        Path(f"{path}.part").replace(path)
    return path


def mercator(lon, lat):
    return shapely.points(np.radians(lon) * R, np.log(np.tan(np.pi / 4 + np.radians(lat) / 2)) * R)


def degrees(x, y):
    return np.degrees(x / R), np.degrees(2 * np.arctan(np.exp(y / R)) - np.pi / 2)


def outlines() -> pd.DataFrame:
    """shape: polygon in the units of the file (Mercator). scale: metres on the ground for one unit there."""
    g = gpd.read_file(fetch("outlines.gpkg"), layer="solar_all_2024q2", columns=["layer", "construction_year"])
    g = g[(g.layer != "osm") & ~shapely.is_missing(g.geometry.values) & ~shapely.is_empty(g.geometry.values)]
    shape = shapely.make_valid(g.geometry.values)
    scale = np.cos(np.radians(degrees(0, shapely.get_y(shapely.centroid(shape)))[1]))
    shape = shapely.simplify(shape, SIMPLER / scale)
    d = pd.DataFrame(dict(shape=shape, scale=scale, year=g.construction_year.values, km2=shapely.area(shape) * scale ** 2 / 1e6))
    a, b = shapely.STRtree(shape).query(shape, predicate="dwithin", distance=SAME_PARK / scale)
    d["park"] = connected_components(coo_matrix((np.ones(len(a)), (a, b)), (len(d), len(d))), directed=False)[1]
    return d


def nearest(d: pd.DataFrame, lon, lat, limit: float, m2=0) -> np.ndarray:
    """For every outline the number of the closest entry within `limit` metres, otherwise -1. An entry is a point, or a disc around it if its area is known:
    one entry can stand for a park of several outlines, with its point somewhere in between."""
    points, scale = mercator(lon, lat), np.cos(np.radians(lat))
    discs = shapely.buffer(points, np.sqrt(m2 / np.pi) / scale) if np.any(m2) else points
    i, j = shapely.STRtree(discs).query_nearest(d["shape"].values, max_distance=limit / d.scale.min())
    away, centre = (shapely.distance(d["shape"].values[i], v[j]) * d.scale.values[i] for v in (discs, points))
    order = np.lexsort((centre, i))  # discs can overlap, then the closest centre counts
    i, j, away = i[order], j[order], away[order]
    first = np.r_[True, i[1:] != i[:-1]] & (away <= limit)
    out = np.full(len(d), -1)
    out[i[first]] = j[first]
    return out


def plants() -> pd.DataFrame:
    """One row for every phase of a park that runs or is being built, with a position that its publisher calls exact."""
    e = pd.read_parquet(fetch("names.parquet"))
    e = e[~e.transitionzero_sourced & ~e.wikisolar_sourced & (e.location_accuracy == "exact") & e.status.isin(["operating", "construction"])]
    point = shapely.from_wkb(e.geometry.values)
    # The table has lost the hyphens of some names (FrankfurtOder), the address of the page about the same park still has them
    page, letters = e.wiki_url.map(lambda a: urllib.parse.unquote(a.rsplit("/", 1)[-1]).replace("_", " ")), lambda s: s.str.lower().str.replace(r"[\W_]+", "", regex=True)
    lost = page.str.contains("-") & ~e.project_name.str.contains("-") & (letters(page) == letters(e.project_name))
    name = e.project_name.where(~lost, page).str.normalize("NFKC").str.replace(r"\s+solar (?:farm|project|park|plant|power plant|power station)$", "", regex=True, case=False).str.strip()
    return pd.DataFrame(dict(place=e.gem_location_id.values, name=name.values, mw=e.capacity_mw.values, year=e.start_year.values, building=(e.status == "construction").values,
                             lon=shapely.get_x(point), lat=shapely.get_y(point))).reset_index(drop=True)


def main():
    d, other, p = outlines(), pd.read_csv(fetch("years.csv"), usecols=["latitude", "longitude", "year", "area_m2"]), plants()
    other = other[np.isfinite(other.latitude) & (other.area_m2 > 1000)].reset_index(drop=True)
    j = nearest(d, other.longitude.values, other.latitude.values, NEAR_YEAR, other.area_m2.values)
    d["year2"] = np.where(j >= 0, other.year.values[j], np.nan)
    j = nearest(d, p.lon.values, p.lat.values, NEAR_NAME)
    d["place"] = np.where(j >= 0, p.place.values[j], None)
    d = d[d.year2.notna() | d.place.notna()].reset_index(drop=True)
    named = d[d.place.notna()]  # what the reports count as one park is one, also with fields in between
    links = coo_matrix((np.ones(len(named)), (named.park, named.groupby("place").park.transform("first"))), (d.park.max() + 1,) * 2)
    d["park"] = connected_components(links, directed=False)[1][d.park]

    # A park can be built in several phases. The one that fits an outline is the one that is closest in time
    middle, phases = d[["year", "year2"]].mean(axis=1), p[p.year.notna()].groupby("place").year.apply(np.array)
    d["year3"] = [np.nan if q is None or q not in phases else phases[q][np.abs(phases[q] - m).argmin()] for q, m in zip(d.place, middle)]
    for c in ("year", "year2"):  # where the scans can only say "2017 or before", the reports may know better
        d[c] = np.where((d[c] <= FIRST) & (d.year3 <= FIRST), d.year3, d[c].clip(lower=FIRST))

    # Names and sizes, one entry for every place of the third register
    q = p.assign(ready=p.year.fillna(0)).sort_values("ready").groupby("place")
    names = q.agg(name=("name", "first"), mw=("mw", "sum"), lon=("lon", "first"), lat=("lat", "first"), last=("ready", "last"), building=("building", "any")).reset_index()
    number = pd.Series(names.index, names.place)
    d["name"] = d.place.map(number).fillna(-1).astype(int)
    names["outlined"] = names.index.isin(d.name)

    parts, owner = shapely.get_parts(d["shape"].values, return_index=True)
    polygon = shapely.get_type_id(parts) == 3
    parts, owner = parts[polygon], owner[polygon]
    rings, part = shapely.get_rings(parts, return_index=True)
    xy, ring = shapely.get_coordinates(rings, return_index=True)
    owner = owner[part]  # of every ring
    lon, lat = degrees(xy[:, 0], xy[:, 1])
    corner = pd.DataFrame(dict(o=owner[ring], lon=lon, lat=lat)).groupby("o").agg(["min", "max"])
    west, east, south, north = (corner[c][k].values for c in ("lon", "lat") for k in ("min", "max"))
    o = owner[ring]  # every point as whole metres from the south-western corner of its outline, stored as steps from one point to the next
    x, y = (lon - west[o]) * 111_320 * np.cos(np.radians(south[o])), (lat - south[o]) * 111_320
    x, y = (np.round(v).astype(np.int32) for v in (x, y))
    first = np.r_[True, ring[1:] != ring[:-1]]
    step = np.stack([np.where(first, v, np.diff(v, prepend=0)) for v in (x, y)])
    assert np.abs(step).max() < 2 ** 15 and len(corner) == len(d)
    year = np.stack([np.nan_to_num(d[c].values - 1950).clip(0, 255) for c in ("year", "year2", "year3")]).astype(np.uint8)  # 0 = unknown
    size = d.groupby("park").km2.transform("sum")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, west=west.astype(np.float32), east=east.astype(np.float32), south=south.astype(np.float32), north=north.astype(np.float32), year=year,
                        park=np.unique(d.park, return_inverse=True)[1].astype(np.int32), park_km2=size.values.astype(np.float32), name=d.name.values.astype(np.int32),
                        ring_owner=owner.astype(np.int32), ring_points=np.bincount(ring).astype(np.uint16), dx=step[0].astype(np.int16), dy=step[1].astype(np.int16),
                        plant_name=np.array("\n".join(names.name.str.replace("\n", " "))), plant_mw=names.mw.values.astype(np.float32), plant_lon=names.lon.values.astype(np.float32), plant_lat=names.lat.values.astype(np.float32),
                        plant_year=(names["last"].values - 1950).clip(0, 255).astype(np.uint8), plant_building=names.building.values, plant_outlined=names.outlined.values)
    print(f"{len(d):,} outlines of {d.park.nunique():,} parks, {d.km2.sum():,.0f} km², {(d.name >= 0).sum():,} with a name; {len(names):,} named plants, {(~names.outlined).sum():,} without an outline; {OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
