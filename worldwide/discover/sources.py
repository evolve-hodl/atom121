"""Step 1: download what the scan needs besides the images, which are read in pieces from their servers (about 700 MB).

sources/tiles.txt            tiles of the yearly land cover maps, Impact Observatory (CC BY 4.0)
sources/embeddings.parquet   index of the yearly satellite embeddings, Google and Google DeepMind (CC BY 4.0)
sources/solar.gpkg           solar parks found in satellite images, Global Renewables Watch, Microsoft (MIT)
sources/gem/                 registers of power plants, mines and works, Global Energy Monitor (CC BY 4.0)
geo/                         countries and regions, Natural Earth (public domain); towns, GeoNames (CC BY 4.0)
"""
import json
import os
import re
import urllib.parse
import urllib.request

import geopandas as gpd
import pandas as pd
from shapely.geometry import shape

import base

MAPS = "https://io-10m-annual-lulc.s3.us-west-2.amazonaws.com/"
COOP = "https://s3.us-west-2.amazonaws.com/us-west-2.opendata.source.coop/"
EMBEDDINGS = COOP + "tge-labs/aef/v1/annual/aef_index.parquet"
SOLAR = "https://github.com/microsoft/global-renewables-watch/releases/download/v1.0/solar_all_2024q2_v1.gpkg"
EARTH = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/"
GEM = COOP + "portolan-mirrors/global-energy-monitor-catalog/"
REGISTERS = [
    "energy-transition/power-plants/power-plants",
    "coal/coal-mines/coal-mines",
    "coal/coal-terminals/coal-terminals",
    "heavy-industry/iron-ore-mines/iron-ore-mines",
    "heavy-industry/iron-steel-plants/iron-steel-plants",
    "heavy-industry/cement-plants/cement-plants",
    "heavy-industry/chemical-plants/chemical-plants",
    "oil-and-gas/lng-terminals/lng-terminals",
    "oil-and-gas/oil-gas-extraction/oil-gas-extraction",
]


def fetch(url, path):
    if not os.path.exists(path):
        print("loading", path, flush=True)
        urllib.request.urlretrieve(url, path + ".part")
        os.replace(path + ".part", path)
    return path


def tiles():
    """Names of the map tiles that exist for all eight years, without Antarctica and the far north (bands C, D, E and X)."""
    keys, after = set(), ""
    while after is not None:
        page = urllib.request.urlopen(f"{MAPS}?list-type=2" + (f"&continuation-token={urllib.parse.quote(after)}" if after else "")).read().decode()
        keys |= set(re.findall(r"<Key>(\w+)\.tif</Key>", page))
        after = m[1] if (m := re.search(r"<NextContinuationToken>(.+?)</NextContinuationToken>", page)) else None
    names = sorted({k.split("_")[0] for k in keys})
    return [n for n in names if n[-1] not in "CDEX" and all(f"{n}_{y}" in keys for y in base.YEARS)]


def embeddings():
    """Only the columns that say which file covers which place. The addresses in the index carry the name of the bucket."""
    d = pd.read_parquet(fetch(EMBEDDINGS, "sources/embeddings_full.parquet"), columns=["path", "year", "utm_zone", "utm_west", "utm_south", "utm_east", "utm_north"])
    d = d[d.year.isin([base.YEARS[0], base.YEARS[-1]])]
    return d.assign(path=d.path.str.replace("s3://us-west-2.opendata.source.coop/", "", regex=False)).reset_index(drop=True)


def units():
    """Countries and regions with the numbers that the world view uses (worldwide/1_regions.py counts them in the same order)."""
    regions = json.load(open("geo/ne_10m_admin_1_states_provinces.geojson"))["features"]
    countries = {f["properties"]["ADM0_A3"]: f["properties"] for f in json.load(open("geo/ne_10m_admin_0_countries.geojson"))["features"]}
    merged = {"AZE", "ESP", "FRA", "GBR", "ITA", "LVA", "MKD", "MLT", "PHL", "SVN"}  # hundreds of small units there, their groups are used instead
    short = {"People's Republic of China": "China", "United States of America": "United States", "The Bahamas": "Bahamas", "The Gambia": "Gambia",
             "Turkish Republic of Northern Cyprus": "Northern Cyprus", "Republic of the Congo": "Congo", "Democratic Republic of the Congo": "DR Congo",
             "Federated States of Micronesia": "Micronesia"}
    rows = []
    for f in regions:
        p = f["properties"]
        a3, code, name, group = p["adm0_a3"], p["adm1_code"], p["name_en"] or p["name"] or "", p.get("region") or ""
        if code in ("RUS-283", "RUS-5482") or p["name"] in ("Crimea", "Sevastopol"):
            a3 = "UKR"
        c = countries.get(a3) or {}
        long = c.get("NAME_EN", p["admin"])
        key, region = (f"{a3}-{group}", group) if a3 in merged and group else (f"{a3}-{code.split('-')[-1].strip('?')}{'' if name else 'x'}", name or "Minor islands")
        rows.append(dict(key=key, region=region, a3=a3, country=short.get(long, long), continent=c.get("CONTINENT"), sub=c.get("SUBREGION"), iso3=c.get("ISO_A3_EH"), geometry=shape(f["geometry"])))
    g = gpd.GeoDataFrame(rows, crs=4326)
    g["region_id"] = g.key.map({k: n for n, k in enumerate(dict.fromkeys(g.key), 1)})
    world = base.REPO / "static" / "world" / "world.json"
    if world.exists():
        known = {r["id"]: r["name"] for r in json.loads(world.read_text())["regions"]}
        wrong = [(i, n, known[i]) for i, n in zip(g.region_id, g.region) if i in known and known[i] != n]
        assert not wrong, f"the numbers of the regions do not fit those of the world view: {wrong[:3]}"
    return g


def towns():
    import geonamescache

    t = pd.DataFrame(geonamescache.GeonamesCache(min_city_population=500).get_cities().values())
    return t[["name", "latitude", "longitude", "population"]].sort_values("population", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    if not os.path.exists("sources/tiles.txt"):
        open("sources/tiles.txt", "w").write("\n".join(tiles()))
    embeddings().to_parquet("sources/embeddings.parquet")
    fetch(SOLAR, "sources/solar.gpkg")
    for r in REGISTERS:
        fetch(f"{GEM}{r}.parquet", f"sources/gem/{r.split('/')[-1]}.parquet")
    for name in ("ne_10m_admin_0_countries", "ne_10m_admin_1_states_provinces"):
        fetch(f"{EARTH}{name}.geojson", f"geo/{name}.geojson")
    units().to_parquet("geo/units.parquet")
    towns().to_parquet("geo/towns.parquet")
    print(len(open("sources/tiles.txt").read().split()), "tiles")
