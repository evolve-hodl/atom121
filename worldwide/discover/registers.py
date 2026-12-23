"""Step 4: published registers. They give names and kinds where the maps only say "built" or "bare", and the solar parks,
which the maps often take for fields, become areas of their own.

register.parquet       plants and mines with place, state and first year (Global Energy Monitor, CC BY 4.0)
solar_shapes.parquet   every solar field with its year of construction (Global Renewables Watch, MIT)
solar.parquet          parks with at least 1 km² of new panels since 2019, with their shape in the UTM zone they lie in
"""
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import base

# file: what, columns for name, state, first year, size, unit, link, accuracy of the position
TABLES = {
    "power-plants": (None, "plant_project_name", "status", "start_year", "capacity_mw", "MW", "gem_wiki_url", "location_accuracy"),
    "coal-mines": ("coal mine", "mine_name", "status", "opening_year", "capacity_mtpa", "Mt a year", "gem_wiki_page_eng", "location_accuracy"),
    "iron-ore-mines": ("iron ore mine", "asset_name_english", "operating_status", "start_date", None, "", "gem_wiki_page", "coordinate_accuracy"),
    "iron-steel-plants": ("steel plant", "plant_name_english", "plant_status", "start_date", "operating_crude_steel_capacity_ttpa", "thousand t of steel a year", "gem_wiki_page", "coordinate_accuracy"),
    "cement-plants": ("cement plant", "plant_name_english", "operating_status", "start_date", "cement_capacity_million_metric_tonnes_per_annum", "Mt a year", "gem_wiki_page", "coordinate_accuracy"),
    "chemical-plants": ("chemical plant", "plant_name_english", "operating_status", "start_date_year", "total_capacity_ttpa", "thousand t a year", "gem_wiki_page", "coordinates_accuracy"),
    "lng-terminals": ("LNG terminal", "terminalname", "status", "actualstartyear", "capacityinmtpa", "Mt a year", "wiki", "accuracy"),
    "coal-terminals": ("coal terminal", "coal_terminal_name", "status", "start_year", "capacity_mt", "Mt a year", "wiki_url", "location_accuracy"),
    "oil-gas-extraction": ("oil or gas field", "unit_name", "status", "production_start_year", None, "", "wiki_url_project", "location_accuracy"),
}
# word in the type of a power plant, first match counts
POWER = [("solar", "solar park"), ("wind", "wind farm"), ("hydro", "hydropower plant"), ("nuclear", "nuclear power plant"), ("coal", "coal power plant"),
         ("oil", "gas or oil power plant"), ("gas", "gas or oil power plant"), ("geo", "geothermal plant"), ("", "biomass plant")]


def plants():
    rows = []
    for file, (what, name, state, start, size, unit, url, accuracy) in TABLES.items():
        d = pd.read_parquet(f"sources/gem/{file}.parquet")
        column = lambda c: d[c] if c else pd.Series(np.nan, index=d.index)
        point = shapely.centroid(shapely.from_wkb(d.geometry.values))
        if what is None:
            what = d.type.astype(str).str.lower().map(lambda t: next(kind for word, kind in POWER if word in t)).values
        rows.append(pd.DataFrame(dict(
            what=what, name=column(name).astype(str).values, state=column(state).astype(str).str.lower().values,
            start=pd.to_numeric(column(start).astype(str).str.extract(r"((?:19|20)\d\d)")[0], errors="coerce").values,
            size=pd.to_numeric(column(size), errors="coerce").values, unit=unit, url=column(url).astype(str).values,
            exact=column(accuracy).astype(str).str.lower().str.contains("exact").values, lat=shapely.get_y(point), lon=shapely.get_x(point))))
    r = pd.concat(rows, ignore_index=True)
    return r[np.isfinite(r.lat) & np.isfinite(r.lon) & ~r.name.isin(["nan", "None", ""])]


def solar():
    degrees = gpd.read_file("sources/solar.gpkg").to_crs(4326)
    metres = degrees.to_crs(6933)  # equal area
    large = metres.area / 1e6 > 0.004
    degrees, metres = degrees[large].reset_index(drop=True), metres[large].reset_index(drop=True)
    degrees["geometry"] = shapely.make_valid(degrees.geometry.values)
    shapes = pd.DataFrame(dict(wkb=shapely.to_wkb(degrees.geometry.values), year=degrees.construction_year.values))
    # fields closer than 1 km to each other are one park
    a, b = shapely.STRtree(metres.geometry.values).query(metres.geometry.values, predicate="dwithin", distance=1000)
    degrees["park"] = connected_components(coo_matrix((np.ones(len(a)), (a, b)), (len(metres), len(metres))), directed=False)[1]
    degrees["km2"] = metres.area / 1e6
    new = degrees[degrees.construction_year >= 2019]
    size = new.groupby("park").km2.sum()
    rows = []
    for _, p in new[new.park.isin(size[size >= 1].index)].groupby("park"):
        point = p.geometry.iloc[p.km2.values.argmax()].representative_point()
        zone = int((point.x + 180) // 6) + 1
        epsg = (32600 if point.y >= 0 else 32700) + zone
        shape = shapely.union_all(shapely.make_valid(p.to_crs(epsg).geometry.values))
        rows.append(dict(tile=f"{zone:02d}{'N' if point.y >= 0 else 'M'}", epsg=epsg, fam="solar", lat=point.y, lon=point.x, km2=p.km2.sum(), wkb=shapely.to_wkb(shape),
                         **dict(zip(("x0", "y0", "x1", "y1"), shape.bounds)), **dict(zip("wsen", p.total_bounds)),
                         **{f"y{y}": p.km2[p.construction_year == y].sum() for y in base.YEARS[1:]}))
    return shapes, pd.DataFrame(rows).sort_values("km2", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    r = plants()
    r.to_parquet("register.parquet")
    print(len(r), "plants and mines")
    shapes, parks = solar()
    shapes.to_parquet("solar_shapes.parquet")
    parks.to_parquet("solar.parquet")
    print(len(shapes), "solar fields,", len(parks), "parks with new panels")
