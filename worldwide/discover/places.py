"""Country, region and nearest town for any point."""
import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import base

FIELDS = ["region_id", "region", "a3", "iso3", "country", "continent", "sub"]
# The published borders are off by up to a kilometre. For these finds the images show on which side they lie.
SIDE = [(39.3164, 47.1420, "AZE"), (46.6783, 82.8161, "CHN")]
WAY = ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"]


def places(lat, lon):
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    units = gpd.read_parquet("geo/units.parquet")
    points = gpd.GeoDataFrame(geometry=gpd.points_from_xy(lon, lat), crs=4326)
    found = gpd.sjoin(points, units, how="left", predicate="within")
    found = found[~found.index.duplicated()]
    sea = found.a3.isna()
    if sea.any():  # just off the coast: the nearest unit
        nearest = gpd.sjoin_nearest(points[sea].to_crs(3857), units.to_crs(3857), how="left")
        found.loc[sea, FIELDS] = nearest[~nearest.index.duplicated()][FIELDS]
    for a, o, a3 in SIDE:
        here = np.flatnonzero((np.abs(lat - a) < 0.02) & (np.abs(lon - o) < 0.02))
        if len(here):
            own = units[units.a3 == a3]
            for c in FIELDS:
                found.loc[found.index[here], c] = own.iloc[int(np.argmin(own.geometry.distance(points.geometry[here[0]])))][c]
    found = found[FIELDS].reset_index(drop=True)
    found.loc[(found.a3 == "RUS") & ((lon > 60) | (lon < 0)), "sub"] = "Northern Asia"
    found["sub"] = found["sub"].replace({"Seven seas (open ocean)": "the open ocean"})
    return found


def towns(lat, lon):
    """The town people would name: large ones count from further away."""
    T = pd.read_parquet("geo/towns.parquet")
    T = T[T.population >= 1000].reset_index(drop=True)
    d, i = cKDTree(base.xyz(T.latitude, T.longitude)).query(base.xyz(lat, lon), k=80)
    d = 2 * base.EARTH * np.arcsin(np.minimum(1, d / 2))
    weight = np.log10(T.population.values[i] + 300) - d / 18 - np.where(d > 60, np.log10(d / 60) * 2, 0)
    rows = np.arange(len(d))
    best = weight.argmax(1)
    town, km = T.iloc[i[rows, best]], d[rows, best]
    a, o = np.radians(town.latitude.values), np.radians(town.longitude.values)
    a2, o2 = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    angle = np.degrees(np.arctan2(np.sin(o2 - o) * np.cos(a2), np.cos(a) * np.sin(a2) - np.sin(a) * np.cos(a2) * np.cos(o2 - o))) % 360
    return pd.DataFrame(dict(t_name=town["name"].values, t_km=km.round(1), t_way=[WAY[int((g + 22.5) // 45) % 8] for g in angle], t_pop=town.population.values))
