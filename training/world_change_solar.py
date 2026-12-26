"""New solar parks in the training windows of world_change_data.py. The land cover map calls them grassland, so the model would learn to overlook them.

  world_change_solar.py names solar.gpkg out.npz      names: a folder with the windows, or a text file with one window per line ("lat_lon.npz")

solar.gpkg: Global Renewables Watch (Microsoft, MIT licence, github.com/microsoft/global-renewables-watch), outlines of solar parks and the year they
were built. Needs geopandas or pyogrio with shapely, no graphics card, about a minute.

out.npz: names, solar (256 x 256 per window: 1 = built from 2019 to 2022, 255 = built in another year, 0 = none). Only windows with a solar park.
"""
import sys
from pathlib import Path

import numpy as np
import pyogrio
from rasterio.features import rasterize
from rasterio.warp import transform_bounds
from shapely import STRtree
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parent))
import world_test as wt  # noqa: E402

FIRST, LAST = 2019, 2022  # surely after the image of 2018 and before the one of 2023


def answer(name: str, parks, tree) -> np.ndarray:
    crs, grid, bounds = wt.grid(*map(float, name.removesuffix(".npz").split("_")))
    out = np.zeros((wt.SIZE, wt.SIZE), np.uint8)
    here = tree.query(box(*transform_bounds(crs, parks.crs, *bounds)))
    if len(here):
        some = parks.iloc[here].to_crs(crs)
        known = some.construction_year.between(FIRST, LAST)
        for part, value in ((some[~known], 255), (some[known], 1)):
            if len(part):
                rasterize(part.geometry, out=out, transform=grid, default_value=value)
    return out


def main():
    source, parks, out = Path(sys.argv[1]), pyogrio.read_dataframe(sys.argv[2], columns=["construction_year"]), Path(sys.argv[3])
    names = sorted(p.name for p in source.glob("*.npz")) if source.is_dir() else [line.split()[0] for line in source.read_text().splitlines() if line.strip()]
    tree = STRtree(parks.geometry.values)
    found = {n: a for n in names if (a := answer(n, parks, tree)).any()}
    np.savez_compressed(out, names=list(found), solar=np.stack(list(found.values())))
    print(f"{len(found)} of {len(names)} windows show a solar park, {sum((a == 1).any() for a in found.values())} of them a new one, {sum((a == 1).sum() for a in found.values())} pixels")


if __name__ == "__main__":
    main()
