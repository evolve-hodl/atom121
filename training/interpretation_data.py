"""Data for the backtest: residential and non-residential building area and population per US county. No training.

  .venv-train/bin/python training/interpretation_data.py     writes data/backtest/counties.csv

Sources: GHSL R2023A 1 km (EU, CC BY 4.0), county boundaries US Census Bureau (public domain).
"""
import sys
import time
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
from rasterio.features import rasterize
from rasterio.windows import from_bounds

W = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(W))
Z = W / "data/backtest"
BASE = "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/"


def fetch(url: str, target: Path) -> Path:
    """Download and continue at the same position after interruptions. The EU server is slow."""
    part = target.with_suffix(".part")
    for attempt in range(40):
        if target.exists():
            return target
        present = part.stat().st_size if part.exists() else 0
        try:
            with requests.get(url, stream=True, timeout=120, headers={"User-Agent": "Mozilla/5.0", **({"Range": f"bytes={present}-"} if present else {})}) as r:
                if r.status_code != 416:  # 416: nothing is missing any more
                    r.raise_for_status()
                    with open(part, "ab" if r.status_code == 206 else "wb") as f:
                        for b in r.iter_content(1 << 20):
                            f.write(b)
            part.rename(target)
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError) as e:
            print(f"{target.name}: attempt {attempt + 1}, {present >> 20} MB, {type(e).__name__}", flush=True)
            time.sleep(15)
    raise RuntimeError(f"{url} cannot be downloaded")


def per_county(file: str, counties: gpd.GeoDataFrame, scale_bar: float = 1.0) -> np.ndarray:
    with rasterio.open(file) as src:
        g = counties.to_crs(src.crs)
        f = from_bounds(*g.total_bounds, transform=src.transform).round_offsets().round_lengths()
        a = src.read(1, window=f).astype(np.float64)
        a[(a == src.nodata) | (a < 0)] = 0
        no = rasterize(zip(g.geometry, range(1, len(g) + 1)), out_shape=a.shape, transform=src.window_transform(f), dtype="int32")
    return np.bincount(no.ravel(), a.ravel(), len(g) + 1)[1:] * scale_bar


if __name__ == "__main__":
    Z.mkdir(parents=True, exist_ok=True)
    shp = fetch("https://www2.census.gov/geo/tiger/GENZ2020/shp/cb_2020_us_county_20m.zip", Z / "counties.zip")
    k = gpd.read_file(f"zip://{shp}")
    k = k[~k["STATEFP"].isin(["02", "15", "72"])].reset_index(drop=True)
    output = pd.DataFrame({"county": k["GEOID"], "name": k["NAME"], "state": k["STATEFP"], "land_km2": k["ALAND"] / 1e6})
    done = pd.read_csv(Z / "counties.csv", dtype={"county": str}) if (Z / "counties.csv").exists() else pd.DataFrame()
    for short, folder, name in (("buildings", "GHS_BUILT_S_GLOBE_R2023A", "GHS_BUILT_S_E{}_GLOBE_R2023A_54009_1000"), ("commercial", "GHS_BUILT_S_GLOBE_R2023A", "GHS_BUILT_S_NRES_E{}_GLOBE_R2023A_54009_1000"),
                               ("population", "GHS_POP_GLOBE_R2023A", "GHS_POP_E{}_GLOBE_R2023A_54009_1000")):
        for year in (2005, 2015):
            if f"{short}_{year}" in done and list(done["county"]) == list(output["county"]):
                output[f"{short}_{year}"] = done[f"{short}_{year}"]
                continue
            n = name.format(year)
            z = fetch(f"{BASE}{folder}/{n}/V1-0/{n}_V1_0.zip", Z / f"{n}.zip")
            tif = next(x for x in zipfile.ZipFile(z).namelist() if x.endswith(".tif"))
            output[f"{short}_{year}"] = per_county(f"/vsizip/{z}/{tif}", k, 1e-6 if short != "population" else 1.0)
            z.unlink()
            output.to_csv(Z / "counties.csv", index=False)
            print(n, "done", flush=True)
