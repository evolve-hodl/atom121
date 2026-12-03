"""Daten für den Rückblick: Gebäudefläche Wohnen und Nicht-Wohnen, Einwohner und Nachtlicht je US-Landkreis. Kein Training.

  .venv-train/bin/python training/deutung_daten.py     schreibt daten/rueckblick/kreise.csv

Quellen: GHSL R2023A 1 km (EU, CC BY 4.0), VIIRS-Nachtlicht (Zenodo 7750174, CC BY 4.0), Kreisgrenzen US-Zensus (gemeinfrei).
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
Z = W / "daten/rueckblick"
BASIS = "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/"


def holen(url: str, ziel: Path) -> Path:
    """Herunterladen und nach Abbrüchen an derselben Stelle weitermachen. Der Server der EU ist langsam."""
    teil = ziel.with_suffix(".teil")
    for versuch in range(40):
        if ziel.exists():
            return ziel
        da = teil.stat().st_size if teil.exists() else 0
        try:
            with requests.get(url, stream=True, timeout=120, headers={"User-Agent": "Mozilla/5.0", **({"Range": f"bytes={da}-"} if da else {})}) as r:
                if r.status_code != 416:  # 416: es fehlt nichts mehr
                    r.raise_for_status()
                    with open(teil, "ab" if r.status_code == 206 else "wb") as f:
                        for b in r.iter_content(1 << 20):
                            f.write(b)
            teil.rename(ziel)
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError) as e:
            print(f"{ziel.name}: Versuch {versuch + 1}, {da >> 20} MB, {type(e).__name__}", flush=True)
            time.sleep(15)
    raise RuntimeError(f"{url} nicht ladbar")


def je_kreis(datei: str, kreise: gpd.GeoDataFrame, skala: float = 1.0) -> np.ndarray:
    with rasterio.open(datei) as src:
        g = kreise.to_crs(src.crs)
        f = from_bounds(*g.total_bounds, transform=src.transform).round_offsets().round_lengths()
        a = src.read(1, window=f).astype(np.float64)
        a[(a == src.nodata) | (a < 0)] = 0
        nr = rasterize(zip(g.geometry, range(1, len(g) + 1)), out_shape=a.shape, transform=src.window_transform(f), dtype="int32")
    return np.bincount(nr.ravel(), a.ravel(), len(g) + 1)[1:] * skala


if __name__ == "__main__":
    Z.mkdir(parents=True, exist_ok=True)
    shp = holen("https://www2.census.gov/geo/tiger/GENZ2020/shp/cb_2020_us_county_20m.zip", Z / "kreise.zip")
    k = gpd.read_file(f"zip://{shp}")
    k = k[~k["STATEFP"].isin(["02", "15", "72"])].reset_index(drop=True)
    aus = pd.DataFrame({"kreis": k["GEOID"], "name": k["NAME"], "staat": k["STATEFP"], "land_km2": k["ALAND"] / 1e6})
    fertig = pd.read_csv(Z / "kreise.csv", dtype={"kreis": str}) if (Z / "kreise.csv").exists() else pd.DataFrame()
    for kurz, ordner, name in (("gebaeude", "GHS_BUILT_S_GLOBE_R2023A", "GHS_BUILT_S_E{}_GLOBE_R2023A_54009_1000"), ("gewerbe", "GHS_BUILT_S_GLOBE_R2023A", "GHS_BUILT_S_NRES_E{}_GLOBE_R2023A_54009_1000"),
                               ("einwohner", "GHS_POP_GLOBE_R2023A", "GHS_POP_E{}_GLOBE_R2023A_54009_1000")):
        for jahr in (2005, 2015):
            if f"{kurz}_{jahr}" in fertig and list(fertig["kreis"]) == list(aus["kreis"]):
                aus[f"{kurz}_{jahr}"] = fertig[f"{kurz}_{jahr}"]
                continue
            n = name.format(jahr)
            z = holen(f"{BASIS}{ordner}/{n}/V1-0/{n}_V1_0.zip", Z / f"{n}.zip")
            tif = next(x for x in zipfile.ZipFile(z).namelist() if x.endswith(".tif"))
            aus[f"{kurz}_{jahr}"] = je_kreis(f"/vsizip/{z}/{tif}", k, 1e-6 if kurz != "einwohner" else 1.0)
            z.unlink()
            aus.to_csv(Z / "kreise.csv", index=False)
            print(n, "fertig", flush=True)
