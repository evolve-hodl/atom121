"""Gebäudefläche (Wohnen und Nicht-Wohnen) und Bevölkerung aus dem Global Human Settlement Layer der EU.

100 m genau, alle 5 Jahre ab 1975, weltweit, ohne Konto. Lizenz CC BY 4.0 (Europäische Union, GHSL R2023A).
Gelesen wird nur der Ausschnitt um den Ort, direkt aus den Kachel-Archiven.

Gebäudefläche heißt hier: Grundfläche der Dächer, ohne Straßen und Parkplätze. "Nicht-Wohnen" sind Industrie, Handel,
Lager, Büros und Ähnliches. Die EU leitet alles aus Landsat- und Sentinel-2-Bildern ab, es ist also selbst geschätzt.
VEREINFACHUNG: Die Jahre zwischen den Bildständen sind von der EU hochgerechnet. 2020 ist deshalb nur ein Trendwert,
2025 und 2030 sind reine Vorhersagen und werden nicht benutzt.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform, transform_bounds
from rasterio.windows import from_bounds

from atom import cache
from atom.quellen.satellit import GDAL_ENV, bbox_um_punkt

BASIS = "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/"
JAHRE = [2000, 2010, 2020]  # der Server der EU ist langsam, jedes Jahr mehr kostet pro Ort etwa eine Minute
PRODUKTE = {"gebaeude": ("GHS_BUILT_S_GLOBE_R2023A", "GHS_BUILT_S_E{jahr}_GLOBE_R2023A_54009_100"),
            "nicht_wohnen": ("GHS_BUILT_S_GLOBE_R2023A", "GHS_BUILT_S_NRES_E{jahr}_GLOBE_R2023A_54009_100"),
            "einwohner": ("GHS_POP_GLOBE_R2023A", "GHS_POP_E{jahr}_GLOBE_R2023A_54009_100")}


def kachel(lat: float, lon: float) -> str:
    (x,), (y,) = transform("EPSG:4326", "ESRI:54009", [lon], [lat])
    return f"R{int((9_000_000 - y) // 1_000_000) + 1}_C{int((x + 18_041_000) // 1_000_000) + 1}"


def ausschnitt(ordner: str, name: str, bbox) -> np.ndarray:
    """Fenster in Grad aus einem GHSL-Produkt lesen. Liegt es über einer Kachelgrenze, werden die Teile zusammengezählt."""
    lon0, lat0, lon1, lat1 = bbox
    kacheln = {kachel(a, b) for a in (lat0, lat1) for b in (lon0, lon1)}
    teile = []
    with rasterio.Env(**GDAL_ENV):
        for k in sorted(kacheln):
            datei = f"{name}_V1_0_{k}"
            with rasterio.open(f"/vsizip//vsicurl/{BASIS}{ordner}/{name}/V1-0/tiles/{datei}.zip/{datei}.tif") as src:
                f = from_bounds(*transform_bounds("EPSG:4326", src.crs, *bbox, densify_pts=21), transform=src.transform)
                f = f.intersection(rasterio.windows.Window(0, 0, src.width, src.height)).round_offsets().round_lengths()
                a = src.read(1, window=f).astype(np.float64)
                a[(a == src.nodata) | (a < 0)] = 0
                teile.append(a.ravel())
    return np.concatenate(teile)


def _summe(produkt: str, jahr: int, bbox) -> float:
    ordner, name = PRODUKTE[produkt]
    return float(ausschnitt(ordner, name.format(jahr=jahr), bbox).sum())


def reihe(ort: dict) -> pd.DataFrame:
    """Je Jahr: Gebäudefläche Wohnen und Nicht-Wohnen (km²) und Einwohner im Ausschnitt."""
    key = cache.schluessel(round(ort["lat"], 4), round(ort["lon"], 4), ort["umkreis_km"])
    alt = cache.json_laden("ghsl", key)
    if alt and "gebaeude" in alt:  # frühere Ablageform
        d = {f"{p}_{j}": w for p, jahre in alt.items() for j, w in jahre.items()}
        cache.json_speichern("ghsl", key, d)
    bbox = bbox_um_punkt(ort["lat"], ort["lon"], ort["umkreis_km"])
    d = cache.sammeln("ghsl", key, {f"{p}_{j}": (lambda p=p, j=j: _summe(p, j, bbox)) for p in PRODUKTE for j in JAHRE})
    df = pd.DataFrame({p: {j: d[f"{p}_{j}"] for j in JAHRE} for p in PRODUKTE})
    return pd.DataFrame({"wohnen_km2": (df["gebaeude"] - df["nicht_wohnen"]).clip(lower=0) / 1e6, "gewerbe_km2": df["nicht_wohnen"] / 1e6, "einwohner": df["einwohner"]}).sort_index()
