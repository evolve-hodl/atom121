"""Nachtlicht pro Jahr, 2012 bis 2024, rund 500 m genau, weltweit, ohne Konto.

Messung: Satellit Suomi NPP (VIIRS), Jahresmittel der Earth Observation Group, Colorado School of Mines (VNL V2).
Bereitgestellt auf Zenodo, Datensatz 7750174, Lizenz CC BY 4.0.
Der Datensatz enthält auch 2000 bis 2011. Diese Jahre sind nur zurückgerechnet, nicht gemessen, und werden hier nicht benutzt.
Die Werte dienen nur dem Vergleich der Jahre an einem Ort. LED-Umrüstung kann Licht messbar senken, ohne dass weniger los ist.
"""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
import pandas as pd
import rasterio
import requests
from rasterio.windows import from_bounds

from atom import cache
from atom.quellen.satellit import GDAL_ENV, bbox_um_punkt

DATENSATZ = "https://zenodo.org/api/records/7750174"
AB = 2012


@lru_cache
def _dateien() -> dict[int, str]:
    d = cache.json_laden("nachtlicht", "dateien")
    if d is None:
        r = requests.get(DATENSATZ, timeout=40)
        r.raise_for_status()
        d = {}
        for f in r.json()["files"]:
            t = re.search(r"average_viirs.*_(\d{4})0101_", f["key"])
            if t and int(t[1]) >= AB:
                d[t[1]] = f["links"]["self"]
        cache.json_speichern("nachtlicht", "dateien", d)
    return {int(j): u for j, u in sorted(d.items())}


def _mittel(url: str, bbox) -> float:
    with rasterio.Env(**GDAL_ENV, CPL_VSIL_CURL_USE_HEAD="NO"), rasterio.open("/vsicurl/" + url) as src:
        a = src.read(1, window=from_bounds(*bbox, transform=src.transform), boundless=True, fill_value=0).astype(np.float64)
        a[(a == src.nodata) | (a < 0)] = 0
        return float(a.mean()) * src.scales[0]  # ab 2022 sind die Dateien anders skaliert


def reihe(ort: dict) -> pd.Series:
    """Mittlere Helligkeit im Ausschnitt je Jahr (nur untereinander vergleichbar)."""
    key = cache.schluessel(round(ort["lat"], 4), round(ort["lon"], 4), ort["umkreis_km"])
    bbox = bbox_um_punkt(ort["lat"], ort["lon"], ort["umkreis_km"])
    d = cache.sammeln("nachtlicht", key, {str(j): (lambda u=u: _mittel(u, bbox)) for j, u in _dateien().items()}, parallel=2)
    return pd.Series({int(j): w for j, w in d.items()}, name="nachtlicht").sort_index()
