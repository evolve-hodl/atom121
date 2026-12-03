"""El Niño / La Niña: Oceanic Niño Index (ONI) der US-Wetterbehörde NOAA, ohne Konto.

Wert = Abweichung der Meerestemperatur im Pazifik in °C (Mittel über 3 Monate).
Ab +0,5 spricht man von El Niño, ab -0,5 von La Niña, ab 1,5 von einem starken Ereignis.
"""
from __future__ import annotations

import io

import pandas as pd
import requests

URL = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"
MITTE = {s: i + 1 for i, s in enumerate(["DJF", "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ"])}


def oni() -> pd.Series:
    text = requests.get(URL, headers={"User-Agent": "geo-private-tool/0.3"}, timeout=30)
    text.raise_for_status()
    df = pd.read_csv(io.StringIO(text.text), sep=r"\s+")
    df["datum"] = pd.to_datetime(dict(year=df["YR"], month=df["SEAS"].map(MITTE), day=1))
    return df.set_index("datum")["ANOM"].astype(float)
