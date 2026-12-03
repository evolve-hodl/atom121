"""El Niño / La Niña: Oceanic Niño Index (ONI) of the US weather service NOAA, no account.

Value = deviation of the sea temperature in the Pacific in °C (mean over 3 months).
From +0.5 it is called El Niño, from -0.5 La Niña, from 1.5 a strong event.
"""
from __future__ import annotations

import io

import pandas as pd
import requests

URL = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"
CENTER = {s: i + 1 for i, s in enumerate(["DJF", "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ"])}


def oni() -> pd.Series:
    text = requests.get(URL, headers={"User-Agent": "geo-private-tool/0.3"}, timeout=30)
    text.raise_for_status()
    df = pd.read_csv(io.StringIO(text.text), sep=r"\s+")
    df["date"] = pd.to_datetime(dict(year=df["YR"], month=df["SEAS"].map(CENTER), day=1))
    return df.set_index("date")["ANOM"].astype(float)
