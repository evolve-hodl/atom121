"""Crops: data for the yield model and measurements per growing region for the map."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from atom.analysis import crop_yield
from atom.sources import cropland, geodata


def _weather_mean(s: tuple) -> pd.DataFrame:
    """Mean of three points. Heat is counted afterwards, which dampens outliers at single points."""
    return pd.concat([cropland.weather(*p) for p in crop_yield.points(s)]).groupby(level=0).mean()


def market_data(k: str) -> tuple[pd.DataFrame, dict, dict]:
    m = crop_yield.MARKETS[k]
    ert = cropland.ibge() if m["source"] == "ibge" else cropland.usda(m["source"])
    ert = ert[ert["state"].isin(m["states"]) & (ert["year"] >= 1984)].reset_index(drop=True)
    return ert, {st: cropland.plants(m["country"], s[0], m["mask"]) for st, s in m["states"].items()}, {st: _weather_mean(s) for st, s in m["states"].items()}


# ------------------------------------------------------------------ Growing regions for the map
CONFIG = Path(__file__).resolve().parent.parent / "config" / "crops.yaml"
CROP = {"MAIZ": "Corn", "SOYB": "Soybeans", "WHEA": "Wheat", "RICE": "Rice", "SUGC": "Sugar cane", "OILP": "Oil palm"}
COMPARISON_YEARS = 20


def region_list() -> list[dict]:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["regions"]


def series_map(r: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    number = cropland.province_number(r["country"], r["search"]) if r.get("search") else r["province"]
    return cropland.plants(r["country"], number, r["crop"]), cropland.weather(*r["point"])


def _rank(value: float, earlier: pd.Series) -> float | None:
    """Share of comparison years that were worse, in percent. 50 = average year."""
    f = earlier.dropna()
    return None if pd.isna(value) or len(f) < 12 else round(100 * float((f < value).mean() + 0.5 * (f == value).mean()), 0)


def measurements(r: dict) -> dict:
    """Current plant condition, rain and soil moisture against the same season of the last 20 years."""
    p, w = series_map(r)
    last = p.dropna(subset=["vhi"]).iloc[-1]
    j, wo = int(last["year"]), int(last["week"])
    # Mean over 4 weeks, so that one cloudy week does not decide
    four = p[p["week"].between(wo - 3, wo)].groupby("year")["vhi"].mean()
    day = w["rain"].dropna().index[-1]

    def window(year, column, kind):
        end = pd.Timestamp(year, day.month, min(day.day, 28))
        t = w.loc[end - pd.Timedelta(days=89):end, column]
        return getattr(t, kind)() if t.notna().sum() > 75 else np.nan
    years = range(day.year - COMPARISON_YEARS, day.year)
    rain, ground = pd.Series({y: window(y, "rain", "sum") for y in years}), pd.Series({y: window(y, "ground", "mean") for y in years})
    rain_now, soil_now = window(day.year, "rain", "sum"), window(day.year, "ground", "mean")
    comparison = four[(four.index >= j - COMPARISON_YEARS) & (four.index < j)]
    month = pd.Timestamp.fromisocalendar(j, min(wo, 52), 4).month
    plants_until = pd.Timestamp(j, 1, 1) + pd.Timedelta(days=7 * wo - 1)  # NOAA counts weeks from 1 January
    return {"vhi": round(float(four[j]), 0), "vhi_rank": _rank(four[j], comparison), "vhi_mean": round(float(comparison.mean()), 0), "week": f"{j}, week {wo}",
            "rain": round(float(rain_now), 0), "rain_percent": round((rain_now / rain.mean() - 1) * 100, 0), "rain_rank": _rank(rain_now, rain),
            "soil_rank": _rank(soil_now, ground), "weather_until": str(day.date()), "plants_until": str(plants_until.date()), "season": month in r["season"]}


def build_region_map() -> list[str]:
    """Write GeoJSON for the map. Returns the names of the regions that failed."""
    points, failed = [], []
    for r in region_list():
        try:
            m = measurements(r)
        except Exception as e:
            print(f"[crops] {r['name']}: {e!r}")
            failed.append(r["name"])
            continue
        la, lo = r["point"]
        points.append(geodata._point(lo, la, {"id": r["name"], "name": f"{r['name']}, {CROP[r['crop']]}", "crop": CROP[r["crop"]], **m,
                                               # Colour on the map: rank centred on the middle. Grey outside the season
                                               "color": None if m["vhi_rank"] is None or not m["season"] else (m["vhi_rank"] - 50) * 0.8}))
    geodata._write("cropland", points)
    return failed


def season_comparison(r: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Last 12 months against the average of the 20 years before: plant condition per week, cumulative rain."""
    p, w = series_map(r)
    p = p.dropna(subset=["vhi"]).copy()
    p["date"] = pd.to_datetime(p["year"].astype(str) + "-01-01") + pd.to_timedelta((p["week"] - 1) * 7 + 6, unit="D")
    end = p["date"].iloc[-1]
    current = p[p["date"] > end - pd.Timedelta(days=364)]
    earlier = p[(p["date"] <= end - pd.Timedelta(days=364)) & (p["date"] > end - pd.Timedelta(days=364 + 365 * COMPARISON_YEARS))]
    medium = earlier.groupby("week")["vhi"].mean()
    pf = pd.DataFrame({"current": current["vhi"].to_numpy(), "medium": medium.reindex(current["week"]).to_numpy()}, index=current["date"])
    rain = w["rain"].dropna()
    day = rain.index[-1]
    r1 = rain[rain.index > day - pd.Timedelta(days=365)]
    f = rain[(rain.index <= day - pd.Timedelta(days=365)) & (rain.index > day - pd.Timedelta(days=365 * (COMPARISON_YEARS + 1)))]
    per_day = f.groupby([f.index.month, f.index.day]).mean()
    m = pd.Series([per_day.get((d.month, d.day), np.nan) for d in r1.index], index=r1.index).ffill()
    return pf, pd.DataFrame({"current": r1.cumsum(), "medium": m.cumsum()})
