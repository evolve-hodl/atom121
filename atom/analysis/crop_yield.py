"""Yield model: estimate yield per hectare from plant condition, rain, heat and soil moisture.

Structure
  1. Every state has a yield trend (better varieties, technology). The model only estimates the DEVIATION from it in percent.
  2. Features are deviations from what is usual in the same state: plant condition per part of the season, rain, hot days, soil moisture.
  3. Two simple methods are averaged: ridge regression and gradient boosting. Settings were fixed in advance, not chosen on the test.
Evaluation
  For every test year the model only learns from earlier years, including trend and averages. The cut-off date matches the USDA forecast.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# State: (NOAA number, latitude, longitude of the main growing area). Coordinates are approximate.
MARKETS = {
    "corn_usa": {
        "name": "Corn USA", "country": "USA", "mask": "MAIZ", "source": "corn", "unit": "bu/acre", "base": 30.0,
        "states": {"IA": (16, 42.0, -93.5), "IL": (14, 40.2, -89.2), "NE": (28, 41.1, -97.9), "MN": (24, 44.4, -95.0), "IN": (15, 40.4, -86.3), "OH": (36, 40.6, -83.6),
                    "SD": (42, 44.2, -97.5), "WI": (50, 43.3, -89.6), "MO": (26, 39.3, -93.0), "KS": (17, 38.9, -97.5), "MI": (23, 42.9, -84.6), "ND": (35, 46.9, -97.8), "KY": (18, 37.4, -87.6)},
        # Name: (first month/day, last month/day) up to the cut-off date
        "segments": {"may": ((5, 1), (5, 31)), "june": ((6, 1), (6, 30)), "july": ((7, 1), (7, 31)), "august": ((8, 1), (8, 31))},
        "cutoffs": {"1 August": (8, 1), "1 September": (9, 1)},
    },
    "soy_usa": {
        "name": "Soybeans USA", "country": "USA", "mask": "SOYB", "source": "soy", "unit": "bu/acre", "base": 30.0,
        "states": {"IL": (14, 40.2, -89.2), "IA": (16, 42.0, -93.5), "MN": (24, 44.4, -95.0), "IN": (15, 40.4, -86.3), "NE": (28, 41.1, -97.9), "OH": (36, 40.6, -83.6),
                    "MO": (26, 39.3, -93.0), "SD": (42, 44.2, -97.5), "ND": (35, 46.9, -97.8), "AR": (4, 35.0, -91.2), "KS": (17, 38.9, -97.5), "MI": (23, 42.9, -84.6), "WI": (50, 43.3, -89.6), "MS": (25, 33.6, -90.6)},
        "segments": {"may": ((5, 1), (5, 31)), "june": ((6, 1), (6, 30)), "july": ((7, 1), (7, 31)), "august": ((8, 1), (8, 31))},
        "cutoffs": {"1 August": (8, 1), "1 September": (9, 1)},
    },
    "soy_brazil": {
        "name": "Soybeans Brazil", "country": "BRA", "mask": "SOYB", "source": "ibge", "unit": "kg/ha", "base": 34.0,
        "states": {"MT": (11, -12.8, -55.8), "PR": (16, -24.4, -52.6), "RS": (21, -28.4, -53.4), "GO": (9, -17.6, -51.2), "MS": (12, -22.2, -54.6), "MG": (13, -18.9, -47.6), "BA": (5, -12.3, -45.6),
                    "SP": (25, -22.3, -49.6), "SC": (24, -26.9, -51.8), "TO": (27, -10.6, -48.2), "MA": (10, -8.0, -45.9)},
        # Harvest year: November and December belong to the previous year
        "segments": {"november": ((-11, 1), (-11, 30)), "december": ((-12, 1), (-12, 31)), "january": ((1, 1), (1, 31)), "february": ((2, 1), (2, 28))},
        "cutoffs": {"1 February": (2, 1), "1 March": (3, 1)},
    },
}
MIN_YEARS = 12      # the model needs at least this many years to learn
TREND_YEARS = 20    # how far back the yield trend reaches
FIRST_TEST_YEAR = 2006


def points(s: tuple) -> list[tuple[float, float]]:
    """Three weather points per state instead of one, so that a single thunderstorm does not decide."""
    _, la, lo = s
    return [(la, lo), (round(la + 0.6, 2), round(lo + 0.9, 2)), (round(la - 0.6, 2), round(lo - 0.9, 2))]


def _day(year: int, md: tuple[int, int]) -> pd.Timestamp:
    m, t = md
    return pd.Timestamp(year - 1, -m, t) if m < 0 else pd.Timestamp(year, m, t)


def features_of(market: dict, plants: dict[str, pd.DataFrame], weather: dict[str, pd.DataFrame], years: list[int], until: tuple[int, int]) -> pd.DataFrame:
    """One row per state and year. Only periods completed by the cut-off date `until` count."""
    rows = []
    for st in market["states"]:
        p, w = plants[st].copy(), weather[st]
        p["date"] = pd.to_datetime(p["year"].astype(str) + "-01-01") + pd.to_timedelta((p["week"] - 1) * 7 + 6, unit="D")
        p = p.set_index("date")
        for j in years:
            z = {"state": st, "year": j}
            for name, (a, b) in market["segments"].items():
                since, end = _day(j, a), _day(j, b)
                if end >= _day(j, until):
                    continue
                q, r = p[since:end], w[since:end]
                z[f"vci_{name}"], z[f"tci_{name}"] = q["vci"].mean(), q["tci"].mean()
                full = r["tmax"].notna().sum() >= 20
                z[f"rain_{name}"] = r["rain"].sum() if full else np.nan
                z[f"hot_days_{name}"] = (r["tmax"] - market["base"]).clip(lower=0).sum() if full else np.nan
                z[f"ground_{name}"] = r["ground"].mean() if full else np.nan
            rows.append(z)
    return pd.DataFrame(rows)


def _trend(years: np.ndarray, values: np.ndarray, target: int) -> float:
    """Straight line through the last 20 years. Robust against drought years: a second pass without the strongest outliers."""
    j, w = years[-TREND_YEARS:].astype(float), values[-TREND_YEARS:]
    k = np.polyfit(j, w, 1)
    rest = w - np.polyval(k, j)
    ok = np.abs(rest) <= 2 * np.std(rest) + 1e-9
    return float(np.polyval(np.polyfit(j[ok], w[ok], 1), target))


def _models():
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    return [Ridge(alpha=60.0), HistGradientBoostingRegressor(max_iter=120, learning_rate=0.04, max_leaf_nodes=6, min_samples_leaf=25, l2_regularization=5.0, random_state=0)]


def estimate(yields: pd.DataFrame, x: pd.DataFrame, year: int) -> pd.DataFrame | None:
    """Estimate for one year, learned from earlier years only. Columns: state, trend, model, individual methods."""
    earlier = yields[(yields["year"] < year) & yields["crop_yield"].notna()]
    if earlier["year"].nunique() < MIN_YEARS:
        return None
    columns = [c for c in x.columns if c not in ("state", "year")]
    parts, target = [], []
    for st, g in earlier.groupby("state"):
        g = g.sort_values("year")
        j, w = g["year"].to_numpy(), g["crop_yield"].to_numpy()
        xs = x[(x["state"] == st)].set_index("year")[columns]
        if year not in xs.index or len(j) < MIN_YEARS:
            continue
        # Trend per training year from the line through all earlier years, extrapolated to the target year
        k = np.polyfit(j.astype(float), w, 2 if len(j) > 18 else 1)
        center, scatter = xs.loc[xs.index < year].mean(), xs.loc[xs.index < year].std().replace(0, 1)
        n = (xs - center) / scatter
        t = n.reindex(j).assign(y=100 * (w / np.polyval(k, j.astype(float)) - 1), state=st, year=j)
        parts.append(t)
        target.append(n.loc[[year]].assign(state=st, trend=_trend(j, w, year)))
    if not target:
        return None
    t, z = pd.concat(parts).dropna(subset=["y"]), pd.concat(target)
    X, y, Z = t[columns].fillna(0).clip(-3, 3), t["y"].clip(-45, 35), z[columns].fillna(0).clip(-3, 3)
    v = [m.fit(X, y).predict(Z) for m in _models()]
    output = z[["state", "trend"]].reset_index(drop=True)
    output["ridge"], output["boosting"] = v
    output["deviation"] = np.mean(v, 0)
    output["model"] = output["trend"] * (1 + output["deviation"] / 100)
    return output


def national_total(st: pd.DataFrame, areas: pd.Series, column: str) -> float:
    """Area-weighted mean. The weight is the previous year's harvested area, which is already known at the cut-off date."""
    g = areas.reindex(st["state"]).to_numpy(float)
    ok = ~np.isnan(g)
    return float(np.average(st[column].to_numpy()[ok], weights=g[ok]))


def backtest(yields: pd.DataFrame, x: pd.DataFrame, until_year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Estimate every year as if it were back then. Result: national values and values per state."""
    rows, per_state = [], []
    for j in range(FIRST_TEST_YEAR, until_year + 1):
        s = estimate(yields, x, j)
        if s is None:
            continue
        prev_year = yields[yields["year"] == j - 1].set_index("state")["area"]
        actual = yields[yields["year"] == j].set_index("state")
        s["actual"] = actual["crop_yield"].reindex(s["state"]).to_numpy()
        z = {"year": j, **{k: national_total(s, prev_year, k) for k in ("trend", "model")}}
        if s["actual"].notna().all():
            z["actual"] = national_total(s, actual["area"], "actual")
        if "forecast_august" in actual and actual["forecast_august"].reindex(s["state"]).notna().all():
            s["usda"] = actual["forecast_august"].reindex(s["state"]).to_numpy()
            z["usda"] = national_total(s, actual["area_august"], "usda")
        rows.append(z)
        per_state.append(s.assign(year=j))
    return pd.DataFrame(rows), pd.concat(per_state, ignore_index=True)


def failed(df: pd.DataFrame, column: str) -> dict:
    """Mean error in percent and how often the direction (above or below trend) was right."""
    d = df.dropna(subset=["actual", column])
    r = {"mean_error": float((d[column] / d["actual"] - 1).abs().mean() * 100), "years": len(d)}
    if column != "trend":
        r["direction"] = float((np.sign(d[column] - d["trend"]) == np.sign(d["actual"] - d["trend"])).mean() * 100)
    return r
