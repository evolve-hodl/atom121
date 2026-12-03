"""Put worldwide time series into context: change against the previous year and whether it exceeds the usual variation.

Measurements only. No statement about what they mean for prices, stocks or industries.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WINDOW = 28              # days in the moving average
YEAR = 364                # 52 weeks, so that weekdays line up
MIN_BAND = 2.0            # percent, everything below counts as unchanged
IMPLAUSIBLE = 35.0        # percent, jumps this large in a region are often gaps in the data
MAX_AGE = 30            # days, older data is no longer shown


def prev_year(series: pd.Series) -> pd.Series:
    """Change of the 28-day average against the previous year in percent."""
    smooth = series.asfreq("D").rolling(WINDOW, min_periods=WINDOW - 4).mean()
    return ((smooth / smooth.shift(YEAR) - 1) * 100).replace([np.inf, -np.inf], np.nan).dropna()


def band(yoy: pd.Series) -> float:
    """Usual variation: half the standard deviation of all year-on-year comparisons since 2020."""
    return max(MIN_BAND, 0.5 * float(yoy.std()))


def classify(yoy: pd.Series) -> str:
    value = float(yoy.iloc[-1])
    if abs(value) < band(yoy):
        return "within the usual variation"
    return "above the usual variation" if value > 0 else "below the usual variation"


def regions(country: dict, names: dict) -> pd.DataFrame:
    """Change of seaborne imports and exports per region against the previous year."""
    rows = []
    for iso, df in country.items():
        i, e = prev_year(df["import"]), prev_year(df["export"])
        wi, we = float(i.iloc[-1]), float(e.iloc[-1])
        rows.append({"Region": names[iso], "Imports (%)": round(wi, 1), "Exports (%)": round(we, 1),
                       "Note": "Unusually large jump, possibly a gap in the data" if max(abs(wi), abs(we)) > IMPLAUSIBLE else ""})
    return pd.DataFrame(rows)
