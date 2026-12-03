"""Plain numbers instead of judgements: values at the start and end, absolute and percentage change."""
from __future__ import annotations

import pandas as pd

CLASSES = {"built": "Built-up", "bare": "Bare soil", "vegetation": "Vegetation", "water": "Water"}


SATURATION = 85.0  # Percent: if almost everything is "built-up / bare soil" from the start, the measurement can hardly rise


def long_term(df: pd.DataFrame, area_km2: float) -> pd.DataFrame:
    """Per class: area at the start (median of the first 3 images) and at the end (median of the last 3), change."""
    if len(df) < 6:
        return pd.DataFrame()
    duration = float(pd.Series(df.index[-3:]).median() - pd.Series(df.index[:3]).median())
    rows = []
    for name, title in CLASSES.items():
        km2 = df[f"{name}_share"].astype(float) / 100 * area_km2
        start, end = float(km2.iloc[:3].median()), float(km2.iloc[-3:].median())
        smooth = km2.rolling(3, center=True, min_periods=2).median()
        rows.append({
            "Class": title, "Start (km²)": round(start, 2), "End (km²)": round(end, 2),
            "Change (km²)": round(end - start, 2),
            # With a tiny starting area a percentage would be huge and meaningless
            "Change (%)": round((end / start - 1) * 100, 1) if start > 0.01 * area_km2 else None,
            "per year (km²)": round((end - start) / max(duration, 1), 3),
            "largest jump": int(smooth.diff().abs().idxmax()),
        })
    return pd.DataFrame(rows)
