"""Short-term events: Sentinel-2 month by month.

Sentinel-2 takes an image about every 5 days. The clearest one per month is used.
Each month is then compared with the previous one. A month counts as an event
if the main indicator changes much more than usual.

SIMPLIFICATION: vegetation varies with the seasons. Events are therefore only marked
for the main indicator of the category (mostly built-up area).
The current month is not stored permanently because new images can still arrive.
"""
from __future__ import annotations

import calendar
import datetime as dt
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from atom import cache, model
from atom.sources import satellite

SENSOR = "sentinel2"
CLASSES = ("built", "bare", "vegetation", "water")
MIN_VALID = 60.0          # percent of valid pixels, otherwise skip the month
MIN_EVENT_PP = 1.0       # minimum change in percentage points for an event
FACTOR_EVENT = 3.0       # ... and at least 3 times the usual monthly change


def months(count: int = 12, today: dt.date | None = None) -> list[str]:
    """Last `count` months including the current one, e.g. ["2025-12", ..., "2026-12"]."""
    today = today or dt.date.today()
    j, m = today.year, today.month
    entries = []
    for _ in range(count):
        entries.append(f"{j}-{m:02d}")
        j, m = (j, m - 1) if m > 1 else (j - 1, 12)
    return entries[::-1]


def _timespan(month: str) -> str:
    j, m = map(int, month.split("-"))
    return f"{j}-{m:02d}-01/{j}-{m:02d}-{calendar.monthrange(j, m)[1]}"


def month_image(place: dict, month: str) -> dict | None:
    key = cache.slug(SENSOR, round(place["lat"], 4), round(place["lon"], 4), place["radius_km"], "M" + month)
    running = month == dt.date.today().strftime("%Y-%m")
    if not running:
        stored = cache.load_image(key)
        if stored is not None:
            return None if stored.get("empty") else cache.refresh_image(key, stored, place["lat"], place["lon"])
    image = satellite.load_image_for(place["lat"], place["lon"], None, place["radius_km"], SENSOR,
                              period=_timespan(month), max_clouds=40, min_valid=0.8)
    if not running:
        cache.save_image(key, image)
    return image


def load_months(place: dict, entries: list[str], progress=None) -> dict[str, dict]:
    images = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures_map = {pool.submit(month_image, place, m): m for m in entries}
        for i, future in enumerate(futures_map, 1):
            month = futures_map[future]
            try:
                image = future.result()
            except Exception as failed:
                print(f"[short term] {place.get('name')} {month}: {failed}")
                image = None
            if image is not None:
                images[month] = image
            if progress:
                progress(i, len(entries), month)
    return dict(sorted(images.items()))


def monthly_series(images: dict[str, dict], area_km2: float, ground: str = "normal") -> pd.DataFrame:
    rows = []
    for month, image in images.items():
        k = model.indicators(image, ground)
        if k["valid_share"] < MIN_VALID:
            continue
        row = {"month": month, "date": image["meta"]["date"], **k}
        for name in CLASSES:
            row[f"{name}_km2"] = k[f"{name}_share"] / 100 * area_km2
        rows.append(row)
    return pd.DataFrame(rows).set_index("month") if rows else pd.DataFrame()


def diff_value(images: dict[str, dict], alt: str, new: str, area_km2: float, ground: str = "normal") -> dict:
    """Change in km² between two months, only on pixels that are cloud-free in BOTH images.

    Otherwise a cloud over water would make the built-up area appear to grow.
    """
    a, b = model.classes(images[alt], ground), model.classes(images[new], ground)
    both = a["valid"] & b["valid"]
    n = max(int(both.sum()), 1)
    return {"since": images[alt]["meta"]["date"], "until": images[new]["meta"]["date"],
            **{f"{k}_km2": float((b[k] & both).sum() - (a[k] & both).sum()) / n * area_km2
               for k in CLASSES}}


def events(df: pd.DataFrame, images: dict[str, dict], area_km2: float, ground: str = "normal",
               cls: str = "built") -> pd.DataFrame:
    """Change of each month against the previous valid month, with events marked."""
    if len(df) < 2:
        return pd.DataFrame()
    months_present = list(df.index)
    out = pd.DataFrame([diff_value(images, a, b, area_km2, ground) for a, b in zip(months_present, months_present[1:])],
                       index=months_present[1:])
    delta = out[f"{cls}_km2"].abs()
    bound = max(MIN_EVENT_PP / 100 * area_km2, FACTOR_EVENT * float(delta.median()) if len(delta) >= 3 else 0.0)
    out["event"] = delta >= bound
    out.attrs["threshold_km2"] = bound
    return out


def _no(month: str) -> int:
    return int(month[:4]) * 12 + int(month[5:7]) - 1


def comparison(df: pd.DataFrame, images: dict[str, dict], months_back: int, area_km2: float,
              ground: str = "normal") -> dict | None:
    """Last month against the month `months_back` months earlier.

    If that month is missing (clouds), a neighbouring month may be used for 3 and 12 months.
    The actual image dates are in since/until.
    """
    if len(df) < 2:
        return None
    last = df.index[-1]
    target, tolerance = _no(last) - months_back, 0 if months_back == 1 else 1
    candidates = [(abs(_no(i) - target), i) for i in df.index[:-1] if abs(_no(i) - target) <= tolerance]
    return diff_value(images, min(candidates)[1], last, area_km2, ground) if candidates else None


def prev_year_comparison(df: pd.DataFrame, images: dict[str, dict], area_km2: float, ground: str = "normal") -> dict | None:
    """The last 3 months, each against the same month of the previous year, and the median of these.

    A single pair of months is not enough: snow or low sun in ONE image would look like construction.
    `unanimous` means that there are at least 2 pairs and all of them point in the same direction.
    """
    by_number = {_no(m): m for m in df.index}
    pairs = [diff_value(images, by_number[n - 12], by_number[n], area_km2, ground)
             for n in sorted(by_number)[-3:] if n - 12 in by_number]
    if not pairs:
        return None
    values = pd.Series([p["built_km2"] for p in pairs])
    return {"since": pairs[0]["since"], "until": pairs[-1]["until"], "pairs": len(pairs), "built_km2": float(values.median()),
            "unanimous": bool(len(pairs) >= 2 and ((values > 0).all() or (values < 0).all()))}


def variation_km2(event_table: pd.DataFrame) -> float | None:
    """Usual month-to-month change of the built-up area (median of absolute values). This is the measurement noise."""
    return float(event_table["built_km2"].abs().median()) if len(event_table) >= 3 else None
