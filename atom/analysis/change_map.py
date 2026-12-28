"""Change detection over the years for one location.

Steps:
1. Load the best image for each requested year (cached).
2. Compute indicators per year -> time series (DataFrame).
3. Assess: total change, trend, how unusual the last years are.
4. Create a change map between two years.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from atom import cache, model
from atom.analysis import indices
from atom.sources import satellite


def cached_image(place: dict, year: int, sensor: str, radius_km: float) -> dict | None:
    key = cache.slug(sensor, round(place["lat"], 4), round(place["lon"], 4), radius_km, year) + satellite.cache_suffix(sensor, year)
    stored = cache.load_image(key)
    if stored is not None:
        return None if stored.get("empty") else cache.refresh_image(key, stored, place["lat"], place["lon"])
    image = satellite.load_image_for(place["lat"], place["lon"], year, radius_km, sensor)
    if satellite.season_over(place["lat"], year):  # the best image of the running season can still come
        cache.save_image(key, image)
    return image


def load_years(place: dict, years: list[int], sensor: str = "landsat", radius_km: float = 2.0,
               progress=None, parallel: int = 4) -> dict[int, dict]:
    """Loads images for all years (in parallel). `progress(done, total, year)` is optional."""
    images: dict[int, dict] = {}
    with ThreadPoolExecutor(max_workers=parallel) as pool:
        futures_map = {pool.submit(cached_image, place, j, sensor, radius_km): j for j in years}
        for i, future in enumerate(futures_map, 1):
            year = futures_map[future]
            try:
                image = future.result()
            except Exception as failed:
                print(f"[change] {place.get('name')} {year}: {failed}")
                image = None
            if image is not None:
                images[year] = image
            if progress:
                progress(i, len(years), year)
    return dict(sorted(images.items()))


def time_series(images: dict[int, dict], min_valid: float = 40.0, ground: str = "normal") -> pd.DataFrame:
    rows = []
    for year, image in images.items():
        k = model.indicators(image, ground)
        if k["valid_share"] < min_valid:  # too many clouds, skip the year
            continue
        rows.append({"year": year, "date": image["meta"]["date"], "satellite": image["meta"]["platform"], **k})
    return pd.DataFrame(rows).set_index("year") if rows else pd.DataFrame()


def assessment(df: pd.DataFrame, indicator: str, area_km2: float) -> dict | None:
    """Summarises the time series of an indicator in numbers."""
    if df.empty or indicator not in df or len(df) < 2:
        return None
    series = df[indicator].astype(float)
    # A moving median over 3 years smooths outliers caused by single bad images.
    smooth = series.rolling(3, center=True, min_periods=1).median()
    years = np.array(series.index, dtype=float)
    slope = float(np.polyfit(years, smooth.values, 1)[0]) if len(series) >= 3 else float(smooth.iloc[-1] - smooth.iloc[0])

    # Last ~3 years against the time before
    bound = series.index.max() - 3
    before, recent = smooth[smooth.index <= bound], smooth[smooth.index > bound]
    jump = float(recent.mean() - before.mean()) if len(before) and len(recent) else 0.0
    variation = float(series.diff().abs().median()) if len(series) > 2 else 0.0
    notable = jump / variation if variation > 1e-6 else 0.0

    ist_percent = indicator.endswith("_share")
    overall = float(smooth.iloc[-1] - smooth.iloc[0])
    return {
        "indicator": indicator,
        "since_year": int(series.index.min()),
        "until_year": int(series.index.max()),
        "start": float(smooth.iloc[0]),
        "end": float(smooth.iloc[-1]),
        "overall": overall,
        "total_km2": overall / 100 * area_km2 if ist_percent else None,
        "trend_per_year": slope,
        "jump_last_3y": jump,
        "notability": notable,  # >2 means: much stronger than normal noise
        "strongest_year": int(smooth.diff().abs().idxmax()) if len(smooth) > 1 else None,
    }


COLORS = {
    "newly_built": (230, 40, 40), "vegetation_lost": (245, 200, 30), "vegetation_gained": (40, 200, 70),
    "water_gained": (40, 120, 255), "water_lost": (170, 60, 220),
    "new_solar": (0, 215, 225), "forest_lost": (220, 108, 154),  # from finished maps, atom/known.py. Chosen so that they stay apart from the others with colour blindness, too
}
UNSURE_COLOR, UNSURE_NAME = (250, 175, 165), "Looks new, not confirmed"
COLOR_NAMES = {"newly_built": "Newly built-up", "new_solar": "New solar park", "forest_lost": "Forest lost", "vegetation_lost": "Vegetation lost", "vegetation_gained": "New vegetation",
             "water_gained": "New water", "water_lost": "Water lost"}
LAND_COLORS = {"forest": (38, 115, 60), "grass": (150, 190, 90), "cropland": (235, 200, 90), "built": (225, 70, 60), "bare": (175, 150, 125), "water": (50, 130, 230)}


def from_classes(ka: dict, kb: dict, both: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "newly_built": both & kb["built"] & ~ka["built"],
        "vegetation_lost": both & ka["vegetation"] & ~kb["vegetation"] & ~kb["built"],
        "vegetation_gained": both & kb["vegetation"] & ~ka["vegetation"],
        "water_gained": both & kb["water"] & ~ka["water"],
        "water_lost": both & ka["water"] & ~kb["water"] & ~kb["built"],
    }


def clean_up(mask: np.ndarray, at_least: int = 6) -> np.ndarray:
    """Remove single pixels and crumbs: areas below `at_least` connected pixels are almost always noise."""
    import cv2
    n, no, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    large = st[:, cv2.CC_STAT_AREA] >= at_least
    large[0] = False
    return large[no]


def masks(image_a: dict, image_b: dict, ground: str = "normal") -> tuple[dict[str, np.ndarray], np.ndarray]:
    """What changed where? Plus the mask of pixels visible in both images."""
    ka, kb = model.classes(image_a, ground), model.classes(image_b, ground)
    both = ka["valid"] & kb["valid"]
    return {k: clean_up(m) for k, m in from_classes(ka, kb, both).items()}, both


def make_change_map(image_a: dict, image_b: dict, ground: str = "normal") -> tuple[np.ndarray, dict]:
    """Darkened true-colour image of B with changes against A coloured in, plus shares in percent."""
    m, both = masks(image_a, image_b, ground)
    image = indices.true_color(image_b["bands"]).astype(np.float32) * 0.6
    for name, mask in m.items():
        image[mask] = COLORS[name]
    n = max(int(both.sum()), 1)
    return image.astype(np.uint8), {name: 100 * mask.sum() / n for name, mask in m.items()}


def area_km2(radius_km: float) -> float:
    return (2 * radius_km) ** 2
