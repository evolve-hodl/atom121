"""Spectral indices and area shares from one image.

All thresholds are at the top so that they are easy to adjust.

SIMPLIFICATION: fixed thresholds instead of a trained classification. "Built-up" here means
"built-up or bare soil" (buildings, concrete, open-pit mines, construction sites and desert
cannot be separated cleanly with 5 bands at 30 m). What counts is the change over time,
not the absolute value.
"""
from __future__ import annotations

import numpy as np

THRESHOLD_VEGETATION_NDVI = 0.3
THRESHOLD_WATER_MNDWI = 0.0
THRESHOLD_BUILT_NDBI = 0.0
THRESHOLD_BUILT_MAX_NDVI = 0.2

# Desert: to the normal rule, sand looks "built-up". There, only what stands out from
# smooth sand counts: a different spectrum OR a rough surface (edges, roads, shadows).
# Checked on Egypt's New Administrative Capital (2014: below 1%, then rising sharply) and on two
# undeveloped desert areas next to it: Landsat mostly 0 to 7% false alarms, Sentinel-2 in winter up to about 15%.
DESERT_MAX_NDBI = 0.06
DESERT_MIN_ROUGHNESS = 0.08

INDICATORS = {
    "built_share": "Built-up / bare soil (%)",
    "vegetation_share": "Vegetation (%)",
    "water_share": "Water (%)",
    "ndvi_mean": "NDVI mean",
    "brightness": "Brightness",
}


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return (a - b) / (a + b)


def indices(bands: dict) -> dict:
    return {
        "ndvi": _ratio(bands["nir"], bands["red"]),      # plants
        "ndbi": _ratio(bands["swir"], bands["nir"]),     # buildings / soil
        "mndwi": _ratio(bands["green"], bands["swir"]),  # water
    }


def _roughness(band: np.ndarray) -> np.ndarray:
    """Variation in each 3x3 window, relative to brightness. NaN next to clouds."""
    window = np.lib.stride_tricks.sliding_window_view(np.pad(band, 1, mode="edge"), (3, 3))
    with np.errstate(divide="ignore", invalid="ignore"):
        return window.std(axis=(2, 3)) / window.mean(axis=(2, 3))


def classes(bands: dict, ground: str = "normal") -> dict:
    """Boolean masks per class (False where invalid). ground: "normal" or "desert"."""
    ix = indices(bands)
    valid = ~np.isnan(ix["ndvi"]) & ~np.isnan(ix["ndbi"]) & ~np.isnan(ix["mndwi"])
    water = valid & (ix["mndwi"] > THRESHOLD_WATER_MNDWI)
    vegetation = valid & ~water & (ix["ndvi"] > THRESHOLD_VEGETATION_NDVI)
    built = valid & ~water & (ix["ndbi"] > THRESHOLD_BUILT_NDBI) & (ix["ndvi"] < THRESHOLD_BUILT_MAX_NDVI)
    if ground == "desert":
        built = valid & ~water & ~vegetation & (
            (ix["ndbi"] < DESERT_MAX_NDBI) | (_roughness(bands["red"]) > DESERT_MIN_ROUGHNESS))
    return {"valid": valid, "water": water, "vegetation": vegetation, "built": built, **ix}


def indicators(bands: dict, ground: str = "normal") -> dict:
    k = classes(bands, ground)
    n = max(int(k["valid"].sum()), 1)
    rgb = np.stack([bands["red"], bands["green"], bands["blue"]])
    return {
        "built_share": 100 * k["built"].sum() / n,
        "vegetation_share": 100 * k["vegetation"].sum() / n,
        "water_share": 100 * k["water"].sum() / n,
        "ndvi_mean": float(np.nanmean(k["ndvi"])),
        "brightness": float(np.nanmean(rgb)),
        "valid_share": 100 * float(k["valid"].mean()),
    }


def true_color(bands: dict, gamma: float = 0.8, hell: float = 3.2) -> np.ndarray:
    """RGB image (uint8) for viewing. Invalid pixels become grey."""
    rgb = np.stack([bands["red"], bands["green"], bands["blue"]], axis=-1)
    image = np.clip(np.nan_to_num(rgb, nan=0.12) * hell, 0, 1) ** gamma
    return (image * 255).astype(np.uint8)
