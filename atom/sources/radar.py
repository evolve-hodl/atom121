"""Radar (Sentinel-1) and surface heat (Landsat 8/9) as a yearly series per location.

Source: Microsoft Planetary Computer, no account. Sentinel-1 RTC: CC BY 4.0 (Copernicus data), from October 2014. Landsat: public domain.

Radar sees through clouds and at night. Buildings, metal, ships and containers reflect it strongly.
Important: only images from the same orbit are comparable, because the viewing angle affects the brightness.
Heat: measured in the morning around 10:30. It mainly shows how much roofs and asphalt heat up.
Real waste heat only stands out at very hot facilities (blast furnace, flare). Only the distance to the surroundings is shown.
"""
from __future__ import annotations

import datetime as dt
from collections import Counter

import numpy as np
import pandas as pd
from rasterio.enums import Resampling

from atom import cache
from atom.sources import satellite

RADAR_FROM, HEAT_FROM = 2015, 2014
STRONG = 0.316  # backscatter VV from -5 dB: typical for buildings and metal


def _read(item, band: str, bbox, form, method) -> np.ndarray | None:
    """Read one band. The links expire after a while, then try once more with a fresh link."""
    for attempt in range(2):
        try:
            return satellite._read_window_area(item.assets[band].href, bbox, form, method)
        except Exception as e:
            if attempt:
                print(f"[radar] {item.id} {band}: {type(e).__name__}", flush=True)
                return None
            try:
                item = next(satellite.catalog().search(collections=[item.collection_id], ids=[item.id]).items())
            except Exception:
                return None


def _search_items(collection: str, place: dict, period: str, **kw) -> list:
    return list(satellite.catalog().search(collections=[collection], intersects={"type": "Point", "coordinates": [place["lon"], place["lat"]]}, datetime=period, max_items=200, **kw).items())


def _radar_year(place: dict, year: int, orbit: int, meter: int = 20) -> dict | None:
    """Up to four images spread over the year, averaged. This dampens the radar noise."""
    items = sorted((i for i in _search_items("sentinel-1-rtc", place, f"{year}-01-01/{year}-12-31") if i.properties["sat:relative_orbit"] == orbit and "vv" in i.assets), key=lambda i: i.datetime)
    if len(items) < 4:
        return None
    n = round(2000 * place["half_width_km"] / meter)
    bbox = satellite.bbox_around_point(place["lat"], place["lon"], place["half_width_km"])
    images = []
    for i in (items[round(q * (len(items) - 1))] for q in (0.1, 0.37, 0.63, 0.9)):
        a = _read(i, "vv", bbox, (n, n), Resampling.average)
        if a is None:
            continue
        a = a.astype(np.float32)
        a[a <= 0] = np.nan
        if np.isfinite(a).mean() > 0.95:
            images.append(a)
    if len(images) < 3:
        return None
    s = np.stack(images)
    medium = np.nanmean(s, 0)
    return {"strong_km2": float(np.nanmean(medium > STRONG)) * (2 * place["half_width_km"]) ** 2, "brightness_db": float(10 * np.log10(np.nanmean(medium))), "images": len(images)}


def radar_series(place: dict) -> pd.DataFrame:
    """Per year: area with strong backscatter (km²) and mean brightness (dB), always from the same orbit."""
    key = cache.slug(round(place["lat"], 4), round(place["lon"], 4), place["half_width_km"])
    d = cache.load_json("radar", key) or {"years": {}}
    last = dt.date.today().year - 1  # full years only
    pending = [j for j in range(RADAR_FROM, last + 1) if str(j) not in d["years"]]
    if pending:
        if "orbit" not in d:  # the orbit present in the most years that also covers the whole area
            num = Counter(b for j in range(RADAR_FROM, last + 1, 2) for b in {i.properties["sat:relative_orbit"] for i in _search_items("sentinel-1-rtc", place, f"{j}-03-01/{j}-10-31")})
            if not num:
                return pd.DataFrame()
            test_year = last - 1
            d["orbit"] = next((b for b, _ in num.most_common() if _radar_year(place, test_year, b)), num.most_common(1)[0][0])
            cache.save_json("radar", key, d)
        d["years"] |= cache.collect("radar_years", key, {str(j): (lambda j=j: _radar_year(place, j, d["orbit"])) for j in pending}, parallel=3)
        cache.save_json("radar", key, d)
    df = pd.DataFrame({int(j): w for j, w in d["years"].items() if w}).T.sort_index()
    return df


def _heat_year(place: dict, year: int) -> dict | None:
    """Up to five summer images with few clouds: how much warmer are the hottest 5% of the area than the median?"""
    items = _search_items("landsat-c2-l2", place, satellite._time_window(place["lat"], year), query={"eo:cloud_cover": {"lt": 30}, "platform": {"in": ["landsat-8", "landsat-9"]}})
    bbox, n = satellite.bbox_around_point(place["lat"], place["lon"], place["half_width_km"]), round(2000 * place["half_width_km"] / 30)
    values = []
    for i in sorted(items, key=lambda i: i.properties["eo:cloud_cover"]):
        if "lwir11" not in i.assets:
            continue
        q, a = _read(i, "qa_pixel", bbox, (n, n), Resampling.nearest), _read(i, "lwir11", bbox, (n, n), Resampling.bilinear)
        if q is None or a is None:
            continue
        a = a.astype(np.float32)
        water = (q.astype(np.uint16) & (1 << 7)) != 0
        ok = ~satellite._mask_invalid(q, "landsat") & (a > 0) & ~water
        if ok.mean() < 0.6:
            continue
        c = a[ok] * 0.00341802 + 149.0 - 273.15
        values.append((float(np.percentile(c, 95) - np.median(c)), float(np.median(c))))
        if len(values) == 5:
            break
    if len(values) < 2:
        return None
    distance, center = np.median(np.array(values), 0)
    return {"spread_degrees": float(distance), "median_degrees": float(center), "images": len(values)}


def heat_series(place: dict) -> pd.DataFrame:
    """Per finished summer: distance of the hottest spots to the surroundings and mean surface temperature (°C)."""
    key = cache.slug(round(place["lat"], 4), round(place["lon"], 4), place["half_width_km"])
    d = cache.collect("heat", key, {str(j): (lambda j=j: _heat_year(place, j)) for j in range(HEAT_FROM, dt.date.today().year + 1) if satellite.season_over(place["lat"], j)}, parallel=3)
    return pd.DataFrame({int(j): w for j, w in d.items() if w}).T.sort_index()
