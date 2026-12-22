"""Development of a location over the years: own measurement, EU building data, night lights and official figures in one place.

  areas()   own land cover model on Sentinel-2, every year from 2017, 10 m: built-up, bare soil, ...
  trend()      change with reliability: larger than the usual variation or not?
  report()    everything together for the "Development" page

Only the class maps per year are stored (data/cache/development), not the satellite images.
  .venv/bin/python -m atom.development       computes all test locations, finished ones are skipped
"""
from __future__ import annotations

import datetime as dt
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from atom import cache, model
from atom.sources import cropland, ghsl, night_lights, radar, satellite, official_stats

PLACES = Path(__file__).resolve().parent.parent / "config" / "test_locations.yaml"
FIRST_YEAR = 2017
MIN_VISIBLE = 0.85
EMPTY = 255


def test_locations() -> list[dict]:
    return [{"ground": "normal", **o} for o in yaml.safe_load(PLACES.read_text())["places"]]


def _path(place: dict, year: int) -> Path:
    folder = cache.CACHE_FOLDER / "development"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{cache.slug(round(place['lat'], 4), round(place['lon'], 4), place['half_width_km'], year)}{satellite.cache_suffix('sentinel2', year)}{model.land_cover_tag('sentinel2')}.npz"


def class_map(place: dict, year: int, read_only: bool = False) -> tuple[np.ndarray, str] | None:
    """Class per pixel (index in model.NAMES, 255 = hidden) and capture date."""
    path = _path(place, year)
    if not path.exists():
        if read_only or not satellite.season_over(place["lat"], year):  # only complete seasons are comparable
            return None
        image = satellite.load_image_for(place["lat"], place["lon"], year, place["half_width_km"], "sentinel2", min_valid=0.97)
        if image is None:
            return None
        valid = ~np.isnan(model.stacked(image)).any(0)
        area_map = np.where(valid, model.probability(image).argmax(0), EMPTY).astype(np.uint8)
        np.savez_compressed(path, area_map=area_map, day=image["meta"]["date"])
    with np.load(path) as d:
        return d["area_map"], str(d["day"])


def _use_path(place: dict, year: int) -> Path:
    return _path(place, year).with_name(_path(place, year).stem + "_use.npz")


def use_map(place: dict, year: int, read_only: bool = False) -> np.ndarray | None:
    """Per pixel 0 no buildings, 1 residential, 2 commercial and industrial (model from training 3), 255 = hidden.
    The same image as the land cover map of that year is used, so both can be compared pixel by pixel."""
    path = _use_path(place, year)
    if not path.exists():
        if read_only or not model.built_use_available() or not satellite.season_over(place["lat"], year):
            return None
        image = satellite.load_image_for(place["lat"], place["lon"], year, place["half_width_km"], "sentinel2", min_valid=0.97)
        if image is None:
            return None
        valid = ~np.isnan(model.stacked(image)).any(0)
        np.savez_compressed(path, use_map=np.where(valid, model.built_use(image).argmax(0), EMPTY).astype(np.uint8), day=image["meta"]["date"])
    with np.load(path) as d:
        return d["use_map"]


def use_areas(place: dict, read_only: bool = False) -> pd.DataFrame:
    """Residential and commercial zone area per year in km², only pixels visible in all years."""
    years = range(FIRST_YEAR, dt.date.today().year + 1)

    def safe(j):
        try:
            return use_map(place, j, read_only)
        except Exception as e:
            print(f"[development] use {place['name']} {j}: {e!r}", flush=True)
            return None
    with ThreadPoolExecutor(1 if read_only else 3) as pool:
        every = {j: k for j, k in zip(years, pool.map(safe, years)) if k is not None and (k != EMPTY).mean() >= MIN_VISIBLE}
    if not every:
        return pd.DataFrame()
    stacked = np.stack(list(every.values()))
    present = (stacked != EMPTY).all(0)
    km2 = (2 * place["half_width_km"]) ** 2
    return pd.DataFrame({"residential_km2": (stacked[:, present] == 1).mean(1) * km2, "commercial_km2": (stacked[:, present] == 2).mean(1) * km2}, index=list(every))


def areas(place: dict, read_only: bool = False) -> pd.DataFrame:
    """Area per class and year in km². Only pixels visible in all years used are counted."""
    years = range(FIRST_YEAR, dt.date.today().year + 1)
    with ThreadPoolExecutor(1 if read_only else 3) as pool:
        every = dict(zip(years, pool.map(lambda j: _safe(place, j, read_only), years)))
    every = {j: k for j, k in every.items() if k is not None and (k[0] != EMPTY).mean() >= MIN_VISIBLE}
    if not every:
        return pd.DataFrame()
    stacked = np.stack([k for k, _ in every.values()])
    present = (stacked != EMPTY).all(0)
    km2 = (2 * place["half_width_km"]) ** 2
    df = pd.DataFrame({n: (stacked[:, present] == i).mean(1) * km2 for i, n in enumerate(model.NAMES)}, index=list(every))
    df["day"] = [t for _, t in every.values()]
    df.attrs["visible"] = float(present.mean())
    return df


def _safe(place, year, read_only):
    try:
        return class_map(place, year, read_only)
    except Exception as e:
        print(f"[development] {place['name']} {year}: {e!r}", flush=True)
        return None


def trend(s: pd.Series, at_least: float = 0.0) -> dict | None:
    """Change between the start and end of a yearly series and whether it stands out from the usual variation.

    Theil-Sen line (median of all slopes), so that one bad year does not tip everything.
    variation = typical distance of single years from the line. clear = change at least three times as large.
    `at_least`: smaller changes never count as clear (same unit as the series).
    """
    s = s.dropna().astype(float)
    if len(s) < 4:
        return None
    x, y = s.index.to_numpy(float), s.to_numpy()
    i, j = np.triu_indices(len(x), 1)
    slope = float(np.median((y[j] - y[i]) / (x[j] - x[i])))
    intercept = float(np.median(y - slope * x))
    variation = float(1.4826 * np.median(np.abs(y - slope * x - intercept)))
    since, until = intercept + slope * x[0], intercept + slope * x[-1]
    change = until - since
    # Where almost nothing existed at first, the line can start below zero. Then the first three years are the starting value.
    base = since if since > 1e-9 else float(np.median(y[:3]))
    return {"since_year": int(x[0]), "until_year": int(x[-1]), "since": since, "until": until, "change": change, "percent": 100 * change / base if base > 1e-9 else None,
            "percent_per_year": 100 * ((until / base) ** (1 / (x[-1] - x[0])) - 1) if base > 1e-9 and until > 1e-9 else None, "variation": variation,
            "clear": abs(change) > 3 * variation and abs(change) >= at_least, "years": len(s)}


def weather_years(place: dict) -> pd.DataFrame:
    """Per full year: rain (mm) and mean daily maximum temperature (°C), NASA POWER, about 50 km resolution."""
    w = cropland.weather(round(place["lat"], 2), round(place["lon"], 2))
    g = w.groupby(w.index.year)
    df = pd.DataFrame({"rain": g["rain"].sum(min_count=350), "tmax": g["tmax"].mean()})
    return df[g["rain"].count() >= 350]


def report(place: dict, read_only: bool = False) -> dict:
    """All series of a location. If one source fails, only that one is missing."""
    output = {"place": place, "missing": []}
    for name, load in (("areas", lambda: areas(place, read_only)), ("buildings", lambda: ghsl.series(place)), ("use", lambda: use_areas(place, read_only)), ("night_lights", lambda: night_lights.series(place)), ("official", lambda: official_stats.for_place(place)),
                        ("radar", lambda: radar.radar_series(place)), ("heat", lambda: radar.heat_series(place)), ("weather", lambda: weather_years(place))):
        try:
            output[name] = load()
        except Exception as e:
            print(f"[development] {place['name']} {name}: {e!r}", flush=True)
            output[name] = None
            output["missing"].append(name)
    return output


if __name__ == "__main__":
    import sys
    if "radar" in sys.argv:  # radar, heat and weather
        for o in test_locations():
            for name, load in (("Radar", radar.radar_series), ("Heat", radar.heat_series), ("Weather", weather_years)):
                try:
                    print(o["name"], name, f"{len(load(o))} years", flush=True)
                except Exception as e:
                    print(o["name"], name, repr(e), flush=True)
        sys.exit()
    if "night_lights" in sys.argv:  # the service limits requests per minute, hence several passes with a pause
        import time
        for pass_no in range(12):
            bare = []
            for o in test_locations():
                try:
                    night_lights.series(o)
                except Exception:
                    bare.append(o["name"])
            print(f"Night lights, pass {pass_no + 1}: {len(bare)} locations incomplete", flush=True)
            if not bare:
                break
            time.sleep(60)
        sys.exit()
    if "use" in sys.argv:  # residential and commercial zones with the model from training 3
        for o in test_locations():
            u = use_areas(o)
            print(o["name"], u.round(2).to_dict("index") if len(u) else "none", flush=True)
        sys.exit()
    if "buildings" in sys.argv:  # only the slow EU data, can run alongside
        for o in test_locations():
            try:
                print(o["name"], ghsl.series(o).round(2).to_dict("index"), flush=True)
            except Exception as e:
                print(o["name"], repr(e), flush=True)
        sys.exit()
    for o in test_locations():
        f = areas(o)
        t = trend(f["built"]) if len(f) else None
        print(o["name"], f"{len(f)} years", {k: round(float(v), 2) for k, v in (t or {}).items() if v is not None}, flush=True)
