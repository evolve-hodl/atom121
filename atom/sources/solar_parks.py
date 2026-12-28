"""Solar parks of the world: outlines, years and names from three registers. No account and no internet, the file belongs to the app.

worldwide/solar_parks.py builds static/known/solar_parks.npz and says where everything comes from. The outlines were found in satellite images until
mid-2024 (Microsoft, MIT), a second scan of images gives another opinion on the year (Song and Feng, CC BY 4.0), and names and sizes come from reports
that people put together until February 2026 (Global Energy Monitor, CC BY 4.0). Some parks have a name and a year but no outline yet.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

FILE = Path(__file__).resolve().parent.parent.parent / "static" / "known" / "solar_parks.npz"
FIRST = 2017  # the satellite images start here: the year 2017 means "2017 or before", unless a report knows better
REPORTS = "February 2026"  # what the reports say is as of then. The outlines end earlier, in mid-2024
OUTLINES = 2024  # last year in which the outlines know most new parks
METRES = 111_320  # one degree of latitude


@lru_cache
def _file() -> dict | None:
    if not FILE.exists():
        return None
    with np.load(FILE, allow_pickle=False) as d:
        f = {k: d[k] for k in d.files}
    f["plant_name"] = str(f["plant_name"]).split("\n")
    f["ring_start"] = np.r_[0, np.cumsum(f["ring_points"], dtype=np.int64)]
    f["first_ring"] = np.searchsorted(f["ring_owner"], np.arange(len(f["west"]) + 1))
    return f


def _plant(f: dict, i: int) -> dict:
    """Name, megawatts of all phases, year in which the last phase started or is meant to start (None = unknown), whether something is still being built."""
    return {"name": f["plant_name"][i], "mw": float(f["plant_mw"][i]) or None, "year": int(f["plant_year"][i]) + 1950 if f["plant_year"][i] else None, "building": bool(f["plant_building"][i])}


def outlines(bbox: tuple[float, float, float, float]) -> list[dict]:
    """Every outline that touches a box (west, south, east, north in degrees).
    rings: closed lines of longitude and latitude, lines inside others are holes. years: one for every register that has one, sorted. park: outlines with the
    same number are one park, park_km2 is its whole size. plant: see _plant(), None without a name."""
    f = _file()
    if f is None:
        return []
    w, s, e, n = bbox
    found = []
    for i in np.flatnonzero((f["west"] < e) & (f["east"] > w) & (f["south"] < n) & (f["north"] > s)):
        rings, west, south = [], float(f["west"][i]), float(f["south"][i])
        for r in range(f["first_ring"][i], f["first_ring"][i + 1]):
            part = slice(*f["ring_start"][r:r + 2])
            x, y = (np.cumsum(f[k][part], dtype=np.int64) / METRES for k in ("dx", "dy"))
            rings.append(np.stack([west + x / np.cos(np.radians(south)), south + y], 1))
        found.append({"rings": rings, "years": sorted(int(y) + 1950 for y in f["year"][:, i] if y), "park": int(f["park"][i]), "park_km2": float(f["park_km2"][i]),
                      "plant": _plant(f, f["name"][i]) if f["name"][i] >= 0 else None})
    return found


def without_outline(bbox: tuple[float, float, float, float]) -> list[dict]:
    """Named parks inside a box that no outline belongs to, mostly because they are newer than the outlines. See _plant(), and lon, lat."""
    f = _file()
    if f is None:
        return []
    w, s, e, n = bbox
    inside = (f["plant_lon"] > w) & (f["plant_lon"] < e) & (f["plant_lat"] > s) & (f["plant_lat"] < n) & ~f["plant_outlined"]
    return [_plant(f, i) | {"lon": float(f["plant_lon"][i]), "lat": float(f["plant_lat"][i])} for i in np.flatnonzero(inside)]
