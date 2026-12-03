"""Computation per location and storage of the results for the watchlist.

Used by the user interface (app.py) and by the command-line script (refresh.py).
"""
from __future__ import annotations

import datetime as dt

from atom import cache, model, watchlist
from atom.analysis import facts, short_term as short, change_map

LONG_TERM_SENSOR = "landsat"
LONG_TERM_FROM = 2000


def area(place: dict) -> float:
    return change_map.area_km2(place["radius_km"])


def standard_years(step: int = 2) -> list[int]:
    today = dt.date.today().year
    years = list(range(LONG_TERM_FROM, today + 1, step))
    if years[-1] != today:
        years.append(today)
    return years


def long_term(place: dict, years: list[int] | None = None, sensor: str = LONG_TERM_SENSOR, progress=None) -> dict:
    images = change_map.load_years(place, years or standard_years(), sensor, place["radius_km"], progress)
    df = change_map.time_series(images, ground=place.get("ground", "normal"))
    tab = facts.long_term(df, area(place))
    if not tab.empty and sensor == LONG_TERM_SENSOR:
        cache.save_json("long_term", cache.slug(place["name"], sensor), {
            "as_of": dt.datetime.now().isoformat(timespec="minutes"),
            "model": model.available(sensor), "since": int(df.index.min()), "until": int(df.index.max()), "images": len(df),
            "saturated": bool(df["built_share"].iloc[:3].median() > facts.SATURATION),
            "facts": tab.astype(object).where(tab.notna(), None).to_dict("records"),
        })
    return {"images": images, "df": df, "facts": tab}


def short_term(place: dict, count: int = 12, progress=None) -> dict:
    # +4 months, so that each of the last 3 months has a month in the previous year (even if the current one is missing)
    images = short.load_months(place, short.months(count + 4), progress)
    km2, ground = area(place), place.get("ground", "normal")
    df = short.monthly_series(images, km2, ground)
    indicator = watchlist.load_rules().get(place["category"], {}).get("indicator", "built_share")
    cls = indicator.removesuffix("_share") if indicator.removesuffix("_share") in short.CLASSES else "built"
    ev = short.events(df, images, km2, ground, cls)
    compared = {n: short.comparison(df, images, n, km2, ground) for n in (1, 3)}
    compared[12] = short.prev_year_comparison(df, images, km2, ground)
    if not df.empty:
        cache.save_json("short_term", cache.slug(place["name"]), {
            "as_of": dt.datetime.now().isoformat(timespec="minutes"),
            "last_image": df["date"].iloc[-1], "images": len(df),
            "built_km2": float(df["built_km2"].iloc[-1]), "variation_km2": short.variation_km2(ev),
            **{f"comparison_{n}m": v for n, v in compared.items()},
            "events": [{"month": m, "until": r["until"], "cls": cls, "km2": float(r[f"{cls}_km2"])}
                           for m, r in ev[ev["event"]].iterrows()] if not ev.empty else [],
        })
    return {"images": images, "df": df, "events": ev, "comparisons": compared}
