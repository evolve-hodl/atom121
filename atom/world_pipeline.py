"""Load worldwide time series: ship traffic, sea trade, ocean temperature.

If a source fails, only the affected part is missing. It is then listed in `failed`.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from atom.analysis import world
from atom.sources import climate, portwatch


def compute() -> dict:
    failed: list[str] = []

    def attempt(name, f):
        try:
            return f()
        except Exception as e:
            print(f"[world] {name}: {e!r}")
            failed.append(name)
            return None

    with ThreadPoolExecutor(max_workers=4) as pool:
        country = {i: pool.submit(attempt, f"Shipping data {n}", lambda i=i: portwatch.country(i)) for i, n in portwatch.COUNTRIES.items()}
        narrow = {i: pool.submit(attempt, f"Strait {n}", lambda i=i: portwatch.strait(i)) for i, n in portwatch.STRAITS.items()}
        country = {i: f.result() for i, f in country.items() if f.result() is not None}
        narrow = {i: f.result() for i, f in narrow.items() if f.result() is not None}
    today = pd.Timestamp.now().normalize()
    for name, group in (("Countries", country), ("Straits", narrow)):
        for i in [i for i, d in group.items() if (today - d.index[-1]).days > world.MAX_AGE]:
            failed.append(f"{name} {i}: data older than {world.MAX_AGE} days")
            del group[i]
    oni = attempt("El Niño index", climate.oni)
    return {"country": country, "narrow": narrow, "oni": oni, "regions": world.regions(country, portwatch.COUNTRIES), "failed": failed,
            "data_date": max((d.index[-1] for d in country.values()), default=None)}
