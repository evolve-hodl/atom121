"""Interpretation: derive hypotheses from measurements. Fixed, readable rules, no language model.

Every hypothesis names its evidence with period and source, what speaks against it and how certain it is.
Confidence: "low" as long as the rule has not been backtested or was hardly better than guessing.
At most "medium", satellite images do not support more for conclusions like these.
Never any buy or sell advice, never price targets. Tested in training/interpretation_check.py, result in models/interpretation.json.
"""
from __future__ import annotations

import pandas as pd

from atom import model
from atom.development import trend

FAST = 1.0   # percent per year: from here on building area counts as growing
HARDLY = 0.5      # below this it counts as hardly changed
ENOUGH = {"commercial_km2": 0.1, "population": 1000}  # below this, a percentage would be chance
LIGHT = 2.0     # percent per year for night lights
MEDIUM_FROM = 0.60  # how often a rule must have been right in the backtest for the confidence to be "medium"


def rate(s: pd.Series, since: int, until: int) -> float | None:
    """Growth in percent per year between two years."""
    if s is None or since not in s.index or until not in s.index or s[since] <= 0 or s[until] <= 0:
        return None
    return 100 * ((s[until] / s[since]) ** (1 / (until - since)) - 1)


def measurements(b: dict) -> dict[str, dict]:
    """All series on a common basis: {key: {name, percent (per year), period, source, clear}}."""
    output = {}

    def add_item(k, name, percent, period, source, clear=True, **extra):
        if percent is not None and pd.notna(percent):
            output[k] = {"name": name, "percent": float(percent), "period": period, "source": source, "clear": bool(clear), **extra}

    f = b.get("areas")
    if f is not None and len(f):
        km2 = (2 * b["place"]["half_width_km"]) ** 2
        for k, name in (("built", "Built-up area"), ("bare", "Bare soil (construction site, mining, storage, desert)")):
            t = trend(f[k], at_least=0.005 * km2)
            if t:
                add_item(k, name, t["percent_per_year"], f"{t['since_year']} to {t['until_year']}", "own model on Sentinel-2", t["clear"], km2=t["change"])
    g = b.get("buildings")
    if g is not None and len(g):
        for k, name in (("residential_km2", "Residential buildings"), ("commercial_km2", "Commercial and industrial buildings"), ("population", "Population in the area")):
            add_item(k.removesuffix("_km2"), name, rate(g[k], 2010, 2020), "2010 to 2020", "EU (GHSL)", g[k].iloc[-1] >= ENOUGH.get(k, 0))
    if b.get("night_lights") is not None:
        t = trend(b["night_lights"])
        if t:
            add_item("light", "Night lights", t["percent_per_year"], f"{t['since_year']} to {t['until_year']}", "VIIRS satellite", t["clear"])
    r = b.get("radar")
    if r is not None and len(r):
        t = trend(r["strong_km2"], at_least=0.002 * (2 * b["place"]["half_width_km"]) ** 2)
        if t:
            add_item("radar", "Strong radar backscatter (buildings, metal)", t["percent_per_year"], f"{t['since_year']} to {t['until_year']}", "Sentinel-1 satellite", t["clear"])
    for k, a in (b.get("official") or {}).items():
        s = a["series"]
        end = int(s.index.max())
        start = max(int(s.index.min()), end - 10)
        start = next((j for j in range(start, end) if j in s.index), None)
        if start:
            # A share in percent does not grow in percent per year, hence points per year
            p = (s[end] - s[start]) / (end - start) if a["unit"] == "%" else rate(s, start, end)
            add_item(k, f"{a['name']} ({a['scope']})", p, f"{start} to {end}", a["source"], points=a["unit"] == "%")
    return output


def _tested(rule: str) -> dict | None:
    """Hit rates from the backtest: {"price": {...}, "rent": {...}}"""
    return (model.accuracy().get("interpretation") or {}).get("rules", {}).get(rule)


def verdict(r: dict) -> str:
    """What the backtest says about a hit rate. Guessing scores 50%."""
    if r["cases"] < 100:
        return "too few cases"
    if r["hits"] - r["uncertainty"] > 0.5:
        return "slightly better than guessing" if r["hits"] < MEDIUM_FROM else "better than guessing"
    return "mostly wrong" if r["hits"] + r["uncertainty"] < 0.5 else "no better than guessing"


def hypotheses(m: dict[str, dict]) -> list[dict]:
    """[{title, text, evidence, counter, confidence, backtest, rule}], strongest first."""
    p = lambda k: m[k]["percent"] if k in m else None
    yes = lambda k, bound: k in m and m[k]["clear"] and m[k]["percent"] >= bound
    falling = lambda k, bound=0.0: k in m and m[k]["clear"] and m[k]["percent"] <= bound
    output = []

    def add_item(rule, title, text, evidence, counter=()):
        r = _tested(rule)
        # House prices decide, as fixed before the evaluation. If rents contradict them, the confidence stays low.
        good = bool(r and verdict(r["price"]) == "better than guessing" and verdict(r["rent"]) != "mostly wrong")
        opposing = [k for k in counter if k in m]
        output.append({"rule": rule, "title": title, "text": text, "evidence": [m[k] for k in evidence if k in m], "counter": [m[k] for k in opposing],
                    "confidence": "medium" if good and not opposing else "low", "backtest": r})

    rent = [k for k in ("rents_region", "rents_country") if k in m][:1]
    if yes("commercial", FAST) and p("residential") is not None and p("commercial") - p("residential") >= 0.5:
        addition = "hardly any new housing was added" if p("residential") < HARDLY else "housing grew more slowly"
        add_item("commercial_outpaces_housing", "Housing could become scarcer",
             f"From 2010 to 2020, commercial and industrial buildings grew while {addition}. If jobs arrive without matching housing, rents and house prices nearby could rise faster than elsewhere.",
             ["commercial", "residential", "built", "radar", "jobs_region", "industry_region", *rent],
             [k for k in ("jobs_region", "population_region", "population") if falling(k)])
    if yes("population", 0) and p("residential") is not None and p("population") > 0 and p("population") - p("residential") >= 1.0:
        add_item("population_outpaces_housing", "It is getting tighter",
             "From 2010 to 2020, the population grew faster than the area of residential buildings. Either buildings are getting taller or there is less space per person. In the second case rents could rise.",
             ["population", "residential", *rent], [k for k in ("population_region",) if falling(k)])
    if yes("commercial", FAST) and yes("residential", FAST) and p("commercial") - p("residential") < 0.5:
        add_item("both_grow", "Housing and commerce kept pace", "From 2010 to 2020, housing and commercial buildings grew at about the same rate. The images show no shortage of housing. These data do not show whether that still holds after 2020.", ["commercial", "residential", "population", "built"],
             [k for k in ("population_region", "jobs_region") if falling(k)])
    if yes("built", FAST) and yes("light", LIGHT):
        add_item("expansion_with_light", "The new development is in use", "More has been built since 2017 and the location is brighter at night. That fits new buildings that are in operation.", ["built", "radar", "light", "industry_region"],
             [k for k in ("industry_region", "jobs_region") if falling(k)])
    if yes("built", 2 * FAST) and "light" in m and m["light"]["percent"] < 0.5:
        add_item("expansion_without_light", "Built, but little activity so far", "Much more has been built without the location getting brighter at night. Possible reasons: still under construction, vacancy, warehouses with little light, or a switch to LEDs.", ["built", "light"],
             [k for k in ("industry_region", "jobs_region") if yes(k, 1.0)])
    if yes("bare", 2 * FAST):
        add_item("bare_soil_grows", "More open ground: mining, storage or construction sites", "Bare soil is increasing. Depending on the location, these are construction sites that will become buildings in the coming years, or growing mining and storage areas. Dry years look similar.", ["bare", "built"])
    if falling("population", -0.1) or falling("population_region", -0.1) or falling("jobs_region", -0.2):
        add_item("shrinks", "Demand could weaken", "Population or jobs are declining. If this continues, rents and house prices there will probably rise more slowly than in the surrounding area.", ["population", "population_region", "jobs_region", *rent],
             [k for k in ("built", "light") if yes(k, LIGHT)])
    return sorted(output, key=lambda h: (h["confidence"] != "medium", h["backtest"] is None, len(h["counter"])))
