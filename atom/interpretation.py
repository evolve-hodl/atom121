"""Interpretation: derive hypotheses from measurements. Fixed, readable rules, no language model.

Every hypothesis keeps three things apart: what was measured, what could be behind it, and what the past says about it.
Rents and house prices are only mentioned together with the hit rate from the backtest. A pattern that did not beat guessing
is still shown as a description of the place, but with the plain statement that nothing follows from it for prices.
The rules read measured changes and their usual variation, never the name or accuracy of a model, so a new model needs no new texts.
Never any buy or sell advice, never price targets. Tested in training/interpretation_check.py, result in models/interpretation.json.
"""
from __future__ import annotations

import pandas as pd

from atom import model
from atom.development import FIRST_YEAR, trend

FAST = 1.0   # percent per year: from here on building area counts as growing
HARDLY = 0.5      # below this it counts as hardly changed
ENOUGH = {"commercial_km2": 0.1, "population": 1000}  # below this, a percentage would be chance
LIGHT = 2.0     # percent per year for night lights
GAP = 0.5       # percent per year between commercial and residential from which one counts as faster
CLEARLY_BETTER = 0.60  # hit rate in the backtest from which "slightly" is dropped
STEADY = {"population": 0.1, "population_region": 0.1, "jobs_region": 0.2, "industry_region": 1.0}  # smaller changes per year count as unchanged
EXPECTED = {"commercial_outpaces_housing": 1, "population_outpaces_housing": 1, "both_grow": 1, "shrinks": -1}  # direction checked in training/interpretation_check.py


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
            n = trend(b["night_lights"].loc[FIRST_YEAR:])  # same start as the built-up area, so that older light is not credited to newer buildings
            since_built = {"percent": n["percent_per_year"], "period": f"{n['since_year']} to {n['until_year']}", "clear": n["clear"]} if n and n["percent_per_year"] is not None else None
            add_item("light", "Night lights", t["percent_per_year"], f"{t['since_year']} to {t['until_year']}", "VIIRS satellite", t["clear"], since_built=since_built)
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
        return "slightly better than guessing" if r["hits"] < CLEARLY_BETTER else "better than guessing"
    return "mostly wrong" if r["hits"] + r["uncertainty"] < 0.5 else "no better than guessing"


def outlook(rule: str) -> dict:
    """What the past says about rents and house prices after this pattern: {status, text}.

    status: supported, chance, contradicted, few or untested. Only "supported" patterns may be read as a hint at what comes next.
    The sentence is built from the stored hit rates, so it changes by itself when the backtest is repeated.
    """
    r = _tested(rule)
    if not r:
        return {"status": "untested", "text": "Nothing is concluded about what comes next."}
    share = lambda x: int(100 * x["hits"] + 0.5)  # rounded like on the Reliability page
    way = "more slowly" if EXPECTED[rule] < 0 else "faster"
    v = {"rents": verdict(r["rent"]), "house prices": verdict(r["price"])}
    good = [k for k, x in v.items() if "better than guessing" in x and not x.startswith("no ")]
    wrong = [k for k, x in v.items() if x == "mostly wrong"]
    facts = (f"In US counties with this pattern, rents later rose {way} than the state median in {share(r['rent'])}% of {r['rent']['cases']} cases, "
             f"house prices in {share(r['price'])}% of {r['price']['cases']}. Guessing scores 50%. ")
    if wrong:
        return {"status": "contradicted", "text": facts + f"For {' and '.join(wrong)} the opposite was more common, so no conclusion about rents or prices is drawn here."}
    if good:
        return {"status": "supported", "text": facts + " and ".join(f"For {k} that is {v[k]}" if n == 0 else f"for {k} {v[k]}" for n, k in enumerate(good)) + ". It was only checked in the US and for whole counties, not for single squares."}
    if all(x == "too few cases" for x in v.values()):
        return {"status": "few", "text": facts + "That is too few cases to judge, so no conclusion about rents or prices is drawn here."}
    return {"status": "chance", "text": facts + "That is no better than guessing, so no conclusion about rents or prices is drawn here."}


def hypotheses(m: dict[str, dict], place: dict | None = None, rain_change: float | None = None) -> list[dict]:
    """[{rule, title, seen, text, against, evidence, outlook}], most useful first.

    seen     what was measured, with numbers and period. True whatever the explanation is.
    text     what could be behind it, always more than one explanation
    against  measurements of this very place that do not fit, never general warnings
    `rain_change`: rain of the last three years against the years before, in percent
    """
    place = place or {}
    p = lambda k: m[k]["percent"] if k in m else None
    yes = lambda k, bound: k in m and m[k]["clear"] and m[k]["percent"] >= bound
    signed = lambda v: f"{v:+.1f}".replace("-", "−")
    a_year = lambda k: f"{signed(p(k))}% a year"
    says = lambda keys: [f"{m[k]['name']}: {a_year(k)}, {m[k]['period']}" for k in keys]
    rising = lambda *keys: [k for k in keys if k in m and p(k) >= STEADY[k]]
    falling = lambda *keys: [k for k in keys if k in m and m[k]["clear"] and p(k) <= -STEADY[k]]
    output = []

    def add_item(rule, title, seen, text, evidence, against=(), tested=None):
        output.append({"rule": rule, "title": title, "seen": seen, "text": text, "against": list(against), "evidence": [m[k] for k in evidence if k in m],
                       "outlook": outlook(tested) if tested else {"status": "untested", "text": "This describes the present and predicts nothing."}})

    # Since 2017: seen directly by satellites
    light = m.get("light", {}).get("since_built")  # only the years in which the new buildings were measured
    if yes("built", FAST) and light and light["clear"] and light["percent"] >= LIGHT:
        add_item("expansion_with_light", "More buildings and more light at night",
                 f"Built-up area {a_year('built')} ({m['built']['period']}), night lights {signed(light['percent'])}% a year ({light['period']}).",
                 "The simplest explanation is that the new buildings and roads are in use. Street lighting or a lit construction site would look the same, and the sensor cannot tell which building the light comes from.",
                 ["built", "radar", "light", "jobs_region", "industry_region"], says(falling("jobs_region", "industry_region")))
    if yes("built", 2 * FAST) and light and light["percent"] < 0.5:
        add_item("expansion_without_light", "More buildings, but not more light at night",
                 f"Built-up area {a_year('built')} ({m['built']['period']}), night lights {signed(light['percent'])}% a year ({light['period']}).",
                 "The buildings may still be under construction, stand empty or need little light, as warehouses do. A switch to LED street lights can also hide an increase.",
                 ["built", "radar", "light"], says(rising("jobs_region", "industry_region")))
    if yes("bare", 2 * FAST):
        size = f"{signed(m['bare']['km2'])} km² of bare soil ({m['bare']['period']})"
        if place.get("kind") == "mine":
            title, text = "The mine or its dumps may be growing", "In a mining area, more bare soil usually means a larger pit, dump or storage area. It does not show how much is being produced."
        elif yes("built", FAST):
            title, text = "Ground is being opened up next to new buildings", "Because the built-up area grows as well, construction sites are a likely reason. Fallow fields, storage yards and dry grass look the same."
        else:
            title, text = "More open ground, cause unknown", "The built-up area does not clearly grow, so there is no sign that this is construction. Fallow fields, storage yards, mining or dry grass are just as possible."
        add_item("bare_soil_grows", title, size + (f", built-up area {a_year('built')}." if "built" in m else "."), text, ["bare", "built"],
                 [f"Rain in the last three years was {-rain_change:.0f}% below the years before, so dry vegetation may explain part of it"] if rain_change is not None and rain_change <= -10 else [])

    # People and jobs. The estimate for the square ends in 2020, the official figures are newer but cover a larger area
    down, up = falling("population", "population_region", "jobs_region"), rising("population_region", "jobs_region")
    if down:
        newer = [k for k in down if k != "population"]
        contrary = says([*up, *(k for k in ("built", "light") if yes(k, LIGHT))])
        seen = ". ".join(says(down)) + "."
        if up and not newer:
            add_item("figures_disagree", "No clear picture of the population", seen,
                     "The estimate for this square ends in 2020 and points down, the newer official figures for the wider area point up. The square may have lost people while the area gained, or the estimate is off. Do not read a decline from this.",
                     [*down, *up], contrary)
        else:
            add_item("shrinks", {"jobs_region": "Fewer jobs in the wider area"}.get(down[0], "Fewer people") if len(down) == 1 else "Fewer people or jobs", seen,
                     "Fewer people or jobs usually mean less demand for housing and shops. Commuters, a single large employer or new boundaries of the statistics can also move these numbers.",
                     [*down, "population_region", "jobs_region"], contrary, "shrinks" if "population" in down else None)

    # 2010 to 2020: estimates of the EU, older than everything above
    g, w = p("commercial"), p("residential")
    if g is not None and w is not None and m.get("population", {}).get("clear"):  # without residents, "housing" in the EU data is mostly misread
        both = f"Commercial and industrial buildings {a_year('commercial')}, housing {a_year('residential')} ({m['commercial']['period']})."
        if yes("commercial", FAST) and g - w >= GAP:
            add_item("commercial_outpaces_housing", "Workplaces were added faster than housing", both,
                     f"The place became more of a work location{' while housing hardly grew' if w < HARDLY else ''}. People may commute in from further away, or the new buildings are warehouses with few jobs. A housing shortage is possible, but the area of buildings alone does not show it.",
                     ["commercial", "residential", "jobs_region"], says(falling("jobs_region", "population_region", "population")), "commercial_outpaces_housing")
        if yes("commercial", FAST) and yes("residential", FAST) and g - w < GAP:
            faster = w - g >= GAP
            add_item("housing_outpaces_commercial" if faster else "both_grow", "Housing was added faster than workplaces" if faster else "Housing and workplaces grew side by side", both,
                     "Homes take up a larger share of the buildings than in 2010. The EU tells homes and workplaces apart by estimate, so a small gap can be an artefact." if faster else "The place grew as a whole, not only as a work location or only as a residential area. A shortage of housing cannot be read from this, and neither can its absence.",
                     ["commercial", "residential", "population"], says(falling("population_region", "jobs_region", "population")), "both_grow")
    if yes("population", 0) and w is not None and p("population") > 0 and p("population") - w >= 1.0:
        add_item("population_outpaces_housing", "More people, but less new housing area", f"Population {a_year('population')}, area of residential buildings {a_year('residential')} ({m['population']['period']}).",
                 "Either people live more densely or new homes are stacked higher. Seen from above, a tower takes no more area than a house, so only building or housing statistics can tell the two apart.",
                 ["population", "residential"], says(falling("population_region")), "population_outpaces_housing")
    return sorted(output, key=lambda h: (h["outlook"]["status"] != "supported", bool(h["against"])))
