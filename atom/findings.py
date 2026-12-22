"""Findings: turn the stored measurements into statements a person can use.

The interface shows nothing but findings. Each one answers three questions:
  headline   what changed, measured, in one sentence
  readings   what it could mean: the measured pattern, possible explanations, what here does not fit them, and the track record
  checks     what to look at next to confirm or reject it

Texts follow from the measured values and their usual noise. They never name the accuracy of a model, that is on the Reliability page.
Rules are plain Python and can be read here. No language model, no prices to expect, never any buy or sell advice.
Every theme is built on its own and stored in data/cache/findings, so the interface starts at once and a source that
fails only leaves its own theme as it was.

  .venv/bin/python -m atom.findings             rebuild all themes
  .venv/bin/python -m atom.findings campuses    rebuild one
"""
from __future__ import annotations

import datetime as dt
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from atom import cache, crop_pipeline, development, interpretation, mining_monitor as mm, model, pipeline, watchlist
from atom.analysis import facts
from atom.sources import climate, geodata, portwatch

SECTION = "findings"
THEMES = {"campuses": "Miners and AI campuses", "places": "Industry and cities", "shipping": "Shipping", "crops": "Crops and climate", "own": "My locations"}
CLEAR_Z = mm.THRESHOLD_Z   # growth of at least this many times the usual noise counts as visible
USE = {"bitcoin": "Bitcoin mining", "ai_hpc": "AI data centre", "mixed": "Bitcoin mining and AI"}
KIND = {"industry": "Industry", "logistics": "Logistics", "residential_area": "Residential area", "port": "Port", "mine": "Mine", "region": "City and region"}
GULF = (47.5, 23.4, 56.4, 30.6)        # lon and lat of the ports behind the Strait of Hormuz
BLACK_SEA = (27.3, 40.9, 42.0, 47.4)   # and of those behind the Bosporus
RED_SEA = (32.2, 11.0, 44.0, 30.2)
# Conflict areas where many ships sail without a signal or the signal is disturbed. Signal counts say little there.
SILENT_AREAS = [GULF, (55.5, 24.0, 58.5, 27.3), RED_SEA, BLACK_SEA]
SILENT_COUNTRIES = ["Bahrain", "Djibouti", "Eritrea", "Iran", "Iraq", "Israel", "Kuwait", "Oman", "Qatar", "Russia", "Saudi Arabia", "Sudan", "Ukraine", "United Arab Emirates", "Yemen"]


# ---------------------------------------------------------------- small helpers

def ident(theme: str, name: str) -> str:
    return f"{theme}-" + re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def number(v: float, decimals: int = 0, signed: bool = False) -> str:
    v = round(float(v), decimals) + 0.0
    return f"{v:{'+' if signed else ''},.{decimals}f}".replace("-", "−")


def points(s: pd.Series, decimals: int = 2) -> list:
    """[[date or year, value], ...] without gaps."""
    s = s.dropna()
    return [[int(i) if isinstance(i, (int, np.integer)) else str(pd.Timestamp(i).date()), round(float(v), decimals)] for i, v in s.items()]


def spark(s: pd.Series, count: int = 36) -> list:
    s = s.dropna()
    if len(s) > count:
        s = s.iloc[np.linspace(0, len(s) - 1, count).round().astype(int)]
    return [round(float(v), 3) for v in s]


def finding(theme: str, name: str, lat: float, lon: float, **more) -> dict:
    """Common shape. direction: up, down, none or unclear (measured, but the measurement cannot tell). score only sorts the list."""
    return {"id": ident(theme, name), "theme": theme, "name": name, "lat": lat, "lon": lon, "sub": "", "half_km": None, "zoom": 12.5,
            "headline": "", "value": "", "unit_note": "", "direction": "none", "score": 0.0, "note": "", "spark": [], "summary": "",
            "charts": [], "readings": [], "checks": [], "measurements": [], "limits": [], "as_of": "", "related": [], **more}


def reading(title: str, seen: str, text: str, record: str, against: list[str] = (), status: str = "untested") -> dict:
    """seen: the measurement behind it. text: possible explanations. against: only what was measured here and does not fit.
    status of the track record: supported, chance, contradicted, few, untested or description (explains the present, nothing to test)."""
    return {"title": title, "seen": seen, "text": text, "record": record, "against": list(against), "status": status}


# ---------------------------------------------------------------- campuses of listed Bitcoin miners

def _until(when: pd.Timestamp, today: pd.Timestamp) -> str:
    days = (when - today).days
    if abs(days) < 45:
        return f"in {days} days" if days > 0 else "today" if days == 0 else f"{-days} days ago"
    months = round(abs(days) / 30.4)
    return f"in {months} months" if days > 0 else f"{months} months ago"


def _campus_schedule(site: dict, df: pd.DataFrame, today: pd.Timestamp) -> dict:
    """The stated date that matters now: the last open one that passed, otherwise the next one, otherwise the last report."""
    hyps = mm.hypotheses(site, df) if len(df) else []
    def answered(t):  # also counts reports that are newer than the latest image
        return any(m["kind"] != "announced_target" and str(m.get("announced", m["date"])) > str(t.get("announced", "")) and mm.target_date(m["date"]) <= mm.target_date(t["date"]) + pd.DateOffset(months=9) for m in site["milestones"])
    open_ = sorted((h for h in hyps if not h.get("reported") and not answered(h["target"])), key=lambda h: mm.target_date(h["target"]["date"]))
    if open_:
        t = open_[0]["target"]
        when = mm.target_date(t["date"])
        state = "passed" if when < today else "soon" if (when - today).days <= 92 else "later"
        return {"state": state, "date": t["date"], "when": str(when.date()), "days": (when - today).days, "distance": _until(when, today), "event": t["event"], "url": t["source_url"]}
    past = sorted((m for m in site["milestones"] if m["kind"] != "announced_target"), key=lambda m: mm.target_date(m["date"]))
    if past:
        m = past[-1]
        return {"state": "done" if m["kind"] == "reported_done" else "delayed", "date": m["date"], "when": str(mm.target_date(m["date"]).date()), "days": None, "distance": "",
                "event": m["event"], "url": m["source_url"]}
    return {"state": "none", "date": "", "when": "", "days": None, "distance": "", "event": "", "url": ""}


def _campus(site: dict, today: pd.Timestamp) -> dict:
    df = mm.monthly(site)
    # Months without radar or optical data at the end do not count, otherwise the site looks more up to date than it is
    measured_months = df[[c for c in mm.SIGNALS if c in df]].dropna(how="all").index
    df = df.loc[:measured_months.max()] if len(measured_months) else df.iloc[0:0]
    sig = mm.construction_signal(df, df.index.max()) if len(df) else {}
    radar, ground = sig.get("strong_m2"), sig.get("cleared_m2")
    ha = lambda s, k="growth_m2": s[k] / 1e4
    box_ha = (2 * site["radius_km"]) ** 2 * 100
    built = bool(radar and radar["z"] >= CLEAR_Z and ha(radar) >= 1)
    cleared = bool(ground and ground["z"] >= CLEAR_Z and ha(ground) >= 2)
    shrunk = bool(radar and radar["z"] <= -CLEAR_Z and ha(radar) <= -1)
    recent = bool(radar and np.isfinite(radar["z_3m"]) and radar["z_3m"] >= CLEAR_Z)
    plan = _campus_schedule(site, df, today)

    if built:
        head = f"{number(ha(radar))} ha of new structures in 12 months" + (", and still growing" if recent else ", little added lately")
        value, direction, main = f"{number(ha(radar), 0, True)} ha", "up", radar
        summary = (f"The area that reflects radar the way metal halls and walls do grew by {number(ha(radar), 1)} ha within a year, {number(100 * ha(radar) / box_ha)}% of the observed square. "
                   + (f"In the last three months alone it gained {number(ha(radar, 'growth_3m_m2'), 1)} ha." if recent else f"The change in the last three months ({number(ha(radar, 'growth_3m_m2'), 1, True)} ha) is too small to tell from the usual noise." if np.isfinite(radar["growth_3m_m2"]) else "The last three months cannot be judged yet."))
    elif cleared:
        head = f"{number(ha(ground))} ha more bare or built-up ground, no new halls yet"
        value, direction, main = f"{number(ha(ground), 0, True)} ha", "up", ground
        summary = ("Only the optical satellite sees a change. Radar, which reacts to metal and walls, does not confirm new structures. "
                   "That fits earthworks, but dry fields look the same.")
    elif shrunk:
        head = f"{number(-ha(radar), 1)} ha fewer structures visible to radar than a year ago"
        value, direction, main = f"{number(ha(radar), 1, True)} ha", "down", radar
        summary = "The area that reflects radar the way metal halls and walls do shrank by more than the usual month-to-month noise."
    elif not sig:
        head = "Not enough recent images to judge construction"
        value, direction, main = "Unclear", "unclear", None
        summary = "Neither radar nor the optical satellite delivered enough usable images lately. This says nothing about whether anything is being built."
    elif not (radar and ground):
        seen_by, gap = ("Radar", "the optical satellite") if radar else ("The optical satellite", "radar")
        head = "No visible construction in the last 12 months"
        value, direction, main = "No change", "none", radar or ground
        summary = f"{seen_by} shows no more change than the usual month-to-month noise. From {gap} there are not enough recent images."
    else:
        head = "No visible construction in the last 12 months"
        value, direction, main = "No change", "none", radar or ground
        summary = "Neither radar nor the optical satellite shows more change than the usual month-to-month noise."

    # Readings: what the images show next to what the company said. They cannot tell whether a date will hold.
    rel = mm.reliability()
    p = rel["primary"] if rel else None
    proven = bool(p and p["p_not_better_than_baseline"] < 0.05)
    record = (f"Images alone {'gave a usable hint' if proven else 'have not been able to tell'} whether a campus will be ready on time. The rule “visible growth means on schedule” was right in {p['hits']} of {p['cases']} past projects, "
              f"always answering “on schedule” in {round(p['baseline_always_on_track'] * p['cases'])}. It caught {p['behind_caught']} of {p['behind_cases']} delays.") if p else "It has not been tested whether images can tell if a date will hold."
    status = "supported" if proven else "chance" if p else "untested"
    describes = "It predicts nothing and was not tested."
    readings, checks, who = [], [], site["operator"].split(" (")[0]
    inside = "Fit-out inside finished halls is invisible to satellites, and that is where several past delays happened."
    grew = f"{number(ha(radar), 1, True)} ha of structures visible to radar in 12 months" if built else f"{number(ha(ground), 1, True)} ha of bare or built-up ground in 12 months, no new structures on radar" if cleared else "No change beyond the usual noise in 12 months"
    lately = f", {number(ha(radar, 'growth_3m_m2'), 1, True)} ha of it in the last three" if built and recent else ", without a clear change in the last three" if built else ""
    if not sig:
        pass  # without a measurement there is nothing to compare with the schedule
    elif plan["state"] in ("passed", "soon"):
        seen = f"{grew}{lately}. " + (f"The stated date passed {plan['distance']}." if plan["state"] == "passed" else f"The stated date is {plan['distance'].removeprefix('in ')} away.")
        if built and recent:
            readings.append(reading("Building goes on around the stated date", seen, "The stated phase may still be unfinished, or a later phase is already going up next to it. Which one it is depends on where in the square the new structures stand.", record, status=status))
        elif built:
            readings.append(reading("Outer construction has slowed down", seen, f"The shell may be finished with work continuing inside, or construction may be paused. Both look the same from above. {inside}", record, status=status))
        elif cleared:
            readings.append(reading("Ground has changed, but no new halls are visible", seen, "If the stated date depends on new halls, they should be visible by now. If it is about a power connection or existing halls, nothing has to show up.", record, status=status))
        else:
            readings.append(reading("Nothing new is visible around the stated date", seen, "The halls may have been finished more than a year ago, existing halls may be converted, or the project may be behind. The images cannot tell these apart.", record, status=status))
        checks.append(f"Look for a completion notice or a new date in {who}'s latest quarterly report.")
        if built and recent:
            checks.append("Find the new structures on the map and compare them with the site plan of the stated phase.")
        if plan["state"] == "soon":
            checks.append(f"Come back after the next monthly radar image. The stated date is {dt.date.fromisoformat(plan['when']):%d %b %Y}.")
    elif plan["state"] == "later":
        seen = f"{grew}{lately}. The next stated date is {plan['distance'].removeprefix('in ')} away."
        if built or cleared:
            readings.append(reading("Work is visible ahead of the next stated date", seen, f"The site is changing, which fits the plan. It does not show whether the date will hold. {inside}", record, status=status))
        else:
            readings.append(reading("No work visible yet for the next stated date", seen, "New halls would still have to appear. A conversion of existing halls would not be visible at all.", record, status=status))
        checks.append("Watch whether the radar curve starts to rise or keeps rising over the next three months.")
    elif built or cleared:
        # Growth over 12 months only points to a new phase if it came after the last reported one
        after, line = False, mm.smooth(df["strong_m2" if built else "cleared_m2"]).dropna()
        newer = plan["state"] == "done" and bool((line.index > plan["when"]).any())
        if plan["state"] == "done" and len(line[line.index <= plan["when"]]):
            after = line.iloc[-1] - line[line.index <= plan["when"]].iloc[-1] >= CLEAR_Z * main["noise_m2"]
        title, text = {"done": ("Building goes on after the last reported phase", "A next phase may have started, or the last one is still being completed.") if after else
                               ("The growth may belong to the phase already reported as done", "Since that report the images show no clear further growth, so there is no sign of a next phase yet." if newer else "The report is as recent as the latest images, so nothing can be said yet about what came after it."),
                       "delayed": ("Work is visible after the reported delay", "The site is not standing still. How far the delayed phase has come cannot be read from the images.")}.get(
                           plan["state"], ("Work is visible, but no date is on record here", "The company may have announced a phase that is missing in this app, or the work has not been announced."))
        readings.append(reading(title, f"{grew}{lately}.", text + " Neighbouring construction inside the observed square would look the same.", describes, status="description"))
        checks.append(f"Search {who}'s announcements for a new phase or tenant at this site.")
    if shrunk:
        readings.insert(0, reading("Something that reflects radar has gone", f"{number(ha(radar), 1, True)} ha of structures visible to radar in 12 months.", "Containers or machines may have been removed, or parked vehicles and stored material have moved away. It does not show whether machines are running.", describes, status="description"))
        checks.append(f"Look for sold or relocated machines in {who}'s latest quarterly report.")
    if cleared and not built:
        checks.append("Compare the aerial images: graded ground has sharp edges and access roads, a dry field does not.")
    if direction != "none":
        checks.append("Swipe between the aerial images on the map and see whether the new area belongs to this campus.")
    if not site["verified"]:
        checks.append("The coordinates of this campus are not confirmed. Check on the map that the square covers the right place.")

    charts = []
    marks = [{"date": str(mm.target_date(m["date"]).date()), "kind": m["kind"], "label": m["event"], "stated": m["date"], "url": m["source_url"]} for m in site["milestones"]]
    for column, title, note in (("strong_m2", "Structures visible to radar", "Sentinel-1, one image per month, always the same orbit. Area brighter than −5 dB: metal roofs and walls, containers, substations. It indicates halls, it does not count them."),
                                ("cleared_m2", "Bare or built-up ground", "Sentinel-2 from 2023, clearest image of the month, own land cover model. Dry months can make fields look bare.")):
        if column in df:
            s = df[column] / 1e4
            charts.append({"title": title, "unit": "ha", "decimals": 1, "note": note, "band": round(mm.noise(s), 2), "marks": marks, "highlight_from": str((df.index.max() - pd.DateOffset(months=12)).date()),
                           "series": [{"name": "Trend", "role": "main", "points": points(mm.smooth(s))}, {"name": "Single months", "role": "dots", "points": points(s)}]})
    measured = []
    for key, name, source in (("strong_m2", "Structures visible to radar", "Sentinel-1"), ("cleared_m2", "Bare or built-up ground", "Sentinel-2")):
        if key in sig:
            v = sig[key]
            measured.append({"name": name, "value": f"{number(ha(v), 1, True)} ha", "period": "12 months", "clear": abs(v["z"]) >= CLEAR_Z, "strength": f"{number(min(abs(v['z']), 99), 1)}{'+' if abs(v['z']) > 99 else ''} × usual noise", "source": source})
    if "heat_diff_c" in df and df["heat_diff_c"].notna().any():
        measured.append({"name": "Warmer or cooler than surroundings", "value": f"{number(df['heat_diff_c'].dropna().iloc[-12:].mean(), 1, True)} °C", "period": "last 12 months with images", "clear": False, "strength": "not usable, see Reliability", "source": "Landsat 8/9"})

    share = max(ha(radar) if built else 0, 0.35 * ha(ground) if cleared else 0) / box_ha
    score = (28 + 220 * share if direction == "up" else 26 if direction == "down" else 4)
    score += {"passed": 24, "soon": 20, "later": 6}.get(plan["state"], 0) if readings else 0
    score -= 12 if cleared and not built else 0
    note = {"passed": f"Stated date passed {plan['distance']}", "soon": f"Stated date {plan['distance']}", "later": f"Next stated date {plan['distance']}", "done": "Last phase reported done", "delayed": "Delay reported", "none": "No stated date"}[plan["state"]]
    s = mm.smooth(df["strong_m2"] / 1e4) if "strong_m2" in df else pd.Series(dtype=float)
    f = finding("campuses", site["name"], site["lat"], site["lon"], sub=f"{USE[site['use']]}, {who}" + (f", {number(site['capacity_mw'])} MW stated" if site.get("capacity_mw") else ""),
                half_km=site["radius_km"], zoom=14.0, headline=head, value=value, unit_note="12 months", direction=direction, score=min(score, 99), note=note, spark=spark(s), summary=summary, charts=charts,
                readings=readings, checks=checks[:4], measurements=measured, as_of=str(df.index.max().date())[:7] if len(df) else "",
                limits=[inside, "The observed square is 2 × 2 km. Neighbouring projects inside it count as well."] + ([] if site["verified"] else ["The location of this campus could not be confirmed on satellite images."]))
    f["schedule"], f["still_growing"] = plan, built and recent
    f["milestones"] = sorted(marks, key=lambda m: m["date"])
    f["operator"], f["capacity_mw"], f["verified"] = site["operator"], site.get("capacity_mw"), site["verified"]
    # Activity per month for the overview: growth of the radar trend over three months, in hectares
    f["activity"] = points((s - s.shift(3)).loc["2022-01":], 1)
    f["activity_noise"] = round(mm.noise(df["strong_m2"] / 1e4), 2) if "strong_m2" in df else None
    return f


def campuses() -> list[dict]:
    today = pd.Timestamp.today().normalize()
    return [_campus(s, today) for s in mm.load_sites()]


# ---------------------------------------------------------------- industry and cities

CHECKS = {
    "commercial_outpaces_housing": "Look up housing permits for the county or district since 2020. The building data end there.",
    "population_outpaces_housing": "Look at the aerial images: are towers replacing houses, or is the same housing simply fuller?",
    "both_grow": "The building data end in 2020. Look for newer permit statistics before relying on it.",
    "housing_outpaces_commercial": "The building data end in 2020. Look for newer permit statistics before relying on it.",
    "expansion_with_light": "Compare with local job figures: more light and more jobs together point to real use.",
    "expansion_without_light": "Look at the newest aerial image for parked cars and lorries, the simplest sign that buildings are in use.",
    "bare_soil_grows": "Swipe through the aerial images: construction sites change their shape every year, open desert does not.",
    "figures_disagree": "Look up the population of the town itself. It is closer to this square than the regional figure.",
    "shrinks": "Check the official population series of the coming year before treating this as a trend.",
}


def _rain_change(weather: pd.DataFrame | None) -> float | None:
    """Rain of the last three full years against the years before, since the first year of the area measurement, in percent."""
    rain = weather["rain"].dropna().loc[development.FIRST_YEAR:] if weather is not None and len(weather) else pd.Series(dtype=float)
    return 100 * (rain.iloc[-3:].mean() / rain.iloc[:-3].mean() - 1) if len(rain) >= 6 else None


def _place(place: dict) -> dict | None:
    b = development.report(place, read_only=True)
    f = b["areas"]
    if f is None or not len(f):
        return None
    m = interpretation.measurements(b)
    km2 = (2 * place["half_width_km"]) ** 2
    t = development.trend(f["built"], at_least=0.005 * km2)
    title = place["name"]
    since = int(f.index[0])
    if not t or not t["clear"]:
        head, value, direction, score = f"No clear growth since {since}", "No change", "none", 6
        if t:
            head = f"No clear change since {since}: the difference is within the usual variation"
        summary = "The built-up area moved by less than three times its usual year-to-year variation. Any trend here could be chance."
    else:
        # The trend line can start below zero where nothing stood at first. The headline counts from zero, like the summary
        start = max(t["since"], 0)
        c = max(t["until"], 0) - start
        direction = "up" if c > 0 else "down"
        value = f"{number(c, 0 if abs(c) >= 10 else 1, True)} km²"
        ratio = t["until"] / start if start > 0 else math.inf
        amount = number(abs(c), 0 if abs(c) >= 10 else 1)
        if c > 0 and start < 2 and ratio > 5:
            head = f"A new built-up area of {amount} km² has appeared since {since}"
        elif c > 0 and ratio >= 1.8:
            head = f"Built-up area has {'more than ' if ratio > 2.1 else 'nearly ' if ratio < 1.95 else ''}{'tripled' if ratio >= 3 else 'doubled'} since {since}" if ratio < 3 or ratio >= 3.1 else f"Built-up area has tripled since {since}"
        else:
            head = f"{amount} km² {'more' if c > 0 else 'less'} built-up area since {since}, {number(abs(t['percent']))}% {'more' if c > 0 else 'less'} than before"
        summary = f"Built-up land went from about {number(start, 1)} to {number(t['until'], 1)} km² within the observed {2 * place['half_width_km']:.0f} × {2 * place['half_width_km']:.0f} km."
        score = 22 + 150 * abs(c) / km2
    # Do other satellites agree?
    signals = [(k, n) for k, n in (("light", "night lights"), ("radar", "radar")) if k in m]
    agree = [n for k, n in signals if m[k]["clear"] and (m[k]["percent"] > 0) == (direction == "up")]
    if direction != "none" and signals:
        others, listed = [n for _, n in signals if n not in agree], lambda names: " and ".join(names).capitalize()
        if agree:
            summary += f" {listed(agree)} clearly {'rose' if direction == 'up' else 'fell'} as well" + (", measured by other satellites." if not others else ".")
            score += 5 * len(agree) if not others else 0
        if others:
            summary += f" {listed(others)} did not clearly move the same way."
    readings, checks = [], []
    for h in interpretation.hypotheses(m, place, _rain_change(b.get("weather")))[:3]:
        readings.append({**reading(h["title"], h["seen"], h["text"], h["outlook"]["text"], h["against"], h["outlook"]["status"]),
                         "evidence": [f"{v['name']}: {number(v['percent'], 1, True)}{' points' if v.get('points') else '%'} per year, {v['period']}, {v['source']}" for v in h["evidence"][:4]]})
        checks.append(CHECKS[h["rule"]])
    if direction != "none":
        checks.append("Swipe between the aerial images and turn on “New since 2017” to see where exactly it grew.")
    charts = [{"title": "Built-up area", "unit": "km²", "decimals": 1, "note": "Own model on Sentinel-2, 10 m per pixel, one image per year.", "band": None, "marks": [],
               "series": [{"name": "Built-up area", "role": "main", "points": points(f["built"])}]}]
    if b.get("night_lights") is not None:
        n = b["night_lights"]
        charts.append({"title": "Light at night", "unit": "", "decimals": 0, "note": f"VIIRS satellite, {int(n.index[0])} = 100. Switching to LEDs can make places look darker.", "band": None, "marks": [], "series": [{"name": "Brightness", "role": "main", "points": points(100 * n / n.iloc[0], 1)}]})
    if b.get("radar") is not None and len(b["radar"]):
        charts.append({"title": "Structures visible to radar", "unit": "km²", "decimals": 1, "note": "Sentinel-1, 20 m per pixel. Buildings, metal, ships and containers.", "band": None, "marks": [], "series": [{"name": "Strong reflection", "role": "main", "points": points(b["radar"]["strong_km2"])}]})
    g = b.get("buildings")
    if g is not None and len(g):
        charts.append({"title": "Housing and commercial buildings", "unit": "km²", "decimals": 1, "note": "EU data (GHSL), building footprints. Ends in 2020, and that value is extrapolated by the EU.", "band": None, "marks": [],
                       "series": [{"name": "Residential", "role": "main", "points": points(g["residential_km2"])}, {"name": "Commercial and industrial", "role": "second", "points": points(g["commercial_km2"])}]})
    if b.get("weather") is not None and len(b["weather"]):
        charts.append({"title": "Rain per year", "unit": "mm", "decimals": 0, "note": "NASA POWER, about 50 km resolution. Dry years make fields look like bare soil.", "band": None, "marks": [], "series": [{"name": "Rain", "role": "main", "points": points(b["weather"]["rain"].loc[2000:], 0)}]})
    satellite_keys = ("built", "bare", "light", "radar")
    measured = [{"name": v["name"].replace(" (construction site, mining, storage, desert)", "").replace(" (buildings, metal)", ""), "value": f"{number(v['percent'], 1, True)}{' points' if v.get('points') else '%'} per year", "period": v["period"],
                 "clear": v["clear"] if k in satellite_keys else None, "strength": ("clear" if v["clear"] else "within usual variation") if k in satellite_keys else "official figure" if k.endswith(("_region", "_country")) else "estimate", "source": v["source"]} for k, v in m.items()]
    out = finding("places", title, place["lat"], place["lon"], sub=f"{KIND.get(place['kind'], place['kind'])}, {2 * place['half_width_km']:.0f} × {2 * place['half_width_km']:.0f} km", half_km=place["half_width_km"], zoom=12.2,
                  headline=head, value=value, unit_note=f"since {since}", direction=direction, score=min(score, 95), note=(f"{len(agree) + 1} of {len(signals) + 1} satellites agree" if direction != "none" and signals else "Within the usual variation"),
                  spark=spark(f["built"]), summary=summary, charts=charts, readings=readings, checks=list(dict.fromkeys(checks))[:4], measurements=measured, as_of=str(f["day"].iloc[-1])[:10],
                  limits=["One image per year: drought, snow and season can look like change.", "Official figures cover the whole county, region or country, not this square."]
                  + (["EU building data (GHSL) could not be loaded this time, so housing, commercial buildings and population are missing here, not zero."] if "buildings" in b.get("missing", []) else []))
    out["growth"] = True
    out["per_year"] = round(m["built"]["percent"], 1) if "built" in m else None
    return out


def places() -> list[dict]:
    def attempt(o):
        try:
            return _place(o)
        except Exception as e:
            print(f"[findings] {o['name']}: {e!r}", flush=True)
            return None
    with ThreadPoolExecutor(4) as pool:
        return [f for f in pool.map(attempt, development.test_locations()) if f]


# ---------------------------------------------------------------- shipping

AIS = "Only ships with their signal switched on are counted. In conflict areas many sail without it, so real traffic is higher than shown."


def _in(box: tuple, lat: float, lon: float) -> bool:
    return box[0] <= lon <= box[2] and box[1] <= lat <= box[3]


def silent(lat: float, lon: float) -> bool:
    return any(_in(b, lat, lon) for b in SILENT_AREAS)


def _strait_chart(ident_: str, name: str) -> tuple[list, list]:
    if ident_ not in portwatch.STRAITS:  # the source limits requests, so only the main straits have a history
        return [], []
    try:
        every = portwatch.strait(ident_)["n_total"]
        s, usual = every.rolling(28).mean().dropna(), float(every["2023-01":"2023-10"].mean())
    except Exception as e:
        print(f"[findings] strait {name}: {e!r}", flush=True)
        return [], []
    s = s[s.index >= "2022-06-01"].iloc[::-1].iloc[::7].iloc[::-1]
    return [{"title": f"Ships with a signal per day, {name}", "unit": "ships", "decimals": 0, "note": "28-day average, IMF PortWatch.", "band": None, "marks": [], "reference": {"value": round(usual, 1), "label": "2023 average"}, "series": [{"name": "Ships with a signal", "role": "main", "points": points(s, 1)}]}], spark(s)


def _port_rows(ports: list[dict]) -> list[dict]:
    return [{"name": p["name"], "value": f"{number(p['change'], 0, True)}%", "period": f"{p['before']} to {p['current']} ships in 28 days", "clear": abs(p["change"]) >= 25, "strength": "signals only" if silent(p["lat"], p["lon"]) else p["country"], "source": "IMF PortWatch"} for p in ports]


def shipping() -> list[dict]:
    straits, ports = geodata.read("straits"), geodata.read("ports")
    info = geodata.TARGET / "info.json"
    until = (cache.json.loads(info.read_text()) if info.exists() else {}).get("until", "")
    by_name = {m["name"]: m for m in straits.values()}
    ch = lambda n: by_name[n]["change"] if n in by_name and by_name[n]["change"] is not None else 0.0
    out, used = [], set()
    context = yaml.safe_load((watchlist.CONFIG / "shipping_context.yaml").read_text(encoding="utf-8")) or {}

    def strait(name: str, headline: str, summary: str, readings: list, checks: list, score: float, title: str | None = None, more: list = (), extra_ports: list = ()):
        m = by_name[name]
        charts, line = _strait_chart(m["id"], name)
        for other in more:
            charts += _strait_chart(by_name[other]["id"], other)[0]
        rows = [{"name": n, "value": f"{number(ch(n), 0, True)}%", "period": f"{number(by_name[n]['before'])} to {number(by_name[n]['current'])} ships per day", "clear": abs(ch(n)) >= 15, "strength": "signals only, against 2023" if silent(by_name[n]["lat"], by_name[n]["lon"]) else "against 2023", "source": "IMF PortWatch"} for n in (name, *more)]
        out.append(finding("shipping", title or name, m["lat"], m["lon"], sub="Strait" if not title else f"Shipping, {name}", zoom=5.0, headline=headline, value=f"{number(m['change'], 0, True)}%", unit_note="against 2023",
                           direction="up" if m["change"] > 0 else "down", change=m["change"], score=score, note=f"{number(m['current'])} ships a day, {number(m['before'])} in 2023", spark=line, summary=summary, charts=charts, readings=readings, checks=checks,
                           measurements=rows + _port_rows(list(extra_ports)), limits=[AIS, "The comparison period is January to October 2023, before the crises in the Red Sea and at Hormuz."], as_of=until))
        used.update((name, *more))

    changed = [p for p in ports.values() if p["change"] is not None]
    inside = lambda box: sorted((p for p in changed if _in(box, p["lat"], p["lon"]) and p["before"] >= 60), key=lambda p: -p["before"])
    untested = "This reading combines several measurements. No past cases were checked."
    against_2023 = lambda n: f"{number(abs(ch(n)))}% {'fewer' if ch(n) < 0 else 'more'}"

    def hidden(name: str, headline: str, summary: str, text: str, against: list, checks: list, box: tuple, title: str | None = None, more: list = ()):
        """A count that cannot be told apart from ships sailing without a signal. Never shown as more or less traffic."""
        near = inside(box)
        strait(name, headline, summary, [reading("The size of the real drop is unknown", f"{number(by_name[name]['current'])} ships a day with a signal, {number(by_name[name]['before'])} in 2023.", text, untested, against)], checks, 30, title=title, more=more, extra_ports=near[:10])
        used.update(p["id"] for p in near)
        out[-1].update(direction="unclear", value="Unclear", unit_note=f"signals {number(ch(name), 0, True)}%", note=f"{number(by_name[name]['current'])} ships a day with a signal, {number(by_name[name]['before'])} in 2023",
                       other_counts=context.get(name, []))

    if ch("Strait of Hormuz") <= -25:
        hidden("Strait of Hormuz", f"Ship signals down {number(-ch('Strait of Hormuz'))}%, real traffic unknown",
               f"PortWatch sees {number(by_name['Strait of Hormuz']['current'])} ships a day with their signal on, {number(by_name['Strait of Hormuz']['before'])} in 2023. That is not the real traffic: many ships cross with the signal switched off.",
               "Both are likely: fewer ships cross, and many of those that do are invisible to this source. The ports behind the strait do not settle it, because ships there can be silent too.",
               ["Counts that include silent ships and estimates of oil volumes show clearly more traffic than the signals."],
               ["Read the other counts below and look for newer ones from the same sources.", "Check official export figures of Gulf producers. They lag by one to two months.", "Look at the port images on the map: ships at berth are visible from above even without a signal."], GULF)
    if ch("Bab el-Mandeb") <= -25:
        hidden("Bab el-Mandeb", f"Fewer ship signals in the Red Sea, {number(-ch('Bab el-Mandeb'))}% below 2023",
               f"The Suez Canal shows {against_2023('Suez Canal')} signals than in 2023, the Cape of Good Hope {against_2023('Cape of Good Hope')}.",
               ("More ships around Africa fit a detour. " if ch("Cape of Good Hope") >= 15 else "Traffic around Africa is not clearly higher, so a detour alone does not explain the drop. ") + "How many still avoid the Red Sea is open, because ships in this conflict area also sail without a signal.",
               ["The canal's own count can grow while the signals hardly move."],
               ["Compare with the monthly count of the Suez Canal Authority.", "Compare with published container freight rates for Asia to Europe."], RED_SEA, title="Red Sea", more=("Suez Canal",))
    if ch("Bosporus") <= -25:
        hidden("Bosporus", f"{number(-ch('Bosporus'))}% fewer ship signals than in 2023, cause open",
               "The Bosporus is the only way out of the Black Sea, where ships are attacked and signals are disturbed. Fewer signals can mean fewer ships or more silent ones.",
               "If the drop is real, less grain, oil and metal leaves the Black Sea. If ships only went silent, trade is unchanged. The signals alone cannot decide this.",
               ["Before the signals fell in summer 2026, the official Turkish count was already higher than the count from signals."],
               ["Look for the official Turkish passage count for the third quarter of 2026.", "Compare with official grain and crude export figures. They lag by one to two months."], BLACK_SEA)
        used.add("Kerch Strait")
    if ch("Cape of Good Hope") >= 15:
        strait("Cape of Good Hope", f"{number(ch('Cape of Good Hope'))}% more ships take the way around Africa than in 2023",
               "This route lies outside the conflict areas, so its count is more dependable than the one in the Red Sea.",
               [reading("Longer routes tie up ships", f"{number(by_name['Cape of Good Hope']['current'])} ships a day, {number(by_name['Cape of Good Hope']['before'])} in 2023.", "The way around Africa takes roughly one to two weeks longer between Asia and Northern Europe. The same trade then needs more ships, which can keep freight capacity scarce.", untested,
                        ["New ships delivered since 2023 may already cover the longer routes.", "The Cape also gains from trade that never used the canal."])],
               ["Watch the Suez Canal count: when carriers return there, the Cape traffic should fall.", "Compare with published container freight rates for Asia to Europe."], 62)
    texts = {("Panama Canal", False): ("Fewer slots or less demand", "The canal depends on lake water, which limits the number of slots in dry years. Shippers may also have chosen another route, or larger ships carry the same cargo in fewer passages."),
             ("Panama Canal", True): ("More slots or more demand", "The canal may have enough lake water for all slots, or shippers have moved here from other routes. The count does not show how much cargo the ships carry.")}
    for name, m in by_name.items():
        if name in used or m["change"] is None or m["before"] < 8:
            continue
        big = abs(m["change"]) >= 15
        if not big and not m["main"]:
            continue
        r = texts.get((name, m["change"] > 0))
        sign = "below" if m["change"] < 0 else "above"
        strait(name, f"Ship traffic {number(abs(m['change']))}% {sign} 2023" if big else f"Ship traffic little changed: {number(m['change'], 0, True)}% against 2023" if abs(m["change"]) < 5 else f"Ship traffic {number(abs(m['change']))}% {sign} 2023, below the 15% this app treats as clear",
               f"{number(m['current'])} ships a day passed in the last 28 days, {number(m['before'])} in the 2023 average.",
               [reading(r[0], f"{number(m['current'])} ships a day, {number(m['before'])} in 2023.", r[1], "No past cases were checked.")] if r and big else [],
               ["Compare with the ports on both sides before drawing a conclusion from the strait alone."] if big else [], (min(20 + 0.7 * abs(m["change"]), 70) if m["main"] else min(8 + 0.4 * abs(m["change"]), 40)) if big else 5)
        if not big:
            out[-1]["direction"] = "none"
    # Single ports with a large swing that no strait explains
    rest = sorted((p for p in changed if p["id"] not in used and not silent(p["lat"], p["lon"]) and p["before"] >= 120 and abs(p["change"]) >= 45), key=lambda p: -abs(p["change"]) * math.sqrt(p["before"]))
    for p in rest[:12]:
        near = sorted((q for q in changed if q["country"] == p["country"] and q["id"] != p["id"]), key=lambda q: -q["before"])[:6]
        same = [q for q in near if q["change"] * p["change"] > 0 and abs(q["change"]) >= 15]
        gone, jump = p["change"] <= -90, p["change"] >= 80
        wide = len(same) > len(near) / 2
        moved = f"{len(same)} of the {len(near)} largest other ports in {p['country']} moved clearly in the same direction."
        if jump or gone:
            title = "Check the data first"
            text = ("Ship calls rarely grow this much within a year. Incomplete signals a year ago would look the same. If the number is right, a new terminal or a rerouted service could explain it." if jump else
                    "A port rarely loses nearly all its traffic within a year. Missing signals would look the same. If the number is right, a closure or a move to another port could explain it.")
        elif wide:
            title, text = "Several ports of the country moved together", "The cause may lie outside this port, for example in trade, weather, sanctions or signal coverage in the whole country."
        elif same:
            title, text = "Only part of the country moved the same way", "The cause may be local or shared with a few other ports. The counts alone do not separate the two."
        else:
            title, text = "The change is limited to this port", "A local cause is more likely, such as " + ("a new terminal or a service that moved here." if p["change"] > 0 else "maintenance, a strike or a service that moved to a neighbouring port.")
        out.append(finding("shipping", p["name"], p["lat"], p["lon"], sub=f"Port, {p['country']}", zoom=12.3, headline=("Hardly any ship signals recorded any more" if gone else f"{number(abs(p['change']))}% {'fewer' if p['change'] < 0 else 'more'} ship calls recorded than a year ago"),
                           value=f"{number(p['change'], 0, True)}%", unit_note="in a year", direction="up" if p["change"] > 0 else "down", score=min(12 + 0.35 * abs(p["change"]), 48) - (18 if jump else 0), note=f"{p['current']} ships in 28 days, {p['before']} a year ago",
                           summary=(f"Compared with the {len(near)} largest other ports in {p['country']}." if near else "There is no second port in this country to compare with."),
                           readings=[reading(title, f"{p['current']} ships in 28 days, {p['before']} a year ago. {moved}", text, "No past cases were checked.")] if near else [],
                           checks=["Analyse the port area for new or removed terminals with “Measure change here”.", "Look for notices from the port authority for the last three months."],
                           measurements=_port_rows([p, *near]), limits=[AIS, "Single ports vary a lot. Below about 10% a change means little."], as_of=until))
    return out


# ---------------------------------------------------------------- crops and climate

def _rank_words(rank: float | None, what: str) -> str | None:
    if rank is None:
        return None
    n = round(rank / 100 * crop_pipeline.COMPARISON_YEARS)
    years = crop_pipeline.COMPARISON_YEARS
    return f"{what} lower than in all {years} previous years" if n == 0 else f"{what} higher than in all {years} previous years" if n == years else f"{what} higher than in {n} of the {years} previous years"


def crops() -> list[dict]:
    out, regions = [], geodata.read("cropland")
    dry, wet = [], []
    untested = "Plant condition measures stress, not yield. No past cases were checked."
    for name, m in regions.items():
        ranks = {"Plant condition": m["vhi_rank"], "Rain, 90 days": m["rain_rank"], "Soil moisture, 90 days": m["soil_rank"]}
        low, high = [k for k, v in ranks.items() if v is not None and v <= 10], [k for k, v in ranks.items() if v is not None and v >= 90]
        if m["rain_rank"] is not None and m["rain_rank"] <= 15:
            dry.append(m["name"])
        if m["rain_rank"] is not None and m["rain_rank"] >= 85:
            wet.append(m["name"])
        weak, strong = len(low) >= 2 or "Plant condition" in low, "Plant condition" in high and not low
        season, crop = m["season"], m["crop"].lower()
        short = m["name"].split(",")[0]
        if weak:
            dry_ground = [k for k in low if k != "Plant condition"]
            head = (f"{m['crop']} under stress: plants among the weakest in 20 years" if "Plant condition" in low else f"Unusually dry for {crop}, plants still {'normal' if (m['vhi_rank'] or 50) > 25 else 'weak'}")
            direction, score = "down", (34 + 11 * len(low)) if season else 10
            if dry_ground and "Plant condition" in low:
                title, text = "The plants are probably short of water", "Weak plants and too little water point the same way. If this lasts, the yield could fall below average. Irrigated fields cope better."
            elif not dry_ground:
                title, text = "The plants are weak, but not from lack of water", "Water is not unusually short. Heat, late sowing, disease or long cloud cover would look the same."
            else:
                title, text = "Water is short, the plants do not clearly show it", "Plants often react some weeks later. Irrigation or reserves deeper in the ground could also prevent damage."
            if m["crop"] == "Oil palm":
                text += " Oil palm is harvested all year and usually reacts to drought only many months later."
            readings = [reading(title, "Among the lowest of the last 20 years: " + ", ".join(k.split(",")[0].lower() for k in low) + ".", text, untested, [f"{k} is among the highest of the last 20 years" for k in high])]
        elif strong:
            head, direction, score = f"{m['crop']} in very good condition: better than in at least 18 of 20 years", "up", 30 if season else 8
            readings = [reading("Good conditions so far", "Plant condition is among the highest of the last 20 years.", "Plants are greener and cooler than usual. That favours a good yield, but the weeks before harvest still decide, and too much rain then can do damage.", untested)]
        else:
            short_of = {"Rain, 90 days": "rain", "Soil moisture, 90 days": "soil moisture"}
            head = f"{'Soybean' if m['crop'] == 'Soybeans' else m['crop']} plants not weak, but very little {short_of[low[0]]}" if low else f"{m['crop']} within the usual range"
            direction, score, readings = "none", 6 if low and season else 3, []
        if not season:  # nothing to conclude for the harvest, so only the measurement remains
            head, readings = head + ", outside the season", []
        measured = [{"name": k, "value": f"{number(v)} of 100" if v is not None else "no data", "period": m["week"] if k == "Plant condition" else f"until {m['weather_until']}", "clear": v is not None and (v <= 10 or v >= 90), "strength": "rank in 20 years, 50 is usual", "source": "NOAA" if k == "Plant condition" else "NASA POWER"} for k, v in ranks.items()]
        summary = ". ".join(filter(None, [_rank_words(m["vhi_rank"], "Plant condition is"), _rank_words(m["rain_rank"], "Rain in the last 90 days was"), _rank_words(m["soil_rank"], "Soil moisture was")])) + "."
        if direction != "none" and not season:
            summary += " The region is outside its growing season, so this says little about the next harvest."
        out.append(finding("crops", m["name"], m["lat"], m["lon"], sub=f"Growing region, {'in season' if season else 'outside the season'}", zoom=5.2, headline=head, value=f"{number(m['vhi_rank'])}/100" if m["vhi_rank"] is not None else "", unit_note="plant condition rank", direction=direction, score=score,
                           note="Growing season" if season else "Outside the season", summary=summary, readings=readings, measurements=measured, as_of=min(m["weather_until"], m.get("plants_until") or m["weather_until"]), region=name, short=short,
                           checks=["Compare with neighbouring growing regions on the map: a single weak region is often offset by others.", "Come back in two to three weeks. Stress that lasts longer than a month matters most."] if direction != "none" else [],
                           limits=["Weather comes from three points in the growing area at about 50 km resolution.", "Plant condition combines greenness and temperature. It measures stress, not yield."]))

    def charts(f):
        try:
            region = next(r for r in crop_pipeline.region_list() if r["name"] == f["region"])
            p, w = crop_pipeline.season_comparison(region)
            w = w.iloc[::7]
            f["charts"] = [{"title": title, "unit": unit, "decimals": 0, "note": note, "band": None, "marks": [], "series": [{"name": "Last 12 months", "role": "main", "points": points(d["current"], 0)}, {"name": "20-year average", "role": "reference", "points": points(d["medium"], 0)}]}
                           for d, title, unit, note in ((p, "Plant condition", "", "NOAA Vegetation Health, 0 to 100, only the area where this crop grows."), (w, "Rain added up over 12 months", "mm", "NASA POWER."))]
            f["spark"] = spark(p["current"])
        except Exception as e:
            print(f"[findings] crops {f['name']}: {e!r}", flush=True)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(charts, out))

    try:
        o = climate.oni()
        v, month = float(o.iloc[-1]), o.index[-1]
        if abs(v) >= 0.5:
            kind = "El Niño" if v > 0 else "La Niña"
            before = o[o.index < o.index[-1]]
            since = before[before >= v] if v > 0 else before[before <= v]
            rare = f", the strongest value since {since.index[-1].year}" if len(since) and since.index[-1].year < month.year - 2 else ""
            expected_dry = ["Central Kalimantan", "Riau", "Malaysia", "Thailand", "Maharashtra", "Punjab", "Mato Grosso", "Western Australia", "New South Wales"] if v > 0 else ["Argentina", "Rio Grande do Sul", "Paraná", "Kansas"]
            expected_wet = ["Argentina", "Rio Grande do Sul", "Paraná"] if v > 0 else ["Central Kalimantan", "Malaysia", "New South Wales", "Riau"]
            known = [n for n in regions if any(n.startswith(e) for e in (*expected_dry, *expected_wet))]
            fits = [n for n in dry if any(n.startswith(e) for e in expected_dry)] + [n for n in wet if any(n.startswith(e) for e in expected_wet)]
            opposite = [n for n in wet if any(n.startswith(e) for e in expected_dry)] + [n for n in dry if any(n.startswith(e) for e in expected_wet)]
            out.append(finding("crops", kind, 0.0, -145.0, sub="Climate, tropical Pacific", zoom=2.4, headline=f"{'Strong ' if abs(v) >= 1.5 else ''}{kind}: the Pacific is {number(abs(v), 1)} °C {'warmer' if v > 0 else 'cooler'} than usual{rare}", value=f"{number(v, 1, True)} °C", unit_note="against usual",
                               direction="up" if v > 0 else "down", score=min(40 + 15 * abs(v), 85), note=f"3-month mean around {month:%b %Y}", spark=spark(o.iloc[-60:]),
                               summary=f"{len(known)} of the observed growing regions usually react to {kind}. In {len(fits)} of them the last 90 days show the typical rain pattern" + (f": {'; '.join(fits)}." if fits else ".") + (f" In {len(opposite)} it is the opposite." if opposite else ""),
                               charts=[{"title": "Sea temperature against usual", "unit": "°C", "decimals": 1, "note": "Oceanic Niño Index, NOAA. From +0.5 El Niño, from −0.5 La Niña, from 1.5 a strong event.", "band": None, "marks": [], "series": [{"name": "Deviation", "role": "main", "points": points(o["1995":], 2)}]}],
                               readings=[reading("Palm oil, sugar and wheat regions around the Indian Ocean tend to be drier" if v > 0 else "Southern South America tends to be drier", f"Sea temperature {number(v, 1, True)} °C against usual, 3-month mean around {month:%b %Y}.", f"{kind} usually shifts rain " + ("away from Indonesia, Malaysia, India and Australia and towards southern Brazil and Argentina." if v > 0 else "away from Argentina and southern Brazil and towards Indonesia and Australia."),
                                                 "Known climate pattern, but the effect differs from event to event and by season. Not tested in this app.", [f"{n} currently shows the opposite" for n in opposite])],
                               checks=["Open the dry regions in this list and see whether plant condition has started to follow.", "NOAA publishes a new value and a forecast every month."], measurements=[], limits=["The index is a three-month mean, so the latest value lags behind."], as_of=str(month.date())[:7],
                               related=[ident("crops", n) for n in fits + opposite]))
    except Exception as e:
        print(f"[findings] ocean temperature: {e!r}", flush=True)
        failed_climate = [f for f in load("crops") if f["sub"].startswith("Climate")]
        out += failed_climate  # keep the last known value
    return out


# ---------------------------------------------------------------- own locations

def _distance_km(a: dict, b: dict) -> float:
    x = math.radians(b["lon"] - a["lon"]) * math.cos(math.radians((a["lat"] + b["lat"]) / 2))
    return 6371 * math.hypot(x, math.radians(b["lat"] - a["lat"]))


def own() -> list[dict]:
    rules, out = watchlist.load_rules(), []
    tracked = load("campuses") + load("places")
    for o in watchlist.load_places():
        rule = rules.get(o["category"], {})
        e = cache.load_json("long_term", cache.slug(o["name"], pipeline.LONG_TERM_SENSOR))
        g = next((r for r in (e or {}).get("facts", []) if r["Class"] == facts.CLASSES["built"]), None) if e and e.get("model") else None
        q = cache.load_json("short_term", cache.slug(o["name"]))
        head, value, direction, summary, note, measured = "Not measured yet", "", "none", "Choose “Measure change here” to compare two periods.", rule.get("name", ""), []
        if g:
            c, start = g["Change (km²)"], g.get("Start (km²)")
            if e.get("saturated"):
                head, summary = "Not measurable here: almost everything is bare ground", "In deserts and open-pit mines the built-up area says little. Compare the aerial images instead."
            else:
                pc = g["Change (%)"]
                visible = abs(c) >= 0.1
                head = f"{number(abs(c), 1)} km² {'more' if c > 0 else 'less'} built-up area since {e['since']}" + (f" ({number(pc, 0, True)}%)" if pc is not None else "") if visible else f"Hardly any change in built-up area since {e['since']}"
                value, direction = (f"{number(c, 1, True)} km²", "up" if c > 0 else "down") if visible else ("No change", "none")
                summary = f"From about {number(start, 1)} to {number(g['End (km²)'], 1)} km², measured with Landsat at 30 m. The largest jump came around {g['largest jump']}."
            measured += [{"name": r["Class"], "value": f"{number(r['Change (km²)'], 1, True)} km²", "period": f"{e['since']} to {e['until']}", "clear": None, "strength": "Landsat, 30 m", "source": "USGS"} for r in e["facts"]]
        if q and (v := q.get("comparison_12m")):
            sd = q.get("variation_km2")
            clear = bool(sd and abs(v["built_km2"]) > 3 * sd and v.get("unanimous"))
            measured.append({"name": "Built-up, last 12 months", "value": f"{number(v['built_km2'], 1, True)} km²", "period": f"until {q['last_image']}", "clear": clear, "strength": "clear" if clear else "within usual variation", "source": "Sentinel-2"})
            note = "Clear change in the last year" if clear else "Last year within the usual variation"
        out.append(finding("own", o["name"], o["lat"], o["lon"], sub=rule.get("name", o["category"]), half_km=o["radius_km"], zoom={1: 14.2, 2: 13.2, 3: 12.6, 4: 12.2, 5: 11.9}.get(round(o["radius_km"]), 11.5), headline=head, value=value, unit_note=f"since {e['since']}" if g else "", direction=direction, score=10,
                           note=note, summary=summary, measurements=measured, limits=[f"Not measurable from space: {rule['limitations']}"] if rule.get("limitations") else [], as_of=(e or {}).get("as_of", "")[:10], remark=o["note"],
                           checks=["Swipe between the aerial images on the map to see what changed."], related=[t["id"] for t in tracked if _distance_km(o, t) < 6]))
    return out


# ---------------------------------------------------------------- store

BUILDERS = {"campuses": campuses, "places": places, "shipping": shipping, "crops": crops, "own": own}


def _plain(o):
    """Numbers from numpy to plain Python, no NaN (not valid in JSON)."""
    if isinstance(o, dict):
        return {k: _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(o) else None
    return o


def build(theme: str) -> list[dict]:
    entries = _plain(BUILDERS[theme]())
    if entries or theme == "own":
        cache.save_json(SECTION, theme, {"built": time.time(), "findings": entries})
    return entries


def load(theme: str) -> list[dict]:
    return (cache.load_json(SECTION, theme) or {}).get("findings", [])


def age_hours(theme: str) -> float:
    """Hours since the theme was built. Endless if the rules or texts have changed since then, so an update shows up after a restart."""
    d = cache.load_json(SECTION, theme)
    changed = max(Path(f).stat().st_mtime for f in (__file__, interpretation.__file__))
    return (time.time() - d["built"]) / 3600 if d and d["built"] >= changed else math.inf


if __name__ == "__main__":
    import sys
    for t in sys.argv[1:] or BUILDERS:
        start = time.time()
        print(f"{THEMES[t]}: {len(build(t))} findings in {time.time() - start:.1f} s", flush=True)
