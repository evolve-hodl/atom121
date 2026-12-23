"""The world in numbers: what is built, cleared and farmed in every country and region, and what stands out.

The numbers are computed once from complete world maps (scripts in worldwide/) and stored in static/world/. This module
only reads them and puts them into words. Nothing here depends on the places somebody chose to watch.

Three rules keep the statements honest:
  - a country or region gets a colour and a direction only when the change is larger than its usual noise
  - built-up land and farmland are compared inside 2018 to 2021 and inside 2022 to 2025, never across: the source map
    jumps between 2021 and 2022 in most countries at once, which is a new map version and not construction
  - explanations are labelled as such, and nothing is said about prices
"""
from __future__ import annotations

import functools
import json
from pathlib import Path

FOLDER = Path(__file__).resolve().parent.parent / "static" / "world"
NAMES = {"built": "Built-up land", "light": "Light at night", "forest": "Forest loss", "crops": "Farmland"}
SHORT = {"built": "Built-up", "light": "Night light", "forest": "Forest loss", "crops": "Farmland"}
SOURCES = {
    "built": "Impact Observatory land cover from Sentinel-2, 10 m, one map a year",
    "light": "Harmonized Nighttime Lights 1992 to 2025 (Chiovelli, Michalopoulos, Papaioannou and Regan 2026) from VIIRS, about 1 km",
    "forest": "Global Forest Change (Hansen, University of Maryland) from Landsat, 30 m",
    "crops": "Impact Observatory land cover from Sentinel-2, 10 m, one map a year",
}
WORLD_LIMITS = {
    "built": ["“Built-up” means buildings, roads and the yards and gardens between them. It is about where people build, not how much floor space there is. New storeys on an existing block do not show.",
              "The map maker changed its method between 2021 and 2022. The app leaves this step out, so the total from the first to the last year must not be read as growth.",
              "Scattered villages are partly missed. Where they become denser, the map can suddenly count them, which makes growth in rural Africa and South Asia look faster than it is."],
    "light": ["The sensors themselves drift: in some years most countries get brighter at once. The ranges include this, and comparing countries is safer than reading one number alone.",
              "Light follows activity, power supply and lamps together. It gave no head start over official economic figures in a test on past years, and in 2022 and 2023 it fell in European countries whose economy was growing. Modern LED lamps give off blue light that the satellite hardly sees, so a city can look darker although it is not.",
              "Gas flares and large fires shine too. North of 60 degrees, aurora and snow drown the lamps, so nothing is reported there. The light of a city also spills into its neighbourhood."],
    "forest": ["Loss means that tall trees disappeared in that year: logging, fire, storm, farming or building. The satellite does not tell which. Planted forests are included, and there the trees usually grow back.",
               "Regrowth is not subtracted. This is loss, not the net change in forest area.",
               "From 2015 on the source finds more losses than before. The usual level here is therefore the average of 2015 to 2022, older years are only shown."],
    "crops": ["Farmland is hard to tell from grassland, especially in dry regions. Most countries therefore have no clear direction here, and that is said openly.",
              "Dry years make fields look like bare ground or grass. Orchards and plantations mostly count as trees."],
}


@functools.lru_cache(2)
def _read(path: Path, changed: float) -> dict:
    return json.loads(path.read_text())


def read(name: str) -> dict | None:
    path = FOLDER / name
    return _read(path, path.stat().st_mtime) if path.exists() else None


def number(v: float, sign: bool = False) -> str:
    """Three significant digits are more than these measurements can support, so large numbers are rounded."""
    a = abs(v)
    if a >= 100:
        step = 10 ** (len(str(int(a))) - 2)
        text = f"{round(a / step) * step:,.0f}"
    else:
        text = f"{a:.0f}" if a >= 10 else f"{a:.1f}"
    return ("−" if v < 0 else "+" if sign else "") + text


def percent(v: float, sign: bool = True) -> str:
    return ("−" if v < 0 else "+" if sign else "") + (f"{abs(v):.0f}" if abs(v) >= 9.95 else f"{abs(v):.1f}") + "%"


def direction(m: dict, key: str = "rate") -> str:
    return "none" if not m["sig" if key == "rate" else "dsig"] else "up" if m[key] > 0 else "down"


def sentence(theme: str, m: dict) -> str:
    """One line for a country or region: what happens, or that it cannot be told."""
    if not m["ok"]:
        return "Too small to measure"
    if theme == "forest":
        if m["dsig"]:
            if m["dev"] >= 100:
                return f"{m['dev'] / 100 + 1:.0f} times as much forest lost as usual"
            return f"{percent(abs(m['dev']), False)} {'more' if m['dev'] > 0 else 'less'} forest lost than usual"
        if abs(m["dev"]) >= 15:
            return f"Forest loss {percent(abs(m['dev']), False)} {'above' if m['dev'] > 0 else 'below'} average, but it swings strongly"
        return "Forest loss at its usual level"
    if theme == "light":
        if m["sig"] and m.get("total") is not None and m["pct"] * m["now"] < 0 and abs(m["now"]) >= 3:
            return f"Nights are {percent(abs(m['total']), False)} {'darker' if m['total'] < 0 else 'brighter'} than in 2018 and 2019, but {'brighter' if m['now'] > 0 else 'darker'} again since 2022"
        return f"Nights get {'brighter' if m['pct'] > 0 else 'darker'} by {percent(abs(m['pct']), False)} a year" if m["sig"] else "Light at night: no clear change"
    what = "Built-up land" if theme == "built" else "Farmland"
    if not m["sig"]:
        return f"{what}: no clear change"
    text = f"{what} {'grows' if m['rate'] > 0 else 'shrinks'} by {percent(abs(m['pct']), False)} a year"
    if m["dsig"]:
        text += ", " + ("faster" if m["dev"] > 0 else "slower") + " than before"
    return text


def row(theme: str, a: dict, kind: str, headline: str, note: str, by: str = "rate") -> dict:
    """An entry in a list. `by` chooses the number on the right: the area, the percentage or the change of pace."""
    m = a[theme]
    by = "pct" if theme == "light" else by   # light has no unit that means anything on its own
    value, unit = {
        "rate": (number(m["rate"], theme != "forest") + " km²", "a year"),
        "pct": (percent(m["pct"], theme != "forest"), "a year"),
        "dev": ((percent(m["dev"]), "against usual") if theme == "forest" else (f"{number(m['dev'], True)} pts", "a year")),
    }[by]
    way = direction(m, "dev" if by == "dev" or theme == "forest" else "rate")
    return {"id": f"{kind}/{a['id']}", "name": a["name"], "headline": headline, "note": note, "value": value, "unit_note": unit, "direction": way, "lat": a["at"][0], "lon": a["at"][1], "score": 50}


def one_year(a: dict) -> str | None:
    """A single extreme year, a fire or a storm, is something else than a lasting change."""
    m = a["forest"]
    return "Most of it in 2025 alone" if m["dev"] > 0 and m.get("latest") and m["latest"] > .6 * 3 * m["rate"] else None


def concentration(places: list[dict], theme: str) -> tuple[int, float]:
    """How many countries make up half of the total?"""
    values = sorted((a[theme]["rate"] for a in places if a[theme]["ok"] and a[theme]["rate"] > 0), reverse=True)
    total, run = sum(values), 0.0
    for n, v in enumerate(values, 1):
        run += v
        if run >= total / 2:
            return n, total
    return 0, total


def alike(area: float, countries: list[dict]) -> str | None:
    """A country of about this size, so that the number means something."""
    near = [c for c in countries if 0.9 <= c["land"] / area <= 1.12 and c["regions"] > 3]
    return min(near, key=lambda c: abs(c["land"] / area - 1))["name"] if near else None


def groups(theme: str, places: list[dict], kind: str, total: float, n: int = 5) -> list[dict]:
    """What stands out, sorted by the question it answers. Only changes larger than the noise get in."""
    ok = [a for a in places if a[theme]["ok"]]
    key = lambda f: lambda a: a[theme][f]
    share = lambda a: 100 * a[theme]["rate"] / total if total else 0
    out = []

    def add(title, entries, why=""):
        if entries:
            out.append({"title": title, "why": why, "rows": entries})
    where = "of the world" if kind == "c" else "of the country"
    if theme == "forest":
        top = sorted(ok, key=key("rate"), reverse=True)[:n]
        add("Where most forest is lost", [row(theme, a, kind, sentence(theme, a[theme]), f"{share(a):.0f}% {where}'s loss, {percent(a[theme]['pct'], False)} of its own forest a year") for a in top])
        far = [a for a in ok if a[theme]["dsig"] and a[theme]["rate"] > total * (.0015 if kind == "c" else .01)]
        for title, sign in (("Far more than usual", 1), ("Far less than usual", -1)):
            chosen = sorted((a for a in far if a[theme]["dev"] * sign > 0), key=lambda a: -abs(a[theme]["dev"]))[:n]
            add(title, [row(theme, a, kind, f"{number(a[theme]['rate'])} km² a year instead of {number(a[theme]['usual'])}", one_year(a) or "2023 to 2025 against 2015 to 2022", "dev") for a in chosen])
        return out
    if theme == "light":
        clear, small = [a for a in ok if a[theme]["sig"]], sum(a[theme]["level"] for a in ok) * (.0005 if kind == "c" else .005)
        big = [a for a in clear if a[theme]["level"] > small]
        up, down = [a for a in big if a[theme]["pct"] > 0], [a for a in big if a[theme]["pct"] < 0]
        since = lambda a: f"{percent(a[theme]['now'])} a year since 2022"
        add("Getting darker", [row(theme, a, kind, sentence(theme, a[theme]), since(a)) for a in sorted(down, key=key("pct"))[:n]])
        add("Getting brighter fastest", [row(theme, a, kind, sentence(theme, a[theme]), since(a)) for a in sorted(up, key=key("pct"), reverse=True)[:n]])
        add("Adding the most light", [row(theme, a, kind, f"{share(a):.0f}% {where}'s added light", sentence(theme, a[theme])) for a in sorted(up, key=key("rate"), reverse=True)[:n]])
        return out
    grow, small = [a for a in ok if a[theme]["sig"] and a[theme]["rate"] > 0], total * (.001 if kind == "c" else .005)
    word = "built-up land" if theme == "built" else "farmland"
    add(f"Where most {word} is added", [row(theme, a, kind, sentence(theme, a[theme]), f"{share(a):.0f}% {where}'s growth" if theme == "built" else "") for a in sorted(grow, key=key("rate"), reverse=True)[:n]])
    add("Growing fastest for its size", [row(theme, a, kind, f"{number(a[theme]['rate'], True)} km² a year", f"Doubles in {70 / a[theme]['pct']:.0f} years at this pace" if a[theme]["pct"] > 1.4 else "", "pct") for a in sorted((a for a in grow if a[theme]["rate"] > small), key=key("pct"), reverse=True)[:n]])
    shift = [a for a in ok if a[theme]["dsig"] and abs(a[theme]["rate"]) > small]
    for title, sign in (("Speeding up", 1), ("Slowing down", -1)):
        add(title, [row(theme, a, kind, f"{percent(a[theme]['now'])} a year now, {percent(a[theme]['before'])} before", "2022 to 2025 against 2018 to 2021", "dev") for a in sorted((a for a in shift if a[theme]["dev"] * sign > 0), key=lambda a: -abs(a[theme]["dev"]))[:n]])
    add(f"Losing {word}", [row(theme, a, kind, sentence(theme, a[theme]), "", "rate") for a in sorted((a for a in ok if a[theme]["sig"] and a[theme]["rate"] < 0), key=key("rate"))[:n]])
    return out


def ranking(theme: str, places: list[dict], kind: str) -> list[dict]:
    return [row(theme, a, kind, sentence(theme, a[theme]), "") for a in sorted((a for a in places if a[theme]["ok"]), key=lambda a: -a[theme]["pct" if theme == "light" else "rate"])]


def headline(theme: str, d: dict) -> dict:
    m, countries = d["world"][theme], d["countries"]
    n, _ = concentration(countries, theme)
    if theme == "light":
        clear = [c for c in countries if c[theme]["sig"]]
        up = sum(c[theme]["pct"] > 0 for c in clear)
        return {"title": f"The world's nights get brighter by about {m['pct']:.0f}% a year" if m["sig"] and m["pct"] > 0 else "The world's nights show no clear change",
                "lead": f"{up} countries clearly get brighter and {len(clear) - up} darker, of {sum(c[theme]['ok'] for c in countries)} that can be measured. This shows visible change, not the state of the economy: a country also gets darker when it saves energy or changes its lamps."}
    size = alike(abs(m["rate"]), countries)
    like = f"That is about the area of {size}, year after year." if size else ""
    if theme == "built":
        clear = sum(c[theme]["sig"] and c[theme]["rate"] > 0 for c in countries)
        return {"title": f"About {number(m['rate'])} km² of land is built on every year", "lead": f"{like} Half of the growth happens in {n} countries. Built-up land clearly grows in {clear} of the {sum(c[theme]['ok'] for c in countries)} countries that can be measured."}
    if theme == "forest":
        way = "more" if m["dev"] > 0 else "less"
        pace = f"That is {percent(abs(m['dev']), False)} {way} than the average of 2015 to 2022, which is within the usual swings." if abs(m["dev"]) >= 3 else "That is about the average of 2015 to 2022."
        return {"title": f"About {number(m['rate'])} km² of forest is lost every year", "lead": f"{pace} Half of it falls on only {n} countries. Loss is counted before regrowth, and planted forests are included."}
    if not m["sig"]:
        return {"title": "The world's farmland hardly changes in total", "lead": f"The total stays within the noise of the maps. Behind it, single countries move clearly: farmland grows in {sum(c[theme]['sig'] and c[theme]['rate'] > 0 for c in countries)} and shrinks in {sum(c[theme]['sig'] and c[theme]['rate'] < 0 for c in countries)} of the {sum(c[theme]['ok'] for c in countries)} countries that can be measured."}
    return {"title": f"Farmland {'grows' if m['rate'] > 0 else 'shrinks'} by about {number(abs(m['rate']))} km² a year", "lead": like}


def overview() -> dict | None:
    d = read("world.json")
    if not d:
        return None
    texts = {t: {**headline(t, d), "groups": groups(t, d["countries"], "c", d["world"][t]["rate"]), "ranking": ranking(t, d["countries"], "c"), "limits": WORLD_LIMITS[t], "source": SOURCES[t]} for t in d["themes"]}
    return {**d, "names": {t: [SHORT[t], NAMES[t]] for t in d["themes"]}, "texts": texts}


# ---------------------------------------------------------------- one country or region

def readings(a: dict, detail: dict, cement: list | None = None) -> list[dict]:
    """What the numbers could mean together. Fixed rules, more than one explanation each, never about prices."""
    out = []
    b, f, c, n = (a.get(t) or {} for t in ("built", "forest", "crops", "light"))
    grows = lambda m: m.get("ok") and m.get("sig") and m["rate"] > 0

    def add(title, seen, text, against=()):
        out.append({"title": title, "seen": seen, "text": text, "against": [x for x in against if x], "status": "description", "record": "This rule has not been tested against later events and predicts nothing.", "evidence": []})
    source = detail.get("from") or {}
    total = sum(v or 0 for v in source.values())
    if grows(b) and total and (source.get("crops") or 0) / total >= .45:
        add("Settlements are growing onto farmland", f"{100 * source['crops'] / total:.0f}% of the land that became built-up since 2018 was farmland before.",
            "Towns often lie in the middle of good farmland, so growth at their edge takes fields first. Fields between houses that were always part of a village can be counted too.",
            [f"Farmland as a whole still grows by {percent(c['pct'], False)} a year" if grows(c) else None])
    if grows(b) and total and (source.get("forest") or 0) / total >= .5:
        add("Building replaces trees", f"{100 * source['forest'] / total:.0f}% of the land that became built-up since 2018 was covered with trees before.",
            "Forest may be cleared for housing, roads or industry. Trees between houses count as trees as well, so denser villages under trees look the same.",
            [f"Forest loss is {percent(abs(f['dev']), False)} below its usual level" if f.get("dsig") and f["dev"] < 0 else None])
    if b.get("ok") and b.get("dsig"):
        up = b["dev"] > 0
        add("Construction is speeding up" if up else "Construction is slowing down", f"Built-up land changed by {percent(b['now'])} a year in 2022 to 2025, and by {percent(b['before'])} a year in 2018 to 2021.",
            "New housing, roads or industry can be behind it, and so can a single large project in a small country." if up else "Fewer new projects are one explanation. Large projects that were finished, conflict, or building upwards instead of outwards are others.")
    if cement and b.get("ok"):
        recent, earlier = [v for y, v in cement if y >= 2023], [v for y, v in cement if 2018 <= y <= 2020]
        if len(recent) >= 2 and len(earlier) == 3 and min(earlier) > 0.3:
            change = 100 * (sum(recent) / len(recent) / (sum(earlier) / 3) - 1)
            seen = f"Built-up land {percent(b['pct'])} a year. Emissions from making cement {percent(change)} between 2018 to 2020 and {[y for y, _ in cement if y >= 2023][0]} to {cement[-1][0]}."
            if grows(b) and change <= -10:
                add("More land is built on, but less cement is made", seen, "Lighter buildings, finished large projects, more imported cement or cement with less clinker would all look like this. The land that counts as built-up also includes yards and roads.")
            elif grows(b) and change >= 10:
                add("Cement output confirms the building activity", seen, "Two independent sources point the same way: more land is built on and more cement is made. Part of the cement may be exported.")
    if n.get("ok") and n.get("sig") and n["pct"] < 0:
        add("The lights are going out", f"Light at night changed by {percent(n['pct'])} a year from 2018 to 2025.",
            "Power cuts, war, people leaving and a shrinking economy all make a country darker. So do lamps switched off at night to save energy, and new LED lamps that the satellite sees less well.",
            [f"Built-up land still grows by {percent(b['pct'], False)} a year" if grows(b) else None])
    if grows(b) and n.get("ok") and n.get("sig") and n["pct"] > 0:
        add("More building and more light", f"Built-up land {percent(b['pct'])} a year, light at night {percent(n['pct'])} a year.",
            "Two independent satellites point the same way, which fits growing towns. New power lines to places that were already there also add light.")
    if f.get("ok") and f.get("dsig"):
        up = f["dev"] > 0
        add("Much more forest is lost than usual" if up else "Less forest is lost than usual", f"{number(f['rate'])} km² a year in 2023 to 2025, {number(f['usual'])} km² a year in 2015 to 2022.",
            "Large fires, storms, logging or clearing for farms can each cause this. Fires come in single extreme years, clearing continues from year to year, so the yearly bars help to tell them apart." if up else "Stricter protection, wetter years with fewer fires, or little accessible forest left are possible reasons.",
            [f"Farmland shrinks by {percent(abs(c['pct']), False)} a year, which speaks against clearing for fields" if up and c.get("sig") and c["rate"] < 0 else None])
    if f.get("ok") and grows(c) and f["pct"] >= .5:
        add("Farmland grows while forest is lost", f"Farmland {percent(c['pct'])} a year, forest loss {percent(f['pct'], False)} of the forest a year.",
            "Clearing for fields is a likely link, but the two can also happen in different parts of the area. Compare the maps of both themes.")
    return out


def find(d: dict, kind: str, ident: str) -> dict | None:
    return next((a for a in d["countries" if kind == "c" else "regions"] if str(a["id"]) == ident), None)


def area(kind: str, ident: str) -> dict | None:
    """Everything about one country (kind c) or region (kind r)."""
    d = read("world.json")
    a = find(d, kind, ident) if d else None
    if not a:
        return None
    country = a if kind == "c" else find(d, "c", a["a3"])
    file = read(f"country/{country['id']}.json") or {}
    detail = file if kind == "c" else file.get("regions", {}).get(ident, {})
    inside = [r for r in d["regions"] if r["a3"] == a["id"]] if kind == "c" else []
    peers = d["countries"] if kind == "c" else [r for r in d["regions"] if r["a3"] == a["a3"]]
    texts = {}
    for t in d["themes"]:
        m, able = a[t], [p for p in peers if p[t]["ok"]]
        by = "pct" if t == "light" else "rate"
        place = 1 + sum(p[t][by] > (m[by] or 0) for p in able)
        texts[t] = {"sentence": sentence(t, m), "rank": place if m["ok"] else None, "of": len(able),
                    "groups": groups(t, inside, "r", max(m["rate"], 0) or 1e9, 5) if len(inside) > 3 else [], "ranking": ranking(t, inside, "r") if len(inside) > 1 else [], "limits": WORLD_LIMITS[t], "source": SOURCES[t]}
    return {**a, "kind": kind, "country": {"id": country["id"], "name": country["name"]}, "years": d["years"], "themes": d["themes"], "names": {t: [SHORT[t], NAMES[t]] for t in d["themes"]},
            "detail": {k: v for k, v in detail.items() if k != "regions"}, "cement": file.get("cement") if kind == "c" else None, "texts": texts,
            "readings": readings(a, detail, file.get("cement") if kind == "c" else None)}
