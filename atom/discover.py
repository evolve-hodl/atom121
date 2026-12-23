"""Finds from the worldwide scan: where something unusual is happening, without anybody having to know where to look.

The scan (scripts in worldwide/discover/) reads complete yearly maps of all land, keeps only changes that lasted, joins them
to areas, throws out what a second, independent dataset does not confirm, and stores the rest in static/discover/. This
module only reads the result and puts it into words.

Rules that keep the statements honest:
  - a find is never just "large": the reasons name what it was compared with and how many comparable places there are
  - every find says where its kind (solar park, mine ...) comes from: a published register, the images, or only the maps
  - explanations are labelled as such, and nothing is said about prices
"""
from __future__ import annotations

import functools
import json
import zipfile
from pathlib import Path

from atom.world_view import number

FOLDER = Path(__file__).resolve().parent.parent / "static" / "discover"
FIRST, LAST = 2018, 2025
# Years of the change on the map, pale to strong, for more and for less. The pictures in marks.zip use the same colours.
STEPS = ["until 2020", "2021 and 2022", "2023 to 2025"]
COLORS = {"up": ["#f6b3d0", "#e8559a", "#c9186b"], "down": ["#a5d5e8", "#3da6cd", "#0087b8"]}

# name in lists, name of one, what the area did, direction of the colour, title in the list, headline with the number
KINDS = {
    "city": ("Growing cities", "City growth", "newly built-up", "up", "New built-up land {where}", "{km2} newly built-up {where}"),
    "site": ("New sites in open land", "New site in open land", "newly built-up", "up", "Large new site in open land", "{km2} built where there was hardly anything before"),
    "solar": ("Solar parks", "Solar park", "of new solar panels", "up", "New solar park", "{km2} of new solar panels"),
    "mine": ("Mines and earthworks", "Mine or earthworks", "dug up or levelled", "up", "Ground dug up or levelled", "{km2} dug up or levelled"),
    "coast": ("Land from the water", "Land from the water", "of water turned into land", "up", "New land where there was water", "{km2} of new land where there was water"),
    "farm": ("New farmland", "New farmland", "of new farmland", "up", "New farmland {before}", "{km2} of new farmland {before}"),
    "clearing": ("Forest turned into farmland", "Forest turned into farmland", "of forest turned into farmland", "down", "Forest turned into farmland", "{km2} of forest turned into farmland"),
    "forest": ("Forest lost", "Forest lost", "of forest lost", "down", "Forest lost{once}", "{km2} of forest lost{once}"),
    "water": ("New water", "New water", "newly under water", "up", "Land under water", "{km2} newly under water"),
    "dry": ("Water gone", "Water gone", "of water gone", "down", "Water gone{once}", "{km2} of water gone{once}"),
    "razed": ("Built-up land lost", "Built-up land lost", "of built-up land lost", "down", "Built-up land lost", "{km2} of built-up land lost"),
    "lava": ("New lava", "New lava field", "covered with new lava", "up", "Land covered with new lava", "{km2} covered with new lava"),
}
ABOUT = {
    "city": "New built-up land in and around places where many people live.",
    "site": "Large building work in places that had hardly any buildings in 2018: plants, ports, camps, airports, new towns.",
    "solar": "Fields of solar panels, from a published register and from places that look like them.",
    "mine": "Open pits, quarries, heaps and land levelled by machines.",
    "coast": "Water that has become land, mostly by filling it up.",
    "farm": "Dry or grassy land that is farmed now, with some areas of tree plantations, greenhouses and covered ponds.",
    "clearing": "Forest that was turned into fields.",
    "forest": "Forest that is gone, without fields or buildings in its place so far.",
    "water": "Land that is under water now: new reservoirs, ponds and rising lakes.",
    "dry": "Lakes, reservoirs and ponds that have become land.",
    "razed": "Places that were built-up and are not any more.",
    "lava": "Land that a volcano has covered with lava.",
}
# Finds that the maps count as farmland but the images show to be something else: title in the list, headline with the number, what was counted
SPECIAL = {
    "cover": ("New greenhouses or covered ponds", "{km2} of new greenhouses or covered ponds", "of new greenhouses or covered ponds"),
    "wood": ("New tree plantations", "{km2} of new tree plantations", "of new tree plantations"),
}
LAND = {"trees": "trees", "crops": "farmland", "range": "grass or scrub", "bare": "bare ground", "water": "water", "flood": "wetland", "built": "built-up land", "snow": "snow and ice"}
DENSITY = ["hardly any buildings", "a few buildings", "villages", "a town", "a dense city"]


@functools.lru_cache(2)
def _read(path: Path, changed: float) -> dict:
    d = json.loads(path.read_text())
    d["by_id"] = {f["id"]: f for f in d["finds"]}
    return d


def mark(ident: str) -> bytes | None:
    """Picture of the marked pixels of one find, to be laid over the map."""
    path = FOLDER / "marks.zip"
    if not path.exists():
        return None
    with zipfile.ZipFile(path) as z:
        return z.read(ident + ".png") if ident + ".png" in z.namelist() else None


def data() -> dict | None:
    path = FOLDER / "finds.json"
    return _read(path, path.stat().st_mtime) if path.exists() else None


# ---------------------------------------------------------------- words

def ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def join(words: list[str]) -> str:
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1] if words else ""


def place(f: dict) -> str:
    """Nearest town and how to get there from it, so that nobody has to read coordinates."""
    t = f["town"]
    return t["name"] if t["km"] < 6 else f"{number(t['km'])} km {t['way']} of {t['name']}"


def name(f: dict) -> str:
    """What it is called, if a source says so, otherwise where it is."""
    return f["known"]["name"] if f.get("known") else f.get("project") or place(f)


def before(f: dict) -> str:
    """What the land was before: the largest share, and the second one if it is not much smaller."""
    top = sorted(f["from"].items(), key=lambda x: -x[1])
    return join([LAND[k] for k in sorted([k for k, v in top if v >= max(.25, top[0][1] / 2)][:2], key=lambda k: k == "range")]) if top else ""


def _words(f: dict) -> dict:
    t, dry, years = f["town"], f["from"].get("bare", 0) >= .4, f["years"]
    return {"km2": number(f["km2"]) + " km²", "where": f"in and around {t['name']}" if t["km"] < 6 else f"near {t['name']}" if t["km"] < 25 else place(f),
            "before": "in the desert" if dry else f"on former {before(f)}" if before(f) else "", "once": " within one year" if max(years) >= .8 * (sum(years) or 1) else ""}


def title(f: dict) -> str:
    return SPECIAL.get(f.get("maybe"), KINDS[f["kind"]][4:])[0].format(**_words(f)).strip()


def headline(f: dict) -> str:
    return SPECIAL.get(f.get("maybe"), KINDS[f["kind"]][4:])[1].format(**_words(f)).strip()


def timing(f: dict) -> str:
    """When it happened, in a few words."""
    years, total = f["years"], sum(f["years"]) or 1
    v = [y / total for y in years]   # v[0] is 2019
    year = lambda i: FIRST + 1 + i
    peak = max(range(7), key=lambda i: v[i])
    if v[peak] >= .6:
        return f"{'nearly all' if v[peak] >= .8 else 'most'} of it in {year(peak)}"
    pair = max(range(6), key=lambda i: v[i] + v[i + 1])
    if v[pair] + v[pair + 1] >= .7:
        return f"most of it in {year(pair)} and {year(pair + 1)}"
    first = next(i for i in range(7) if sum(v[:i + 1]) >= .1)
    last = next(i for i in range(7) if sum(v[:i + 1]) >= .9)
    if last >= 6 and first <= 3 and (v[5] + v[6]) / 2 >= 1.5 * sum(v[:5]) / 5:
        return "speeding up since 2024"
    if last <= 3:
        return f"from {year(first)} to {year(last)}, quiet since then"
    return f"from {year(first)} on, still going on" if last >= 6 else f"from {year(first)} to {year(last)}"


COVER = {"trees": "mostly forest", "crops": "mostly farmland", "range": "mostly grass or scrub", "bare": "mostly bare ground", "water": "mostly water"}


def alike(f: dict) -> str:
    return f"{COVER[f['peers']['cover']]}, {DENSITY[f['peers']['density']]}"


def reasons(f: dict, d: dict) -> list[str]:
    """Why this one is in the list. Every sentence carries the comparison it rests on."""
    out, p, name = [], f.get("peers"), KINDS[f["kind"]][0].lower()
    if p and p["n"] >= 500:
        better = "none changed more in this way" if p["rank"] <= 1 else "only one changed more in this way" if p["rank"] == 2 else f"only {p['rank'] - 1:,} changed more in this way"
        if p["rank"] <= max(20, p["n"] * .003):
            out.append(f"Of {p['n']:,} squares of 5 km in {f['sub']} that looked alike in 2018 ({alike(f)}), {better}.")
    r = f["rank"]
    if r["world"] <= 25:
        out.append(f"{'The largest' if r['world'] == 1 else 'The ' + ordinal(r['world']) + ' largest'} of {r['of']:,} finds of this kind worldwide.")
    elif r["country"] == 1 and r["in_country"] >= 3:
        out.append(f"The largest of {r['in_country']} finds of this kind in {f['country']}.")
    elif r["in_country"] == 1:
        out.append(f"The only find of this kind in {f['country']}.")
    elif r["world"] <= .1 * r["of"]:
        out.append(f"Larger than {100 - 100 * r['world'] / r['of']:.0f}% of the {r['of']:,} finds of this kind ({name}).")
    out.append(f"Pace: {timing(f)}.")
    h = f.get("history")
    if h and f["kind"] in ("city", "site") and h[-1] is not None:
        old = max(0.0, h[3] - h[0]) / 15
        now = f["km2"] / 7
        if now >= 3 * old and now - old > .15:
            out.append("Between 2000 and 2015 hardly anything was built on this land." if old * 15 < .05 * f["km2"] else f"Building here is about {now / old:.0f} times as fast as from 2000 to 2015.")
    return out


def why(f: dict) -> str:
    """The strongest reason in a few words, for the list."""
    r, p = f["rank"], f.get("peers")
    if r["world"] <= 10:
        first = "Largest worldwide" if r["world"] == 1 else f"{ordinal(r['world'])} largest worldwide"
    elif p and p["n"] >= 500 and p["rank"] <= 3:
        first = f"More than in {p['n'] - p['rank']:,} similar squares"
    elif r["country"] == 1 and r["in_country"] >= 3:
        first = f"Largest of {r['in_country']} in {f['country']}"
    elif r["in_country"] == 1:
        first = f"The only one in {f['country']}"
    else:
        first = f"{ordinal(r['world'])} largest of {r['of']:,}"
    return f"{first}, {timing(f)}" + (", less certain" if f["sure"] == 1 else "")


SURE = {3: ("High", "The change lasted for several years in the maps, and a second dataset shows it clearly."),
        2: ("Medium", "A second dataset shows the change, but less clearly, or part of it is too recent to have lasted."),
        1: ("Low", "The maps show the change, a second dataset only weakly. Look at the images before you rely on it.")}
REGISTER = {3: "A register of solar parks made from satellite images lists it, and a second dataset shows it clearly.",
            1: "A register of solar parks made from satellite images lists it, a second dataset shows it only weakly. Look at the images before you rely on it."}
LOOKED = {1: "An AI model compared the images from before and after for this find. They show the change and its kind.",
          .5: "An AI model compared the images from before and after for this find. They show the change only on part of the marked land.",
          0: "Nobody has compared the images of this find yet."}
KIND_SOURCE = {"register": "The kind comes from a published register: a {kind} is recorded at this place.", "map": "The kind follows from what the maps show before and after.", "seen": ""}


def certainty(f: dict) -> dict:
    s, e = f["sure"], f.get("second")
    text = REGISTER.get(s, SURE[s][1]) if f.get("years_from") == "register" else SURE[s][1]
    if e:
        ratio = e["inside"] / max(e["around"], .005)
        times = f"{'more than 20' if ratio > 20 else f'{ratio:.0f}' if ratio >= 3 else f'{ratio:.1f}'} times as much as"
        text += f" There, the land around changed as well, but the marked land changed {times} is usual in the wider region." if e.get("wide") else f" In it, the marked land changed {times} the land around it."
    return {"level": SURE[s][0], "value": s, "text": text, "kind": f"{LOOKED[f['seen']]} {KIND_SOURCE[f['kind_source']].format(kind=KINDS[f['kind']][1].lower())}".strip()}


STATES = {"operating": "running", "construction": "being built", "pre-construction": "planned", "in-development": "planned", "proposed": "planned", "mothballed": "shut down for now"}


def listed(f: dict) -> list[dict]:
    """Plants and mines that a public register knows at this place, the largest first."""
    out = []
    for x in f.get("listed") or []:
        words = [x["what"][:1].upper() + x["what"][1:]]
        if x.get("size"):
            words.append(f"{number(x['size'])} {x['unit']}")
        state = STATES.get(x.get("state", ""), "")
        if state:
            words.append(state + (f" since {x['start']}" if state == "running" and x.get("start") else f", start in {x['start']}" if x.get("start") and state != "shut down for now" else ""))
        out.append({"name": x["name"], "note": ", ".join(words), "url": x.get("url")})
    return out

# What could be behind it: more than one explanation each, never about prices. The second part says what does not fit.
MEANING = {
    "city": ("The town is spreading outwards", "New housing, industrial estates, roads or an airport all look like this from space. The images show which of them it is."),
    "site": ("Something new was started away from the towns", "An industrial plant, a port, a camp, a new town or a military base are possible. Such places often come with new roads and power lines, which can be seen in the images."),
    "solar": ("Power from the sun on a large scale", "The panels feed the grid, a factory or a hydrogen project. Nearby power lines and substations help to tell them apart."),
    "mine": ("Ground is being opened", "An open pit, a quarry, a waste heap or the preparation of a building site look alike at first. Pits and heaps keep growing for years, building sites turn into buildings within one or two."),
    "coast": ("Land is being won from the water", "Ports, airports, industrial land and housing are the usual reasons. A dried-up shore can look the same, then the edge is irregular."),
    "farm": ("Land is being taken under the plough", "Irrigation from wells or canals, state food programmes and export farms are common reasons. A run of wet years can also make dry land look like fields."),
    "clearing": ("Farming moves into the forest", "Cropland, pasture and young plantations are possible. If the edges are straight, larger companies are more likely than small farmers."),
    "forest": ("Trees disappeared without a new use so far", "Fire, logging, storms and beetles are possible. Fires come in a single year with ragged edges, logging in blocks over several years. In managed forests the trees usually grow back."),
    "water": ("Land has gone under water", "A new dam, fish or salt ponds, a flood that stayed or a lake that rises again are possible. Dams have a straight edge at their lowest end."),
    "dry": ("Water has drawn back", "Drought, water taken for farming, a broken or emptied dam and natural swings of shallow lakes are possible. Compare the years: a slow decline points to use, a sudden one to an event."),
    "razed": ("Buildings disappeared", "Demolition for new projects, war, a natural disaster or the closing of a camp are possible. The images show whether something new is being built in the same place."),
    "lava": ("A volcano has covered the land", "Fresh lava is dark and has lobed edges that follow the slope. A burned area or a landslide can look similar in a single image."),
    "cover": ("Farming moves under cover", "Greenhouses for vegetables, sheds for animals and ponds under nets or foil look alike from space. They need water, power and roads, which can be seen in the images."),
    "wood": ("Trees are being planted on a large scale", "Eucalyptus or pine for pulp, paper and charcoal, rubber and oil palms are possible. Such trees are cut after some years and planted again, so the land can look bare in between."),
}


def readings(f: dict) -> list[dict]:
    special = f.get("maybe") if f.get("maybe") in SPECIAL else None
    head, text = MEANING[special or f["kind"]]
    against = ["The maps count it as farmland. That it is something else was seen in the images only"] if special else []
    if f["kind"] == "farm" and f.get("maybe") == "solar":
        against.append("From space parts of it look like solar panels. The maps often take solar parks for fields")
    if f["kind"] == "site" and f.get("maybe") == "mine":
        against.append("Parts of it look like a mine or quarry rather than buildings")
    if sum(f["years"][-1:]) / (sum(f["years"]) or 1) >= .5:
        against.append("Most of it was seen for the first time in the last map, so it has not been confirmed by a later year")
    return [{"title": head, "seen": f"{number(f['km2'])} km² {SPECIAL[special][2] if special else KINDS[f['kind']][2]}, {timing(f)}." + (f" Before that it was {before(f)}." if before(f) and f["kind"] not in ("dry", "razed", "clearing", "forest") else ""),
             "text": text, "against": against, "status": "description", "record": "This rule has not been tested against later events and predicts nothing.", "evidence": []}]


CHART_NOTE = {"maps": "Impact Observatory yearly maps from Sentinel-2. Only change that lasted is counted. The last year is not confirmed yet.",
              "register": "Years of construction from Global Renewables Watch, a register made from satellite images. It ends in mid-2024, later panels are missing."}
LIMITS = ["The scan reads maps with one class for each 10 m pixel and year. It looks for building, mines and solar parks from about 1 km² on, for water from 2 km² and for farmland and forest from about 7 km², not for single buildings.",
          "New storeys, new machines and work inside buildings cannot be seen.",
          "The last year has no later year that could confirm it. Finds that rest on it alone are marked as less certain."]


# ---------------------------------------------------------------- what the pages get

def started(f: dict) -> int:
    """Year of the change where most of it came at once, otherwise the first year with a noticeable part of it."""
    years, total = f["years"], sum(f["years"]) or 1
    return next((FIRST + 1 + i for i, y in enumerate(years) if y >= .6 * total), None) or next((FIRST + 1 + i for i in range(7) if sum(years[:i + 1]) >= .1 * total), LAST)


def _label(f: dict) -> str:
    """The kind in the words that fit this find."""
    return SPECIAL[f["maybe"]][0] if f.get("maybe") in SPECIAL else KINDS[f["kind"]][0]


def row(f: dict) -> dict:
    return {"id": "d/" + f["id"], "kind": f["kind"], "name": f"{name(f)}, {f['country']}", "headline": title(f), "note": why(f), "value": number(f["km2"]) + " km²", "unit_note": f"since {started(f)}", "direction": KINDS[f["kind"]][3],
            "lat": f["lat"], "lon": f["lon"], "score": f["score"], "km2": f["km2"], "years": f["years"], "a3": f["a3"], "country": f["country"], "continent": f["continent"], "sure": f["sure"], "known": bool(f.get("known")), "picture": f.get("picture"), "label": _label(f)}


def overview() -> dict:
    d = data()
    if not d:
        return {}
    return {"finds": [row(f) for f in d["finds"]], "kinds": {k: {"name": v[0], "direction": v[3], "about": ABOUT[k]} for k, v in KINDS.items()}, "scan": {"check": checked(d)}, "patterns": patterns(d["finds"])}


def seen(finds: list[dict]) -> int:
    """How many finds at the top of the list were all compared with the images."""
    return next((i for i, f in enumerate(finds) if not f["seen"]), len(finds))


def checked(d: dict) -> str:
    c = d.get("check")
    return f"Of {c['looked']} finds drawn at random, {c['real']} show a real, lasting change ({100 * c['real'] / c['looked']:.0f}%), {c['partly']} more only on part of the marked land. The first {seen(d['finds']):,} finds of the list were all compared with satellite images one by one." if c else ""


def reliability() -> dict | None:
    """Results of the checks for the reliability page."""
    d = data()
    return {**d["check"], "finds": len(d["finds"]), "first": seen(d["finds"]), "seen": sum(1 for f in d["finds"] if f["seen"])} if d and d.get("check") else None


def patterns(finds: list[dict], n: int = 12) -> list[dict]:
    """Where many finds of one kind lie in one country. One place can be chance, a cluster is a development."""
    groups: dict[tuple, list[dict]] = {}
    for f in finds:
        groups.setdefault((f["kind"], f["a3"]), []).append(f)
    total = {k: sum(f["km2"] for f in finds if f["kind"] == k) or 1 for k in KINDS}
    out = []
    for (kind, a3), g in groups.items():
        area = sum(f["km2"] for f in g)
        if len(g) >= 4:
            years = [sum(f["years"][i] for f in g) for i in range(7)]
            out.append({"kind": kind, "a3": a3, "country": g[0]["country"], "count": len(g), "km2": area, "share": area / total[kind], "years": years, "direction": KINDS[kind][3], "name": KINDS[kind][0],
                        "headline": f"{len(g)} finds, {number(area)} km², {100 * area / total[kind]:.0f}% of all finds of this kind", "weight": len(g) ** .5 * area / total[kind]})
    return sorted(out, key=lambda x: -x["weight"])[:n]


def one(ident: str) -> dict | None:
    d = data()
    f = d and d["by_id"].get(ident)
    if not f:
        return None
    near = sorted((x for x in d["finds"] if x["id"] != ident and abs(x["lat"] - f["lat"]) < 4 and abs(x["lon"] - f["lon"]) < 5), key=lambda x: (x["lat"] - f["lat"]) ** 2 + (x["lon"] - f["lon"]) ** 2)[:3]
    kind, label = KINDS[f["kind"]], SPECIAL[f["maybe"]][0] if f.get("maybe") in SPECIAL else KINDS[f["kind"]][1]
    total, series = 0.0, [[FIRST, 0.0]]
    for i, v in enumerate(f["years"]):
        total += v
        series.append([FIRST + 1 + i, round(total, 2)])
    return {**row(f), "name": name(f), "headline": headline(f), "kind_name": label, "place": place(f), "region": f["region"], "region_id": f["region_id"], "box": f["box"], "half_km": f["half_km"], "lead": lead(f), "reasons": reasons(f, d), "certainty": certainty(f), "readings": [] if f.get("known") else readings(f), "limits": LIMITS, "from": f["from"], "from_names": LAND,
            "chart": {"title": f"{label}, total since {FIRST}", "unit": "km²", "decimals": 0 if total >= 100 else 1, "note": CHART_NOTE[f.get("years_from", "maps")], "series": [{"name": label, "role": "main", "points": series}]},
            "history": f.get("history"), "known": f.get("known"), "listed": listed(f), "marked": {"corners": f["corners"], "legend": [{"color": c, "label": n} for c, n in zip(COLORS[kind[3]], STEPS)]} if f.get("corners") else None, "near": [row(x) for x in near], "sources": d["scan"]["sources"]}


def lead(f: dict) -> str:
    text = f"{'Nearest town' if f['town']['km'] >= 6 else 'Town'}: {f['town']['name']} ({f['town']['pop']:,} people)." if f["town"].get("pop") else ""
    b = before(f)
    if b and f["kind"] in ("city", "site", "solar", "mine", "farm", "water"):
        text = f"Before that, the land was mostly {b}. " + text
    return text


def finds(country: str = "", region: str = "", kind: str = "", limit: int = 5) -> dict:
    """For other pages: the most unusual finds in a country (Natural Earth code) or region (id from static/world), and how many there are."""
    d = data()
    found = [f for f in (d["finds"] if d else []) if (not country or country in (f["a3"], f["iso3"])) and (not region or str(f["region_id"]) == region) and (not kind or f["kind"] == kind)]
    return {"total": len(found), "finds": [row(f) for f in found[:limit]]}
