"""Step 13: writes what the app reads, by default to static/discover: finds.json, marks.zip and the photos. usage: export.py [folder] [data]

"data" leaves out the photos.
"""
import collections
import concurrent.futures as cf
import json
import os
import re
import sys
import zipfile

import cv2
import numpy as np
import pandas as pd
from PIL import Image

import base
import pictures

LESS = {"clearing", "forest", "dry", "razed"}  # kinds that are shown in blue: something went
SOURCES = [
    ("Impact Observatory yearly land cover (CC BY 4.0)", "https://www.impactobservatory.com/maps-for-good/"),
    ("AlphaEarth Foundations satellite embeddings, Google and Google DeepMind (CC BY 4.0)", "https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_SATELLITE_EMBEDDING_V1_ANNUAL"),
    ("Global Renewables Watch, Microsoft (MIT)", "https://github.com/microsoft/global-renewables-watch"),
    ("Global Energy Monitor (CC BY 4.0)", "https://globalenergymonitor.org/"),
    ("GLAD land cover, University of Maryland (CC BY 4.0)", "https://glad.umd.edu/dataset/GLCLUC2020"),
    ("GeoNames (CC BY 4.0)", "https://www.geonames.org/"),
    ("Natural Earth", "https://www.naturalearthdata.com/"),
    ("Contains modified Copernicus Sentinel data", "https://sentinels.copernicus.eu/"),
]
PLANNED = ("operating", "construction", "pre-construction")
OF_KIND = {"solar": {"solar park"}, "mine": {"coal mine", "iron ore mine"}, "water": {"hydropower plant"}}
# a single new site is named after a plant in this order, whatever else is listed there
PLANTS = ["LNG terminal", "chemical plant", "steel plant", "nuclear power plant", "cement plant", "coal power plant", "coal terminal", "hydropower plant",
          "gas or oil power plant", "biomass plant"]
# in the unit of the register for each km²: a plant of this size could be the reason why a town has grown
LARGE = {"LNG terminal": 1, "chemical plant": 400, "steel plant": 600, "nuclear power plant": 400, "cement plant": 1.2, "coal power plant": 300}
# names that the register makes up for parks whose own name is not known
MADE_UP = re.compile(r"(Tehsil|District|Province|County|Municipality|Region|Oblast|State|Prefecture)\b.*\bproject\b|solar (project|farm) [IVXL]+$")


def short(v, digits=2):
    return round(float(v), digits)


def solar_near(o, parks, half):
    """Parks with an exact position on the find or next to it, and large ones whose position is only roughly known but whose size fits.
    Phases of one park are added up."""
    d = np.hypot(parks.lat - o.lat, (parks.lon - o.lon) * np.cos(np.radians(o.lat))) * 111.2
    out = []
    for name, g in parks[(d <= half * 1.5 + 2.5) & (parks.exact | (d <= half))].groupby("name"):
        x = g[g.exact] if g.exact.any() else g
        recent = x.start[x.start >= 2018]
        r = dict(what="solar park", name=name, size=float(x["size"].sum()), unit="MW", start=float(recent.min() if len(recent) else x.start.min()),
                 state=next(s for s in PLANNED if (x.state == s).any()), url=x.url.iloc[0], lat=float(x.lat.mean()), lon=float(x.lon.mean()), exact=bool(g.exact.any()))
        if r["exact"] or r["size"] >= 100 and 8 <= r["size"] / o.km2 <= 170 and not r["start"] < 2018:
            out.append(r)
    return out


def listed(o, marks, corners, parks):
    """Entries of the registers on the marked land or right next to it, new ones first. Distances are measured in the picture for the map."""
    if o.kind not in ("solar", "mine", "water", "site", "city", "coast"):
        return []
    c = 111.3 * np.cos(np.radians(o.lat))
    entries = solar_near(o, parks, max((o.e - o.w) * c, (o.n - o.s) * 110.6) / 2) if o.kind == "solar" else json.loads(o.listed)
    if not entries:
        return []
    h, w = marks.shape
    lon, lat = zip(*corners)
    west, east, south, north = min(lon), max(lon), min(lat), max(lat)
    free = cv2.copyMakeBorder((marks > 0).astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT) == 0
    distance = cv2.distanceTransform(free.astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    pixel = (east - west) * c / w
    out = []
    for x in entries:
        new = (x["start"] or 0) >= 2018 or x["state"] in ("construction", "pre-construction")
        if x["what"] == "oil or gas field" or o.kind in OF_KIND and x["what"] not in OF_KIND[o.kind]:
            continue
        if o.kind in ("site", "city", "coast") and (x["what"] == "solar park" and x["size"] < 10 or not (new and x["state"] in ("operating", "construction", "mothballed"))):
            continue
        if o.kind == "solar" and x["state"] not in PLANNED or o.kind == "water" and not new:
            continue
        exact = x.get("exact", True)
        j, i = int((x["lon"] - west) / (east - west) * w), int((north - x["lat"]) / (north - south) * h)
        far = (distance[min(max(i, 0), h - 1), min(max(j, 0), w - 1)] + max(0, -i, i - h + 1, -j, j - w + 1)) * pixel
        if exact and far > (4 if o.kind == "water" else 2.5 if o.kind == "solar" and x["size"] >= 100 else 1.2):
            continue
        out.append(dict(what=x["what"], name=re.sub(r"\s+", " ", x["name"]).strip(), size=round(x["size"], 1) if x["size"] and x["unit"] else None, unit=x["unit"],
                        start=int(x["start"]) if x["start"] and x["start"] == x["start"] else None, state=x["state"], url=x["url"] if isinstance(x["url"], str) else None,
                        new=bool(new), far=far, rough=None if exact else True))
    largest = collections.defaultdict(float)
    for x in out:
        largest[x["unit"]] = max(largest[x["unit"]], x["size"] or 0)
    return sorted(out, key=lambda x: (not x["new"], -(x["size"] or 0) / max(largest[x["unit"]], 1e-9)))[:5]


def project(o, entries):
    """A find gets the name of an entry only if that is new, fits the kind and is by far the largest one there."""
    q = [x for x in entries if x["new"] and x["state"] in ("operating", "construction")]
    if o.other_name:
        return None
    if o.kind == "site" and o.km2 <= 25:
        return min((x for x in q if x["what"] in PLANTS), key=lambda x: PLANTS.index(x["what"]), default={}).get("name")
    if o.kind in ("city", "coast") and o.km2 <= 5.2:
        fits = lambda x: (x["size"] or 0) / LARGE.get(x["what"], 1e9) / o.km2
        q = sorted((x for x in q if x["start"] and fits(x) >= 1 and x["far"] <= 0.3), key=fits)
        return q[-1]["name"] if q else None
    if o.kind not in OF_KIND or not q or MADE_UP.search(q[0]["name"]) or len(q) > 1 and (q[1]["size"] or 0) > 0.7 * (q[0]["size"] or 0):
        return None
    if o.kind == "solar" and (q[0]["size"] or 0) < 8 * o.km2:  # MW: too small to cover this land
        return None
    return q[0]["name"]


def names(F):
    """Finds that are known by name (names.json, every source was read): the nearest find of a fitting kind."""
    out = {}
    for k in json.load(open(base.HERE / "names.json")):
        d = np.hypot(F.lat - k["lat"], (F.lon - k["lon"]) * np.cos(np.radians(k["lat"]))) * 111.2
        d = d[F.kind.isin(k["kinds"]) & (d <= k["km"])]
        if len(d):
            out.setdefault(d.idxmin(), {c: k[c] for c in ("name", "text", "url", "source")})
        else:
            print("no find for", k["name"])
    return out


def entry(i, o, ident, ranks, r, marks, shared):
    """One find as the app reads it (atom/discover.py)."""
    c = 111.3 * np.cos(np.radians(o.lat))
    f = dict(
        id=ident, kind=o.kind, kind_source=o.source, lat=short(o.lat, 4), lon=short(o.lon, 4), box=[short(v, 4) for v in (o.w, o.s, o.e, o.n)],
        half_km=short(max((o.e - o.w) * c, (o.n - o.s) * 110.6) / 2, 1), km2=short(o.km2, 1 if o.km2 >= 10 else 2), years=[short(getattr(o, y)) for y in base.CHANGE],
        town=dict(name=o.t_name, km=short(o.t_km, 1), way=o.t_way, pop=int(o.t_pop)), region=o.region, region_id=int(o.region_id), a3=o.a3, iso3=o.iso3,
        country=o.country, continent=o.continent, sub=o.sub, rank=ranks, sure=int(o.sure), seen=0.5 if o.seen == 0.5 else int(o.seen), score=shared["count"] - int(o.pos) + 1, corners=r["corners"])
    if o.src == "register":
        f["from"], f["years_from"] = shared["before"].get(str(i)) or {}, "register"
    else:
        f["from"] = {k: short(v) for k in base.CLASSES if (v := getattr(o, "from_" + k)) >= 0.03}
    if isinstance(o.peer, str) and (p := json.loads(o.peer)):
        f["peers"] = dict(rank=int(p[0]), n=int(p[1]), density=int(p[2]), cover=p[3])
    around = o.d_reg if o.wide else o.d_out
    if o.d_in == o.d_in and around == around:
        f["second"] = dict(inside=short(o.d_in, 3), around=short(around, 3), **(dict(wide=True) if o.wide else {}))
    built = shared["history"].get(str(i))
    if built and o.kind in ("city", "site", "coast", "razed") and max(built) >= 0.05:
        f["history"] = [short(v) for v in built]
    if i in shared["names"]:
        f["known"] = shared["names"][i]
    entries = listed(o, marks, r["corners"], shared["parks"])
    if entries:
        f["listed"] = [{k: v for k, v in x.items() if k not in ("new", "far") and v is not None} for x in entries]
    if name := project(o, entries):
        f["project"] = name
    if o.kind == "site" and (o.auto == "mine" or o.fam == "bare"):
        f["maybe"] = "mine"
    elif o.verdict in ("cover", "wood"):
        f["maybe"] = o.verdict
    elif o.kind == "farm" and o.k_solar >= 0.33:
        f["maybe"] = "solar"
    if o.seen > 0 and f"date{base.FIRST}" in r and f"date{base.LAST}" in r:
        f["picture"] = [r[f"date{base.FIRST}"], r[f"date{base.LAST}"]]
    return f


def photo(job):
    source, target = job
    if not os.path.exists(target) or os.path.getmtime(target) < os.path.getmtime(source):
        Image.open(source).convert("RGB").resize((330, 220), Image.LANCZOS).save(target, quality=45, speed=5)


def main(folder, photos=True):
    F = pd.read_parquet("finds.parquet").sort_values("pos")
    G = pd.read_parquet("register.parquet")
    shared = dict(count=len(F), names=names(F), parks=G[(G.what == "solar park") & G.state.isin(PLANNED)].reset_index(drop=True),
                  history=json.load(open("history.json")), before=json.load(open("before.json")))
    ranks = {}
    for scope, columns in (("world", ["kind"]), ("country", ["kind", "a3"])):
        g = F.groupby(columns).km2
        ranks[scope], ranks["of" if scope == "world" else "in_country"] = g.rank(ascending=False, method="first").astype(int), g.transform("size")
    os.makedirs(f"{folder}/pictures", exist_ok=True)
    out, used, jobs = [], set(), []
    with zipfile.ZipFile(f"{folder}/marks.zip", "w", zipfile.ZIP_STORED) as z:
        for i, o in zip(F.index, F.itertuples()):
            ident = f"{o.kind}-{abs(o.lat):.2f}{'n' if o.lat >= 0 else 's'}{abs(o.lon):.2f}{'e' if o.lon >= 0 else 'w'}"
            twin = next(n for n in range(1, 100) if (ident if n == 1 else f"{ident}-{n}") not in used)
            ident = ident if twin == 1 else f"{ident}-{twin}"
            used.add(ident)
            r, marks = json.load(open(f"pics/{i}.json")), np.array(Image.open(f"pics/{i}-mark.png"))
            z.writestr(ident + ".png", pictures.png(marks, o.kind in LESS))
            f = entry(i, o, ident, {k: int(v[i]) for k, v in ranks.items()}, r, marks, shared)
            out.append(f)
            if "picture" in f:
                jobs += [(f"pics/{i}-{y}.webp", f"{folder}/pictures/{ident}-{y}.avif") for y in (base.FIRST, base.LAST)]
    data = dict(scan=dict(sources=[dict(name=n, url=u) for n, u in SOURCES]), check=json.load(open("check.json")), finds=out)
    json.dump(data, open(f"{folder}/finds.json", "w"), ensure_ascii=False, separators=(",", ":"))
    if photos:
        with cf.ProcessPoolExecutor(2) as pool:
            list(pool.map(photo, jobs, chunksize=40))
        keep = {os.path.basename(target) for _, target in jobs}
        for name in os.listdir(f"{folder}/pictures"):
            if name not in keep:
                os.remove(f"{folder}/pictures/{name}")
    print(len(out), "finds,", len(shared["names"]), "known by name,", sum("project" in f for f in out), "named after a plant,", len(jobs), "photos")


if __name__ == "__main__":
    args = sys.argv[1:]
    photos = "data" not in args
    folders = [a for a in args if a != "data"]
    main(os.path.join(base.START, folders[0]) if folders else str(base.REPO / "static" / "discover"), photos)
