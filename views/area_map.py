"""Start page: the map and, next to it, the analysis of whatever you click."""
import datetime as dt
import re
from html import escape

import numpy as np
import pandas as pd
import requests
import streamlit as st

from atom import area_map as map_component
from atom import buildings, crop_pipeline, cache, load, pipeline, model, point, ui, watchlist
from atom.analysis import facts, change_map
from atom.sources import geodata, portwatch, satellite

S = st.session_state
START = {"center": [25, 22], "zoom": 1.15, "layers": ["places", "straits", "routes", "cropland"], "metric": "import", "background": "satellite"}
S.setdefault("focus", {"kind": "world"})
S.setdefault("camera", {**START, "no": 0})

RULES, PLACES = watchlist.load_rules(), watchlist.load_places()
world = load.world()
until = (world["data_date"] if world["data_date"] is not None else pd.Timestamp.now() - pd.Timedelta(days=5)).date()
info = load.layers(until)
STRAITS, PORTS, COUNTRIES, CROPLAND = (geodata.read(n) for n in ("straits", "ports", "countries", "cropland"))


def fly_to(**target) -> None:
    S["camera"] = {**target, "no": S["camera"]["no"] + 1}


def focus(new: dict, **target) -> None:
    S["focus"] = new
    S.pop("result", None)
    S.pop("image_kind", None)
    S.pop("buildings", None)
    if target:
        fly_to(**target)


def zoom_for(radius_km: float) -> float:
    return {1: 14.2, 2: 13.2, 3: 12.6, 4: 12.2, 5: 11.9}.get(round(radius_km), 11)


def go_to_place(name: str) -> None:
    o = next((o for o in PLACES if o["name"] == name), None)
    if o:
        focus({"kind": "place", "id": name}, center=[o["lon"], o["lat"]], zoom=zoom_for(o["radius_km"]), layers=["places", "names"], background="satellite")


def clicked() -> None:
    a = S["world_map"].selection
    if not a:
        return
    if a["kind"] == "place":
        go_to_place(a["id"])
    elif a["kind"] == "strait" and a["id"] in STRAITS:
        m = STRAITS[a["id"]]
        focus(a, center=[m["lon"], m["lat"]], zoom=5)
    else:
        focus(a)


def search_items() -> None:
    text = S["search"].strip()
    if not text:
        return
    S.pop("search_error", None)
    k = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*[,;\s]\s*(-?\d+(?:\.\d+)?)", text)
    if k and abs(float(k[1])) <= 85 and abs(float(k[2])) <= 180:
        lat, lon, name = float(k[1]), float(k[2]), ""
    else:
        try:
            r = requests.get("https://nominatim.openstreetmap.org/search", params={"q": text, "format": "json", "limit": 1, "accept-language": "en"},
                             headers={"User-Agent": "geo-private-tool/0.4"}, timeout=15)
            r.raise_for_status()
            hits = r.json()
        except (requests.RequestException, ValueError):
            S["search_error"] = "The place search is not responding right now. Coordinates such as “51.95, 4.0” still work."
            return
        if not hits:
            S["search_error"] = f"“{text}” not found. Try a more specific name or coordinates."
            return
        lat, lon, name = float(hits[0]["lat"]), float(hits[0]["lon"]), hits[0]["display_name"].split(",")[0]
    focus({"kind": "point", "lon": round(lon, 5), "lat": round(lat, 5), "name": name}, center=[lon, lat], zoom=12.5, layers=["places", "names"], background="satellite")


# =============================== Analysis on the right ===============================

def back_button() -> None:
    st.button("Back to the world view", on_click=focus, args=({"kind": "world"},), kwargs=START, icon=":material/public:")


def indicator(value: str, text: str) -> None:
    st.markdown(f'<div class="a-number">{escape(value)}</div><div class="a-text">{escape(text)}</div>', unsafe_allow_html=True)


def panel_world() -> None:
    st.markdown('<div class="a-statement">Click the map and see what has changed there.</div>', unsafe_allow_html=True)
    st.markdown("Any point on Earth works, ideally zoomed in close. Straits, ports and countries show their shipping data. "
                "Use “Before/after” at the bottom of the map to compare imagery from 2014 onwards.")
    st.subheader("My locations", anchor=False)
    for o in PLACES:
        e = cache.load_json("long_term", cache.slug(o["name"], pipeline.LONG_TERM_SENSOR)) or {}
        g = next((r for r in e.get("facts", []) if r["Class"] == facts.CLASSES["built"]), None) if e.get("model") else None
        row = f"Built-up since {e['since']}: {ui.num(g['Change (km²)'], ' km²', 1)}" if g else RULES.get(o["category"], {}).get("name", "")
        st.button(f"**{o['name']}**  \n{row}", key=f"t_{o['name']}", width="stretch", on_click=go_to_place, args=(o["name"],))
    st.caption(f"Shipping data up to {until:%d %b %Y}.")


@st.cache_data(show_spinner="Loading history", ttl=6 * 3600)
def history(portid: str) -> pd.Series:
    return portwatch.strait(portid)["n_total"].rolling(28).mean().dropna()


def panel_strait(ident: str) -> None:
    m = STRAITS[ident]
    st.subheader(m["name"], anchor=False)
    indicator(ui.num(m["change"], "%", 0), f"{ui.num(m['current'], '', 0, False)} ships per day, {ui.num(m['before'], '', 0, False)} on average in 2023")
    try:
        s = history(ident)
        st.caption("Ships per day, 28-day average")
        ui.lines({"Ships per day": (s, ui.BLUE)}, height_px=220, decimals=0)
    except Exception as e:
        print(f"[map] history {ident}: {e!r}")
        st.info("The history is not available right now.")
    if ident == "chokepoint6":
        st.warning("Many tankers sail here with their signal switched off. The decline is real but smaller than the number.")


def panel_port(ident: str) -> None:
    h = PORTS[ident]
    st.subheader(h["name"], anchor=False)
    st.caption(h["country"])
    indicator(ui.num(h["change"], "%", 0), f"{h['current']} ships in 28 days, {h['before']} in the previous year")
    st.caption("Individual ports vary a lot. A closer look pays off from about 10%.")
    st.button("View and analyse the port up close", type="primary", width="stretch", on_click=focus,
              args=({"kind": "point", "lon": h["lon"], "lat": h["lat"], "name": h["name"]},),
              kwargs=dict(center=[h["lon"], h["lat"]], zoom=12.5, layers=["places", "names"], background="satellite"))


def panel_country(ident: str) -> None:
    l = COUNTRIES[ident]
    st.subheader(l["name"], anchor=False)
    rows = [{"Sea trade": n, "Change (%)": l.get(m), "Tonnes per day": l.get(f"{m}_t")} for m, n in geodata.METRICS.items() if l.get(f"{m}_t") is not None]
    if not rows:
        st.info("There is no shipping data for this country.")
        return
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
        "Change (%)": st.column_config.NumberColumn(format="%+.1f"), "Tonnes per day": st.column_config.NumberColumn(format="localized")})
    st.caption("Last 28 days against the previous year, estimated from ship draught. Without a percentage the quantity is too small.")
    if any(abs(z["Change (%)"] or 0) > geodata.UNSURE for z in rows):
        st.warning("Very large jumps can also be caused by gaps in the ship signals.")


@st.cache_data(show_spinner="Loading history", ttl=6 * 3600)
def cropland_history(name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    return crop_pipeline.season_comparison(next(r for r in crop_pipeline.region_list() if r["name"] == name))


def rank_text(r) -> str:
    if r is None or pd.isna(r):
        return "no data"
    n = round(r / 100 * crop_pipeline.COMPARISON_YEARS)
    return f"higher than in {n} of the {crop_pipeline.COMPARISON_YEARS} previous years"


def panel_cropland(name: str) -> None:
    m = CROPLAND[name]
    st.subheader(m["name"], anchor=False)
    if not m["season"]:
        st.caption("Currently outside the season. Plant condition says little about the next harvest right now.")
    indicator(ui.num(m["vhi"], "", 0, False), f"Plant condition out of 100 ({m['week']}), usual is {ui.num(m['vhi_mean'], '', 0, False)}. That is {rank_text(m['vhi_rank'])}.")
    st.markdown(f"**Rain, last 90 days:** {m['rain']:.0f} mm, {ui.num(m['rain_percent'], '%', 0)} compared with usual, {rank_text(m['rain_rank'])}\n\n"
                f"**Soil moisture, last 90 days:** {rank_text(m['soil_rank'])}")
    try:
        p, w = cropland_history(name)
        st.caption("Plant condition, last 12 months")
        ui.lines({"Last 12 months": (p["current"], ui.BLUE), "Average of the 20 years before": (p["medium"], "#8b8b86")}, height_px=210, decimals=0)
        st.caption("Cumulative rain over 12 months, in mm")
        ui.lines({"Last 12 months": (w["current"], ui.BLUE), "Average of the 20 years before": (w["medium"], "#8b8b86")}, height_px=210, decimals=0)
    except Exception as e:
        print(f"[map] crops {name}: {e!r}")
        st.info("The history is not available right now.")
    st.caption("Sources: NOAA Vegetation Health (province, only the area where this crop grows) and NASA POWER (one point in the growing area, about 50 km resolution). "
               "Plant condition combines greenness and temperature. It measures stress, not yield.")


def reliability(e: dict) -> None:
    """How certain is the result? Measured values, not an estimate."""
    def days(l):
        return ", ".join(f"{dt.date.fromisoformat(t):%d %b %Y}" for t in l)
    g = model.accuracy()
    st.caption(f"Images before: {days(e['since'])}. After: {days(e['until'])}. {e['resolution']} m per pixel, {e['visible']:.0f}% of the area cloud-free.")
    with st.expander("How reliable is this?"):
        l = g.get("land_cover", {}).get(e["sensor"])
        if e["model"] and l:
            st.markdown(f"**Land cover:** at locations the model had never seen, {l['correct'] * 100:.0f}% of the pixels were correct ({l['validation']}). "
                        f"For built-up land, {l['built_precision'] * 100:.0f}% of the reported area was correct and {l['built_recall'] * 100:.0f}% was found. "
                        "Grass, cropland and bare soil are the most likely to be confused.")
        elif not e["model"]:
            st.markdown("**Land cover:** the old colour rule still applies to this satellite. It often confuses built-up land with bare soil.")
        if e["new_construction_model"]:
            t = g["new_construction"]["test"]
            st.markdown(f"**New construction:** in 9 cities the model had never seen, {t['precision'] * 100:.0f}% of the reported new construction was correct and {t['recall'] * 100:.0f}% of the real built-up area was found. "
                        "Treat the red areas as a hint and check them with the before/after slider.")
        elif e["model"]:
            st.markdown("**New construction:** computed by comparing land cover, not measured separately. Check it with the before/after slider.")


@st.cache_data(show_spinner=False, ttl=24 * 3600)
def naip_years(lat: float, lon: float) -> list[int]:
    try:
        return [j for j in buildings.years(lat, lon) if j >= 2012]  # older images are hazier and the model overestimates paved areas there
    except Exception as e:
        print(f"[map] naip years: {e!r}")
        return []


@st.cache_data(show_spinner=False, max_entries=20)
def detect_buildings(lat: float, lon: float, radius_km: float, since: int, until: int) -> dict:
    """Classify both aerial images and mark new buildings. Images go to static/geo like the satellite results."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(2) as pool:
        (a, days_a), (b, days_b) = pool.map(lambda j: buildings.load(lat, lon, radius_km, j), (since, until))
    ca, cb = buildings.classify(a), buildings.classify(b)
    both = (ca != 255) & (cb != 255)
    ca[~both], cb[~both] = 255, 255
    new = buildings.new_buildings(ca, cb) & both
    ident = f"naip2_{lat}_{lon}_{radius_km}_{since}_{until}_{int((model.FOLDER / (buildings.NAME + '.pt')).stat().st_mtime)}"
    import cv2
    return {"since": days_a, "until": days_b, "covered": float(both.mean()) * 100,
            "areas": {k: (buildings.areas(ca)[k], buildings.areas(cb)[k]) for k in buildings.CLASSES},
            "new_km2": float(new.sum()) / 1e6, "new_count": int(cv2.connectedComponents(new.astype(np.uint8), connectivity=8)[0] - 1),
            "corners": satellite.corners(lat, lon, radius_km),
            "images": {"New buildings": point._store(buildings.colored_new(cb, new), ident + "n"),
                       f"Land cover {until}": point._store(buildings.colored(cb), ident + "b"),
                       f"Land cover {since}": point._store(buildings.colored(ca), ident + "a")}}


def panel_buildings(place: dict) -> None:
    """US only: buildings, paved areas and roads at 1 m from NAIP aerial images, and new buildings between two years."""
    if not buildings.available():
        return
    found = naip_years(place["lat"], place["lon"])
    if len(found) < 2:
        return
    st.subheader("Buildings from aerial images (USA)", anchor=False)
    a, b = st.columns(2)
    since = a.selectbox("Aerial image from", found[:-1], index=0, key="naip_since")
    after = [j for j in found if j > since]
    until = b.selectbox("Compare with", after, index=len(after) - 1, key="naip_until")
    radius = min(place["radius_km"], 1.0)  # 2 x 2 km at 1 m are 4 million pixels per year, larger areas take too long
    slug = (place["lat"], place["lon"], radius, since, until)
    if st.button("Detect buildings", width="stretch", key="naip_go"):
        with st.spinner("Loading two aerial images of 2 x 2 km at 1 m and detecting buildings. This takes about one to two minutes."):
            try:
                S["buildings"] = (slug, detect_buildings(*slug))
            except Exception as e:
                import traceback
                traceback.print_exc()
                S.pop("buildings", None)
                st.error("The aerial images are not available right now. Please try again.")
    if "buildings" not in S or S["buildings"][0] != slug:
        return
    e = S["buildings"][1]
    st.segmented_control("Show on the map", ["none", *e["images"]], default="New buildings", key="buildings_view")
    indicator(f"{ui.num(e['new_km2'] * 1e6, ' m²', 0, False)}", f"new building area in {e['new_count']} patches between {since} and {until}")
    st.dataframe(pd.DataFrame([{"Area in km²": k, str(since): v[0], str(until): v[1], "Change": v[1] - v[0]} for k, v in e["areas"].items()]),
                 hide_index=True, width="stretch", column_config={str(since): st.column_config.NumberColumn(format="%.3f"), str(until): st.column_config.NumberColumn(format="%.3f"),
                                                                  "Change": st.column_config.NumberColumn(format="%+.3f")})
    g = buildings.accuracy()
    st.caption(f"Aerial images from {e['since']} and {e['until']}, analysed at 1 m, {e['covered']:.0f}% of the area in both. "
               f"In Delaware, which the model never saw, {g.get('correct', 0) * 100:.0f}% of the pixels were correct. For buildings "
               f"{g.get('building_precision', 0) * 100:.0f}% of the reported area was right and {g.get('building_recall', 0) * 100:.0f}% was found.")
    with st.expander("How to read this"):
        st.markdown("New buildings (pink) are roofs that were vegetation or bare soil in the earlier image. Patches under 25 m² are left out. "
                    "Areas per year depend on the camera and season of each flight and can differ by a few percent without real change; "
                    "the new buildings are the more reliable signal. Bare soil is often missed. Trees over roofs count as trees. "
                    "Trained on Kaggle, so for non-commercial use only.")


def panel_area(place: dict, stored: bool) -> None:
    """Analyse a location: compare two satellite images and put the result on the map."""
    st.subheader(place["name"], anchor=False)
    st.caption(f"{place['lat']:.4f}, {place['lon']:.4f}" + (f". {place['note']}" if place["note"] else ""))
    period = st.segmented_control("Period", ["Long term", "Last year"], default="Long term", key="period") or "Long term"
    if period == "Long term":
        possible = satellite.available_years("landsat", 1985)
        a, b = st.columns(2)
        since = a.selectbox("From", possible[:-1], index=possible.index(2000))
        after = [j for j in possible if j > since]
        end = b.selectbox("To", after, index=len(after) - 1)
    if not stored:
        place["radius_km"] = float(st.selectbox("Area", [1, 2, 3, 5], index=1, format_func=lambda r: f"{2 * r} x {2 * r} km"))
    slug = (place["lat"], place["lon"], place["radius_km"], place["ground"], period, *((since, end) if period == "Long term" else ()))
    if st.button("Compute change", type="primary", width="stretch"):
        with st.spinner("Loading up to six satellite images. For new locations this takes one to two minutes."):
            try:
                # From 2017 there is Sentinel-2: three times as sharp, and the new construction model only works with it
                pair = point.years(place, since, end, "sentinel2" if since >= 2017 else "landsat") if period == "Long term" else point.last_year(place)
                S["result"] = (slug, point.evaluate(place, pair) if pair else None)
            except Exception as e:
                print(f"[map] analysis: {e!r}")
                S.pop("result", None)
                st.error("The satellite images are not available right now. Please try again.")
    if "result" in S and S["result"][0] == slug:
        e = S["result"][1]
        if e is None:
            st.error("There is no usable image pair for this period, mostly because of clouds. Try other years.")
        else:
            st.segmented_control("Show on the map", list(e["images"]), default="Change", key="image_kind")
            st.dataframe(pd.DataFrame([{"Area in km²": k, "Before": w["before"], "After": w["after"], "Change": w["after"] - w["before"]} for k, w in e["areas"].items()]),
                         hide_index=True, width="stretch", column_config={"Before": st.column_config.NumberColumn(format="%.2f"), "After": st.column_config.NumberColumn(format="%.2f"),
                                                                           "Change": st.column_config.NumberColumn(format="%+.2f")})
            reliability(e)
            limitations = RULES.get(place.get("category"), {}).get("limitations")
            if limitations:
                st.caption(f"Not measurable: {limitations}")
    panel_buildings(place)
    if not stored:
        with st.expander("Save as own location"), st.form("new", border=False):
            name = st.text_input("Name", place["name"] if place["name"] != "Selected point" else "")
            category = st.selectbox("Type", list(RULES), format_func=lambda k: RULES[k]["name"])
            if st.form_submit_button("Save location", type="primary"):
                if not name.strip():
                    st.error("Please enter a name.")
                elif name.strip() in [o["name"] for o in PLACES]:
                    st.error("This name already exists.")
                else:
                    watchlist.save_places(PLACES + [{**place, "name": name.strip(), "category": category}])
                    S["focus"] = {"kind": "place", "id": name.strip()}
                    st.rerun()


left, right = st.columns([2.55, 1], gap="small")
slot = left.container()
with right, st.container(key="panel"):
    f = S["focus"]
    place_data = next((o for o in PLACES if f["kind"] == "place" and o["name"] == f["id"]), None)
    valid = {"place": place_data, "strait": f.get("id") in STRAITS, "port": f.get("id") in PORTS, "country": f.get("id") in COUNTRIES, "cropland": f.get("id") in CROPLAND, "point": True}
    st.text_input("Search for a place", key="search", on_change=search_items, placeholder="Search for a place or coordinates", label_visibility="collapsed", icon=":material/search:")
    if "search_error" in S:
        st.warning(S["search_error"])
    if info["failed"] + world["failed"]:
        st.warning("Currently not up to date: " + ", ".join(info["failed"] + world["failed"]))
    if f["kind"] == "world" or not valid.get(f["kind"]):
        panel_world()
    else:
        back_button()
        if f["kind"] == "strait":
            panel_strait(f["id"])
        elif f["kind"] == "port":
            panel_port(f["id"])
        elif f["kind"] == "country":
            panel_country(f["id"])
        elif f["kind"] == "cropland":
            panel_cropland(f["id"])
        elif f["kind"] == "place":
            panel_area(dict(place_data), True)
        else:
            panel_area({"name": f.get("name") or "Selected point", "lat": f["lat"], "lon": f["lon"], "radius_km": 2.0, "ground": "normal", "ticker": [], "note": ""}, False)

# =============================== Map on the left ===============================
overlay = None
if f["kind"] in ("place", "point") and S.get("result") and S["result"][1]:
    e, kind = S["result"][1], S.get("image_kind") or "Change"
    kind = kind if kind in e["images"] else "Change"
    overlay = {"url": e["images"][kind], "corners": e["corners"], "colors": {
        "Change": [("rgb({},{},{})".format(*change_map.COLORS[k]), f"{n}: {ui.num(e['changed'][k], ' km²', 2, False)}") for k, n in change_map.COLOR_NAMES.items()],
        "Land cover": [("rgb({},{},{})".format(*change_map.LAND_COLORS[k]), n) for k, n in point.SINGLE.items()]}.get(kind)}
view = S.get("buildings_view")
if f["kind"] in ("place", "point") and S.get("buildings") and view and view != "none" and view in S["buildings"][1]["images"]:
    e = S["buildings"][1]
    names = {"New building": buildings.NEW_COLOR, "Building already there": buildings.OLD_COLOR} if view == "New buildings" else dict(zip(buildings.CLASSES, buildings.COLORS))
    overlay = {"url": e["images"][view], "corners": e["corners"], "colors": [("rgb({},{},{})".format(*c), n) for n, c in names.items()]}
spot = {"point": f, "port": PORTS.get(f.get("id")), "cropland": CROPLAND.get(f.get("id"))}.get(f["kind"])
with slot:
    map_component.area_map({
        "version": info["version"], "layers": info.get("layers", []), "nasa": info.get("nasa", {}), "aerial_images": load.aerial_images(), "metrics": geodata.METRICS,
        "camera": S["camera"], "selection": f, "overlay": overlay, "scope": None,
        "point": [spot["lon"], spot["lat"]] if spot else None,
        "evidence": [],
        "straits": [m for m in STRAITS.values() if m["main"]], "places": [{"name": o["name"], "lat": o["lat"], "lon": o["lon"]} for o in PLACES],
    }, "world_map", clicked)
