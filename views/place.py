"""One location in detail: short term, long term, high-resolution imagery."""
import pandas as pd
import streamlit as st

from atom import pipeline, ui, watchlist
from atom.analysis import indices, change_map
from atom.sources import satellite, wayback

RULES, PLACES = watchlist.load_rules(), watchlist.load_places()


@st.cache_data(show_spinner=False, ttl=24 * 3600)
def wayback_load(lat: float, lon: float, zoom: int, per_year_count: int):
    return wayback.time_series(lat, lon, zoom, per_year_count)


def with_progress(func, *args):
    bars = st.progress(0.0, text="Loading images")
    res = func(*args, progress=lambda f, g, w: bars.progress(f / g, text=f"Loading images: {w} ({f}/{g})"))
    bars.empty()
    return res


def areas_chart(df: pd.DataFrame, km2: float) -> None:
    ui.lines({ui.CLASS_NAME[k]: (df[f"{k}_share"] / 100 * km2, ui.CLASS_COLOR[k]) for k in ui.CLASS_COLOR}, " km²", 320, True, decimals=2)


def before_after(images: dict, selection: list, place: dict, key: str) -> None:
    st.subheader("Before and after", anchor=False)
    a, b = st.columns(2)
    va = a.selectbox("Before", selection, index=0, key=f"{key}_a")
    vb = b.selectbox("After", selection, index=len(selection) - 1, key=f"{key}_b")
    area_map, shares = change_map.make_change_map(images[va], images[vb], place["ground"])
    for column, image, text in zip(st.columns(3), [indices.true_color(images[va]["bands"]), indices.true_color(images[vb]["bands"]), area_map],
                                  [images[va]["meta"]["date"], images[vb]["meta"]["date"], "Change"]):
        column.image(image, caption=text, width="stretch")
    names = {"newly_built": ("#e62828", "Newly built-up"), "vegetation_lost": ("#f5c81e", "Vegetation lost"), "vegetation_gained": ("#28c846", "New vegetation"),
             "water_gained": ("#2878ff", "New water"), "water_lost": ("#aa3cdc", "Water lost")}
    st.markdown('<div class="a-header">' + "".join(
        f'<span><span style="color:{f}">■</span> {n}: {ui.num(shares[k] / 100 * pipeline.area(place), " km²", 2, False)}</span>' for k, (f, n) in names.items())
        + "</div>", unsafe_allow_html=True)


ui.head("Location details")
if not PLACES:
    st.info("The watchlist is empty. You can create locations under “Edit locations”.")
    st.stop()
names = [o["name"] for o in PLACES]
place = PLACES[names.index(st.selectbox("Location", names, label_visibility="collapsed"))]
rule, km2 = RULES.get(place["category"], {}), pipeline.area(place)
st.caption(f"{rule.get('name', place['category'])}, area {ui.num(km2, ' km²', 0, False)}. {place['note']}. "
           f"[Open in Google Maps](https://www.google.com/maps/@{place['lat']},{place['lon']},15z/data=!3m1!1e3)")
short, long, high = st.tabs(["Short term", "Long term", "High resolution"])

with short:
    key = ("short", place["name"], place["lat"], place["lon"], place["radius_km"], place["ground"])
    if st.button("Load the last 12 months", type="primary"):
        st.session_state["short"] = (key, with_progress(pipeline.short_term, place, 12))
    stored = st.session_state.get("short")
    if stored and stored[0] == key:
        res = stored[1]
        df, ev = res["df"], res["events"]
        if df.empty:
            st.error("No cloud-free images in this period.")
        else:
            columns = st.columns(4)
            columns[0].metric("Built-up now", ui.num(df["built_km2"].iloc[-1], " km²", 2, False), help=f"Image from {df['date'].iloc[-1]}")
            for s, (n, title) in zip(columns[1:], [(12, "on the previous year"), (3, "3 months"), (1, "1 month")]):
                v = res["comparisons"][n]
                s.metric(f"Change, {title}", ui.num(v["built_km2"], " km²", 2) if v else "no data", help=f"{v['since']} to {v['until']}" if v else None)
            areas_chart(df, km2)
            before_after(res["images"], list(df.index), place, "short")
            with st.expander("Month-to-month changes"):
                if not ev.empty:
                    ui.table(ev.assign(event=ev["event"].map({True: "yes", False: ""})).rename(columns={
                        "since": "Image before", "until": "Image after", "built_km2": "Change built-up (km²)", "vegetation_km2": "Change vegetation (km²)",
                        "water_km2": "Change water (km²)", "event": "Event"}))
                    st.caption(f"Counts as an event from {ui.num(ev.attrs.get('threshold_km2'), ' km²', 2, False)} change. In winter, snow and low sun can look like events.")

with long:
    a, b, c = st.columns([2, 1, 1])
    sensor = a.selectbox("Satellite", list(satellite.SENSORS), format_func=lambda s: satellite.SENSORS[s]["name"])
    possible = satellite.available_years(sensor, 1985)
    since = b.selectbox("From", possible, index=possible.index(2000) if 2000 in possible else 0)
    step = c.selectbox("Interval in years", [1, 2, 3, 5], index=1 if sensor == "landsat" else 0)
    years = sorted({*range(since, possible[-1] + 1, step), possible[-1]})
    key = ("long", place["name"], place["lat"], place["lon"], place["radius_km"], place["ground"], sensor, tuple(years))
    if st.button("Load years", type="primary"):
        st.session_state["long"] = (key, with_progress(pipeline.long_term, place, years, sensor))
    stored = st.session_state.get("long")
    if stored and stored[0] == key:
        res = stored[1]
        df = res["df"]
        if df.empty:
            st.error("No usable images found.")
        else:
            areas_chart(df, km2)
            st.caption("The satellite changes around 2013 (Landsat 5/7 to 8/9). A small jump there can be a measurement difference.")
            if res["facts"].empty:
                st.info("The table needs at least 6 usable years.")
            else:
                ui.table(res["facts"])
            before_after(res["images"], list(df.index), place, "long")
            with st.expander("All years as images"):
                columns = st.columns(6)
                for i, image in enumerate(res["images"].values()):
                    columns[i % 6].image(indices.true_color(image["bands"]), caption=image["meta"]["date"], width="stretch")

with high:
    st.caption("Esri Wayback, below 1 m, from 2014. Only versions with a new image. The date is that of the map release, the capture can be older.")
    a, b = st.columns(2)
    zoom = a.select_slider("Zoom", [14, 15, 16, 17], value=16)
    per_year_count = b.selectbox("Versions per year to check", [1, 2, 4])
    key = (place["lat"], place["lon"], zoom, per_year_count)
    if st.button("Load images", type="primary"):
        with st.spinner("Loading images"):
            st.session_state["wb"] = (key, wayback_load(*key))
    if st.session_state.get("wb", (None,))[0] == key:
        columns = st.columns(3)
        for i, entry in enumerate(st.session_state["wb"][1]):
            columns[i % 3].image(entry["image"], caption=entry["date"], width="stretch")

if rule.get("limitations"):
    st.caption(f"Not measurable: {rule['limitations']}")
