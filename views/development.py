"""How is a location developing? Time series with reliability, followed by the clearly separated interpretation as hypotheses."""
from html import escape

import numpy as np
import pandas as pd
import streamlit as st

from atom import cache, interpretation, development, model, ui, watchlist
from atom.analysis import change_map

KIND = {"industry": "Industry", "logistics": "Logistics", "residential_area": "Residential area", "port": "Port", "mine": "Mine", "region": "City and region"}


def places() -> dict[str, dict]:
    own = [{"half_width_km": max(3.0, o["radius_km"]), "kind": o["category"], **o, "name": f"{o['name']} (own location)"} for o in watchlist.load_places()]
    return {o["name"]: o for o in development.test_locations() + own}


@st.cache_data(show_spinner=False, ttl=6 * 3600)
def load(place: dict, as_of: int) -> dict:
    """stand = number of stored years. When one is added, everything is read again."""
    return development.report(place, read_only=True)


def stored(place: dict) -> int:
    return sum(development._path(place, y).exists() for y in range(development.FIRST_YEAR, pd.Timestamp.now().year + 1))


def time_series_panels(b: dict) -> None:
    left, right = st.columns(2, gap="large")
    f, g, n = b["areas"], b["buildings"], b["night_lights"]
    with left:
        st.subheader("Built-up area and bare soil", anchor=False)
        if f is None or f.empty:
            st.info("No measurement for this location yet.")
        else:
            ui.lines({"Built-up": (f["built"], ui.CLASS_COLOR["built"]), "Bare soil": (f["bare"], ui.CLASS_COLOR["bare"])}, " km²", 260, True, decimals=1)
            st.caption("Own model on Sentinel-2, 10 m resolution, one image per year. Bare soil covers construction sites, mining and storage areas, but also dry earth and desert.")
        if n is not None:
            st.subheader("Night lights", anchor=False)
            ui.lines({"Brightness, first year = 100": (100 * n / n.iloc[0], ui.YELLOW)}, "", 220, True, decimals=0)
            st.caption("VIIRS satellite, about 500 m resolution. Switching to LEDs can make places look darker.")
    with right:
        if g is not None:
            st.subheader("Buildings: residential and commercial", anchor=False)
            ui.lines({"Residential": (g["residential_km2"], ui.BLUE), "Commercial and industrial": (g["commercial_km2"], ui.ORANGE)}, " km²", 260, True, decimals=2)
            st.caption("EU data (GHSL), building footprints without roads. The EU extrapolated the 2020 value. More recent years are not available split by residential and commercial.")
        u = b.get("use")
        if u is not None and not u.empty:
            g2 = model.accuracy().get("built_use", {})
            st.subheader("Residential and commercial zones, own model", anchor=False)
            ui.lines({"Residential": (u["residential_km2"], ui.BLUE), "Commercial and industrial": (u["commercial_km2"], ui.ORANGE)}, " km²", 260, True, decimals=1)
            st.caption("Own model on Sentinel-2, 10 m, one image per year, also after 2020. It measures zones including yards, parking and roads, so the values are larger than the EU building footprints. "
                       f"In two regions it never saw, it found {g2.get('commercial_recall', 0) * 100:.0f}% of the commercial areas and {g2.get('commercial_precision', 0) * 100:.0f}% of what it reported was correct. "
                       "Across the 20 test locations its commercial area follows the EU value for 2020 (correlation 0.80), but the share of commercial land is often too high, and mines can be taken for housing. Use the trend, not the absolute value. Trained on Kaggle, non-commercial use only.")
        if g is not None:
            st.subheader("Population in the area", anchor=False)
            ui.lines({"Population": (g["population"], ui.TEAL)}, "", 220, True, decimals=0)
            st.caption("EU estimate (GHSL) from censuses, distributed over buildings.")


def more(b: dict) -> None:
    r, w, t = b.get("radar"), b.get("heat"), b.get("weather")
    a, c, d = st.columns(3, gap="large")
    with a:
        if r is not None and len(r):
            st.subheader("Radar", anchor=False)
            ui.lines({"Strong backscatter": (r["strong_km2"], ui.BLUE)}, " km²", 220, True, decimals=2)
            st.caption("Sentinel-1, 20 m. Area that reflects radar strongly: buildings, metal, ships, containers. Independent of clouds and light, always the same orbit.")
    with c:
        if w is not None and len(w):
            st.subheader("Heat", anchor=False)
            ui.lines({"Hottest 5% above the median": (w["spread_degrees"], ui.ORANGE)}, " °C", 220, True, decimals=1)
            st.caption("Landsat, summer, morning. How much warmer the hottest spots are than the location as a whole. Mostly sun on roofs and asphalt, only rarely waste heat.")
    with d:
        if t is not None and len(t):
            st.subheader("Weather", anchor=False)
            ui.lines({"Rain per year": (t["rain"][t.index >= 2000], ui.TEAL)}, " mm", 220, decimals=0)
            st.caption("NASA POWER, about 50 km resolution. Dry years make fields look like bare soil, which helps to explain jumps.")


def reliability(m: dict, b: dict) -> None:
    def signal_word(v):
        return "clear" if v["clear"] else "within the usual variation"
    st.dataframe(pd.DataFrame([{"Measurement": v["name"], "Per year": ui.num(v["percent"], " points" if v.get("points") else "%", 1), "Period": v["period"],
                                "Signal": signal_word(v) if k in ("built", "bare", "light", "radar") else "official" if k.endswith(("_region", "_country")) else "estimated", "Source": v["source"]} for k, v in m.items()]),
                 hide_index=True, width="stretch")
    with st.expander("How reliable is this?"):
        l = model.accuracy().get("land_cover", {}).get("sentinel2")
        if l:
            st.markdown(f"**Built-up area:** at locations the model had never seen, {l['built_precision'] * 100:.0f}% of the area reported as built-up was correct, and {l['built_recall'] * 100:.0f}% of the real built-up area was found. "
                        f"Bare soil is much less certain (score {l['f1']['Bare soil'] * 100:.0f} out of 100).")
        st.markdown("**Signal:** “clear” means that the change is at least three times as large as the typical variation of single years around the trend line.")
        f = b["areas"]
        if f is not None and len(f):
            st.markdown(f"**Images:** {len(f)} years, {f.attrs.get('visible', 0) * 100:.0f}% of the area cloud-free in all years. Captured on: " + ", ".join(pd.to_datetime(f["day"]).dt.strftime("%d %b %Y")) + ".")
        st.markdown("**Official figures** apply to the whole country or region, not to the image area.")


def maps(place: dict) -> None:
    present = [(j, k) for j in range(development.FIRST_YEAR, pd.Timestamp.now().year + 1) if (k := development.class_map(place, j, True)) is not None]
    if len(present) < 2:
        return
    colors = np.zeros((256, 3), np.uint8)
    for i, n in enumerate(model.NAMES):
        colors[i] = change_map.LAND_COLORS[n]
    for column, (year, (area_map, day)) in zip(st.columns(2, gap="large"), (present[0], present[-1])):
        column.image(colors[area_map], caption=f"Land cover {year} (captured on {pd.Timestamp(day):%d %b %Y})", width="stretch")
    names = {"forest": "Forest", "grass": "Grass and shrub", "cropland": "Cropland", "built": "Built-up", "bare": "Bare soil", "water": "Water"}
    st.markdown('<div class="a-header">' + "".join(f'<span><span style="color:rgb{change_map.LAND_COLORS[k]}">■</span> {n}</span>' for k, n in names.items()) + "</div>", unsafe_allow_html=True)


def show_hypothesis(h: dict) -> None:
    with st.container(border=True):
        st.markdown(f'<div class="a-header"><span>Hypothesis</span><span>Confidence: {h["confidence"]}</span></div><div class="a-statement">{escape(h["title"])}</div>'
                    f'<div class="a-text">{escape(h["text"])}</div>', unsafe_allow_html=True)

        def entries(values):
            return "\n".join(f"- {v['name']}: {ui.num(v['percent'], ' points' if v.get('points') else '%', 1)} per year ({v['period']}, {v['source']})" for v in values)
        st.markdown("**Measurements behind it**\n" + entries(h["evidence"]))
        if h["counter"]:
            st.markdown("**Evidence against it**\n" + entries(h["counter"]))
        r = h["backtest"]
        if r:
            def sentence(label_of, w):
                return f"{label_of}: {w['hits'] * 100:.0f}% correct (± {w['uncertainty'] * 100:.0f}), so **{interpretation.verdict(w)}**"
            st.markdown("**Was the rule right in the past?**\n- " + sentence("House prices 2018 to 2025", r["price"]) + "\n- " + sentence("Rents 2021 to 2024", r["rent"]))
            st.caption(f"Tested on {r['price']['cases']} US counties with this pattern, each against its own state. Guessing scores 50%. The rule has not been tested outside the US.")
        else:
            st.caption("This rule has not been backtested yet.")


ui.head("Development", "What has measurably changed at a location and what it could mean.")
every = places()
name = st.selectbox("Location", list(every), label_visibility="collapsed")
place = every[name]
st.caption(f"{KIND.get(place['kind'], watchlist.load_rules().get(place['kind'], {}).get('name', place['kind']))}, area {2 * place['half_width_km']:.0f} x {2 * place['half_width_km']:.0f} km. "
           f"[Open in Google Maps](https://www.google.com/maps/@{place['lat']},{place['lon']},13z/data=!3m1!1e3)")
as_of = stored(place)
if as_of < 4:
    st.info("This location has not been computed yet. That loads about ten satellite images and takes around five minutes.")
    if st.button("Compute now", type="primary"):
        with st.spinner("Loading images and data. You can leave this page open."):
            development.report(place)
        st.rerun()
    st.stop()
with st.spinner("Loading time series"):
    b = load(place, as_of)
if b["missing"]:
    st.warning("Currently unavailable: " + ", ".join({"areas": "own measurement", "buildings": "EU building data", "night_lights": "Night lights", "official": "official figures", "radar": "Radar", "heat": "Heat", "weather": "Weather"}[k] for k in b["missing"]))
m = interpretation.measurements(b)

st.header("Measured", anchor=False)
time_series_panels(b)
more(b)
reliability(m, b)
maps(place)

st.header("Interpreted", anchor=False)
st.caption("From here on these are assumptions based on fixed rules, not measurements. Other causes are always possible. Not investment advice.")
entries = interpretation.hypotheses(m)
if not entries:
    st.info("The measurements show no clear pattern. In that case there is deliberately no interpretation here.")
for h in entries:
    show_hypothesis(h)

if b["official"]:
    st.header("Official figures over time", anchor=False)
    choice = st.selectbox("Series", list(b["official"]), format_func=lambda k: f"{b['official'][k]['name']} ({b['official'][k]['scope']})")
    a = b["official"][choice]
    ui.lines({a["name"]: (a["series"][a["series"].index >= 2000], ui.BLUE)}, a["unit"], 260, decimals=0 if a["series"].iloc[-1] > 1000 else 1)
    st.caption(f"Source: {a['source']}.")
