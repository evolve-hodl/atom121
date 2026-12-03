"""Watchlist: all locations, split into short term and long term."""
import pandas as pd
import streamlit as st

from atom import cache, pipeline, ui, watchlist
from atom.analysis import facts

RULES, PLACES = watchlist.load_rules(), watchlist.load_places()


def every(func, title: str) -> None:
    bars = st.progress(0.0, text=title)
    for i, place in enumerate(PLACES):
        func(place, progress=lambda f, g, w, i=i, place=place: bars.progress((i + f / g) / len(PLACES), text=f"{place['name']}: {w}"))
    bars.empty()


a, b, c = st.columns([4, 1, 1], vertical_alignment="bottom")
with a:
    ui.head("Watchlist", "Area measured from satellite images, detected by the project's own land cover model.")
if b.button("Load months", type="primary", width="stretch", help="Sentinel-2, one image per month"):
    every(pipeline.short_term, "Short term")
if c.button("Load years", width="stretch", help="Landsat since 2000. The first time takes 2 to 5 minutes per location"):
    every(pipeline.long_term, "Long term")

st.header("Short term: last 12 months", anchor=False)
rows = []
for place in PLACES:
    e = cache.load_json("short_term", cache.slug(place["name"]))
    if not e:
        rows.append({"Location": place["name"], "Assessment": "not loaded yet"})
        continue
    noise, v = e.get("variation_km2"), e.get("comparison_12m")
    d = v["built_km2"] if v else None
    if d is None:
        verdict = "no image from the previous year"
    elif not noise:
        verdict = "too few images"
    elif abs(d) <= 3 * noise:
        verdict = "within the measurement noise"
    elif not v.get("unanimous"):
        verdict = "months contradict each other"
    else:
        verdict = "clear increase" if d > 0 else "clear decrease"
    rows.append({
        "Location": place["name"], "Assessment": verdict, "Change on previous year (km²)": d,
        "Change 3 months (km²)": (e.get("comparison_3m") or {}).get("built_km2"),
        "Change 1 month (km²)": (e.get("comparison_1m") or {}).get("built_km2"),
        "Measurement noise ± (km²)": noise, "Built-up now (km²)": e["built_km2"], "Last image": e["last_image"],
    })
ui.table(pd.DataFrame(rows))
st.caption("Only the comparison with the previous year is assessed: the last three months, each against the same month of the previous year, and the median of these. "
           "“Clear” means more than three times the usual monthly variation, with all months pointing in the same direction. Changes over 1 and 3 months include season and sun angle.")

st.header(f"Long term: since {pipeline.LONG_TERM_FROM}", anchor=False)
rows = []
for place in PLACES:
    e = cache.load_json("long_term", cache.slug(place["name"], pipeline.LONG_TERM_SENSOR))
    if not e or not any(r["Class"] == facts.CLASSES["built"] for r in e["facts"]):  # missing or from the old method
        rows.append({"Location": place["name"], "Period": "please use “Load years”"})
        continue
    f = {r["Class"]: r for r in e["facts"]}
    g = f[facts.CLASSES["built"]]
    rows.append({
        "Location": place["name"], "Period": f"{e['since']} to {e['until']}", "Built-up start (km²)": g.get("Start (km²)"),
        "Built-up end (km²)": g.get("End (km²)"), "Change (km²)": g["Change (km²)"], "Change (%)": g["Change (%)"],
        "Largest jump": str(g["largest jump"]), "Note": "not meaningful, almost everything is bare soil" if e.get("saturated") else "",
    })
ui.table(pd.DataFrame(rows))
st.caption("Start and end are the median of the first and last three images. Without a percentage, the starting area was too small for a useful comparison.")
