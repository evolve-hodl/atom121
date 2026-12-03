"""Worldwide measurements: sea trade, straits, ocean temperature. Numbers only, no interpretation."""
import streamlit as st

from atom import load, ui
from atom.analysis import world
from atom.sources import portwatch

e = load.world()
left, right = st.columns([5, 1], vertical_alignment="bottom")
with left:
    as_of = f"Shipping data up to {e['data_date']:%d %b %Y}" if e["data_date"] is not None else "No shipping data"
    ui.head("Trade and climate", f"{as_of}. 28-day average, compared with the previous year.")
if right.button("Reload", width="stretch"):
    load.world.clear()
    st.rerun()
if e["failed"]:
    st.warning("Currently unavailable: " + ", ".join(e["failed"]))

SERIES_MAP = [("WLD", "import", "Seaborne imports worldwide"), ("WLD", "import_container", "Container imports worldwide"), ("CHN", "import_dry_bulk", "Dry bulk imports China"),
          ("AUS", "export_dry_bulk", "Dry bulk exports Australia"), ("BRA", "export_dry_bulk", "Dry bulk exports Brazil"), ("WLD", "export_tanker", "Oil and gas exports worldwide")]
series_map = [(n, world.prev_year(e["country"][i][s])) for i, s, n in SERIES_MAP if i in e["country"]]

st.header("Sea trade in tonnes", anchor=False)
for start in range(0, len(series_map), 3):
    for column, (name, y) in zip(st.columns(3), series_map[start:start + 3]):
        with column.container(border=True):
            st.metric(name, ui.num(float(y.iloc[-1]), "%"), help="Estimated from ship size and draught (IMF PortWatch)")
            st.caption(f"on the previous year, {world.classify(y)}")
            ui.lines({name: (y, ui.BLUE)}, "%", 170, band=world.band(y))
st.caption("Grey area: usual variation of the series.")

if e["narrow"]:
    st.header("Ships through straits", anchor=False)
    ident = st.selectbox("Strait", list(e["narrow"]), format_func=portwatch.STRAITS.get, label_visibility="collapsed")
    s = e["narrow"][ident]["n_total"].rolling(28).mean().dropna()
    normal = float(e["narrow"][ident]["n_total"]["2023-01":"2023-10"].mean())
    st.markdown(f"**{ui.num(float(s.iloc[-1]), '', 0, False)} ships per day**, the average from January to October 2023 was {ui.num(normal, '', 0, False)}.")
    ui.lines({"Ships per day": (s, ui.BLUE)}, height_px=260, decimals=0)
    st.caption("Only ships with their signal switched on are counted. In crisis areas such as Hormuz many sail without it, so the decline there is smaller than the number.")

if not e["regions"].empty:
    st.header("Regions", anchor=False)
    r = e["regions"]
    clean = r[(r["Note"] == "") & (r["Region"] != "World")].sort_values("Imports (%)", ascending=False)
    st.caption("Seaborne imports, change on the previous year. Regions with implausibly large jumps only appear in the table.")
    if not clean.empty:
        ui.bars(list(clean["Region"]), list(clean["Imports (%)"]))
    with st.expander("All regions as a table"):
        ui.table(r)

if e["oni"] is not None:
    st.header("Ocean temperature in the Pacific", anchor=False)
    o = e["oni"]
    st.markdown(f"**{ui.num(float(o.iloc[-1]), ' °C', 2)}** compared with usual (mean around {o.index[-1]:%m/%Y}). From 0.5 °C the US weather service NOAA speaks of El Niño, from -0.5 °C of La Niña.")
    ui.lines({"Deviation": (o["2000":], ui.BLUE)}, " °C", 240)
