"""atom121: entry point and navigation.

Start with: atom121.app or start.command

  views/          the individual pages (display only), the start page is area_map.py
  atom/area_map/  the map component (JavaScript and CSS)
  atom/ui.py      colours, fonts, charts
  atom/sources    where data comes from      atom/analysis  what is computed from it
  config/         watchlist and rules
"""
from pathlib import Path

import streamlit as st

from atom import ui

BRAND = Path(__file__).resolve().parent / "static" / "brand"
st.set_page_config(page_title="atom121", layout="wide", page_icon=str(BRAND / "symbol.svg"))
st.logo(str(BRAND / "logo.svg"), size="large")
st.markdown(ui.CSS, unsafe_allow_html=True)

st.navigation([
    st.Page("views/area_map.py", title="Map", icon=":material/public:", default=True),
    st.Page("views/measurements.py", title="Trade and climate", icon=":material/insights:"),
    st.Page("views/development.py", title="Development", icon=":material/trending_up:"),
    st.Page("views/watchlist.py", title="Watchlist", icon=":material/visibility:"),
    st.Page("views/place.py", title="Location details", icon=":material/location_on:"),
    st.Page("views/mining.py", title="Bitcoin network", icon=":material/memory:"),
    st.Page("views/miner_sites.py", title="Miner sites", icon=":material/factory:"),
    st.Page("views/settings.py", title="Edit locations", icon=":material/edit_location_alt:"),
], position="top").run()
