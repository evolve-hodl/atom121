"""atom121: Einstieg und Navigation.

Starten: atom121.app oder start.command

  seiten/      die einzelnen Seiten (nur Anzeige), Startseite ist karte.py
  atom/karte/  der Kartenbaustein (JavaScript und CSS)
  atom/ui.py   Farben, Schrift, Diagramme
  atom/quellen woher Daten kommen        atom/analyse  was daraus berechnet wird
  config/      Watchlist und Regeln
"""
from pathlib import Path

import streamlit as st

from atom import ui

MARKE = Path(__file__).resolve().parent / "static" / "marke"
st.set_page_config(page_title="atom121", layout="wide", page_icon=str(MARKE / "zeichen.svg"))
st.logo(str(MARKE / "logo.svg"), size="large")
st.markdown(ui.CSS, unsafe_allow_html=True)

st.navigation([
    st.Page("seiten/karte.py", title="Karte", icon=":material/public:", default=True),
    st.Page("seiten/messwerte.py", title="Handel und Klima", icon=":material/insights:"),
    st.Page("seiten/entwicklung.py", title="Entwicklung", icon=":material/trending_up:"),
    st.Page("seiten/watchlist.py", title="Watchlist", icon=":material/visibility:"),
    st.Page("seiten/ort.py", title="Ort im Detail", icon=":material/location_on:"),
    st.Page("seiten/mining.py", title="Bitcoin-Netz", icon=":material/memory:"),
    st.Page("seiten/einstellungen.py", title="Orte bearbeiten", icon=":material/edit_location_alt:"),
], position="top").run()
