"""Karte als Streamlit-Baustein. Aussehen in karte.css, Verhalten in karte.js, US-Luftbilder in naip.js, Radar und Wärme in zusatz.js."""
from pathlib import Path

import streamlit as st

_ORDNER = Path(__file__).resolve().parent
_baustein = st.components.v2.component(
    "atom_karte", html='<div class="k-rahmen"></div>', css=(_ORDNER / "karte.css").read_text(),
    js=(_ORDNER / "naip.js").read_text() + (_ORDNER / "zusatz.js").read_text() + (_ORDNER / "karte.js").read_text(), isolate_styles=False)


def karte(daten: dict, key: str, bei_auswahl) -> None:
    """Zeigt die Karte. Bei einem Klick steht die Auswahl in st.session_state[key].auswahl."""
    _baustein(data=daten, key=key, on_auswahl_change=bei_auswahl)
