"""Gemeinsam genutzte Daten für Karte und Bericht, im Speicher gehalten."""
import datetime as dt

import streamlit as st

from atom import weltlauf
from atom.quellen import geodaten, wayback


@st.cache_data(show_spinner="Lade Schiffs-, Klima- und Kursdaten. Beim ersten Mal dauert das etwa eine Minute.", ttl=3 * 3600)
def welt() -> dict:
    return weltlauf.rechnen()


@st.cache_data(show_spinner="Bereite Kartenebenen vor. Beim ersten Mal dauert das etwa eine Minute.", ttl=3 * 3600)
def ebenen(bis: dt.date) -> dict:
    return geodaten.aufbauen(bis)


@st.cache_data(show_spinner=False, ttl=24 * 3600)
def luftbilder() -> list[dict]:
    """Je Jahr die letzte Version des Luftbild-Archivs, dazu die allererste. Datum = Kartenversion, nicht Aufnahme."""
    try:
        alle = wayback.versionen()
    except Exception as e:
        print(f"[wayback] {e!r}")
        return []
    je_jahr = {v["datum"][:4]: v for v in alle}
    liste = [alle[0]] + [v for v in je_jahr.values() if v["nummer"] != alle[0]["nummer"]]
    return [{"datum": v["datum"], "url": v["url"].replace("{level}", "{z}").replace("{row}", "{y}").replace("{col}", "{x}")} for v in liste]
