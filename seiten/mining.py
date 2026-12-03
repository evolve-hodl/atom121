"""Bitcoin-Netz: Rechenleistung und Schwierigkeit. Nur Messwerte, keine Kurse."""
import pandas as pd
import streamlit as st

from atom import ui
from atom.quellen import krypto


@st.cache_data(show_spinner="Lade Netzdaten", ttl=3600)
def laden():
    return krypto.hashrate("all"), krypto.difficulty_anpassungen("all"), krypto.naechste_anpassung()


def aend(reihe: pd.Series, tage: int):
    alt = reihe[reihe.index <= reihe.index[-1] - pd.Timedelta(days=tage)]
    return (float(reihe.iloc[-1]) / float(alt.iloc[-1]) - 1) * 100 if len(alt) else None


ui.kopf("Bitcoin-Netz", "Quelle: mempool.space. Rechenleistung als 7-Tage-Schnitt.")
try:
    hr, anpassungen, naechste = laden()
except Exception as fehler:
    st.error(f"Daten gerade nicht erreichbar: {fehler}")
    st.stop()
hr7, letzte = hr["hashrate_ehs"].rolling(7).mean().dropna(), anpassungen.iloc[-1]
for s, (titel, wert, text) in zip(st.columns(4), [
    ("Rechenleistung", ui.zahl(hr7.iloc[-1], " EH/s", 0, False), f"{ui.zahl(aend(hr7, 30), ' %')} in 30 Tagen"),
    ("Änderung in 1 Jahr", ui.zahl(aend(hr7, 365), " %"), f"{ui.zahl(aend(hr7, 1095), ' %')} in 3 Jahren"),
    ("Letzte Difficulty-Anpassung", ui.zahl(letzte["aenderung_prozent"], " %"), f"am {letzte['datum']:%d.%m.%Y}"),
    ("Nächste, laut mempool.space", ui.zahl(naechste["geschaetzte_aenderung_prozent"], " %"), f"um den {naechste['datum']:%d.%m.%Y}"),
]):
    with s.container(border=True):
        st.metric(titel, wert)
        st.caption(text)
wahl = st.segmented_control("Zeitraum", ["1 Jahr", "3 Jahre", "5 Jahre"], default="3 Jahre", label_visibility="collapsed") or "3 Jahre"
st.caption("Rechenleistung in EH/s")
ui.linien({"Rechenleistung": (hr7[hr7.index >= hr7.index[-1] - pd.Timedelta(days=365 * int(wahl[0]))], ui.BLAU)}, hoehe=320, stellen=0)
