"""Ein Ort im Detail: Kurzfristig, Langzeit, hochauflösende Bilder."""
import pandas as pd
import streamlit as st

from atom import lauf, ui, watchlist
from atom.analyse import indizes, veraenderung
from atom.quellen import satellit, wayback

REGELN, ORTE = watchlist.lade_regeln(), watchlist.lade_orte()


@st.cache_data(show_spinner=False, ttl=24 * 3600)
def wayback_laden(lat: float, lon: float, zoom: int, pro_jahr: int):
    return wayback.zeitreihe(lat, lon, zoom, pro_jahr)


def mit_balken(funktion, *args):
    balken = st.progress(0.0, text="Lade Bilder")
    erg = funktion(*args, fortschritt=lambda f, g, w: balken.progress(f / g, text=f"Lade Bilder: {w} ({f}/{g})"))
    balken.empty()
    return erg


def flaechen_diagramm(df: pd.DataFrame, km2: float) -> None:
    ui.linien({ui.KLASSENNAME[k]: (df[f"{k}_anteil"] / 100 * km2, ui.KLASSENFARBE[k]) for k in ui.KLASSENFARBE}, " km²", 320, True, stellen=2)


def vorher_nachher(bilder: dict, auswahl: list, ort: dict, key: str) -> None:
    st.subheader("Vorher und nachher", anchor=False)
    a, b = st.columns(2)
    va = a.selectbox("Vorher", auswahl, index=0, key=f"{key}_a")
    vb = b.selectbox("Nachher", auswahl, index=len(auswahl) - 1, key=f"{key}_b")
    karte, anteile = veraenderung.veraenderungskarte(bilder[va], bilder[vb], ort["boden"])
    for spalte, bild, text in zip(st.columns(3), [indizes.echtfarben(bilder[va]["baender"]), indizes.echtfarben(bilder[vb]["baender"]), karte],
                                  [bilder[va]["meta"]["datum"], bilder[vb]["meta"]["datum"], "Veränderung"]):
        spalte.image(bild, caption=text, width="stretch")
    namen = {"neu_bebaut": ("#e62828", "Neu bebaut"), "vegetation_weg": ("#f5c81e", "Vegetation weg"), "vegetation_neu": ("#28c846", "Vegetation neu"),
             "wasser_neu": ("#2878ff", "Wasser neu"), "wasser_weg": ("#aa3cdc", "Wasser weg")}
    st.markdown('<div class="a-kopf">' + "".join(
        f'<span><span style="color:{f}">■</span> {n}: {ui.zahl(anteile[k] / 100 * lauf.flaeche(ort), " km²", 2, False)}</span>' for k, (f, n) in namen.items())
        + "</div>", unsafe_allow_html=True)


ui.kopf("Ort im Detail")
if not ORTE:
    st.info("Die Watchlist ist leer. Orte kannst du unter „Orte bearbeiten“ anlegen.")
    st.stop()
namen = [o["name"] for o in ORTE]
ort = ORTE[namen.index(st.selectbox("Ort", namen, label_visibility="collapsed"))]
regel, km2 = REGELN.get(ort["kategorie"], {}), lauf.flaeche(ort)
st.caption(f"{regel.get('name', ort['kategorie'])}, Ausschnitt {ui.zahl(km2, ' km²', 0, False)}. {ort['notiz']}. "
           f"[In Google Maps öffnen](https://www.google.com/maps/@{ort['lat']},{ort['lon']},15z/data=!3m1!1e3)")
kurz, lang, hoch = st.tabs(["Kurzfristig", "Langzeit", "Hochauflösend"])

with kurz:
    key = ("kurz", ort["name"], ort["lat"], ort["lon"], ort["radius_km"], ort["boden"])
    if st.button("Letzte 12 Monate laden", type="primary"):
        st.session_state["kurz"] = (key, mit_balken(lauf.kurzfristig, ort, 12))
    gespeichert = st.session_state.get("kurz")
    if gespeichert and gespeichert[0] == key:
        erg = gespeichert[1]
        df, ev = erg["df"], erg["ereignisse"]
        if df.empty:
            st.error("Keine wolkenfreien Bilder in diesem Zeitraum.")
        else:
            spalten = st.columns(4)
            spalten[0].metric("Bebaut jetzt", ui.zahl(df["bebaut_km2"].iloc[-1], " km²", 2, False), help=f"Bild vom {df['datum'].iloc[-1]}")
            for s, (n, titel) in zip(spalten[1:], [(12, "zum Vorjahr"), (3, "3 Monate"), (1, "1 Monat")]):
                v = erg["vergleiche"][n]
                s.metric(f"Änderung {titel}", ui.zahl(v["bebaut_km2"], " km²", 2) if v else "keine Daten", help=f"{v['von']} bis {v['bis']}" if v else None)
            flaechen_diagramm(df, km2)
            vorher_nachher(erg["bilder"], list(df.index), ort, "kurz")
            with st.expander("Änderungen Monat zu Monat"):
                if not ev.empty:
                    ui.tabelle(ev.assign(ereignis=ev["ereignis"].map({True: "ja", False: ""})).rename(columns={
                        "von": "Bild vorher", "bis": "Bild nachher", "bebaut_km2": "Änderung bebaut (km²)", "vegetation_km2": "Änderung Vegetation (km²)",
                        "wasser_km2": "Änderung Wasser (km²)", "ereignis": "Ereignis"}))
                    st.caption(f"Ereignis ab {ui.zahl(ev.attrs.get('grenze_km2'), ' km²', 2, False)} Änderung. Schnee und tiefer Sonnenstand können im Winter Ereignisse vortäuschen.")

with lang:
    a, b, c = st.columns([2, 1, 1])
    sensor = a.selectbox("Satellit", list(satellit.SENSOREN), format_func=lambda s: satellit.SENSOREN[s]["name"])
    moeglich = satellit.verfuegbare_jahre(sensor, 1985)
    von = b.selectbox("Ab", moeglich, index=moeglich.index(2000) if 2000 in moeglich else 0)
    schritt = c.selectbox("Abstand in Jahren", [1, 2, 3, 5], index=1 if sensor == "landsat" else 0)
    jahre = sorted({*range(von, moeglich[-1] + 1, schritt), moeglich[-1]})
    key = ("lang", ort["name"], ort["lat"], ort["lon"], ort["radius_km"], ort["boden"], sensor, tuple(jahre))
    if st.button("Jahre laden", type="primary"):
        st.session_state["lang"] = (key, mit_balken(lauf.langzeit, ort, jahre, sensor))
    gespeichert = st.session_state.get("lang")
    if gespeichert and gespeichert[0] == key:
        erg = gespeichert[1]
        df = erg["df"]
        if df.empty:
            st.error("Keine brauchbaren Bilder gefunden.")
        else:
            flaechen_diagramm(df, km2)
            st.caption("Um 2013 wechselt der Satellit (Landsat 5/7 auf 8/9). Ein kleiner Sprung dort kann ein Messunterschied sein.")
            if erg["fakten"].empty:
                st.info("Für die Tabelle braucht es mindestens 6 brauchbare Jahre.")
            else:
                ui.tabelle(erg["fakten"])
            vorher_nachher(erg["bilder"], list(df.index), ort, "lang")
            with st.expander("Alle Jahre als Bilder"):
                spalten = st.columns(6)
                for i, bild in enumerate(erg["bilder"].values()):
                    spalten[i % 6].image(indizes.echtfarben(bild["baender"]), caption=bild["meta"]["datum"], width="stretch")

with hoch:
    st.caption("Esri Wayback, unter 1 m, ab 2014. Nur Versionen mit neuem Bild. Das Datum ist das der Kartenversion, die Aufnahme kann älter sein.")
    a, b = st.columns(2)
    zoom = a.select_slider("Zoom", [14, 15, 16, 17], value=16)
    pro_jahr = b.selectbox("Versionen pro Jahr prüfen", [1, 2, 4])
    key = (ort["lat"], ort["lon"], zoom, pro_jahr)
    if st.button("Bilder laden", type="primary"):
        with st.spinner("Lade Bilder"):
            st.session_state["wb"] = (key, wayback_laden(*key))
    if st.session_state.get("wb", (None,))[0] == key:
        spalten = st.columns(3)
        for i, eintrag in enumerate(st.session_state["wb"][1]):
            spalten[i % 3].image(eintrag["bild"], caption=eintrag["datum"], width="stretch")

if regel.get("grenzen"):
    st.caption(f"Nicht messbar: {regel['grenzen']}")
