"""Wie entwickelt sich ein Ort? Messreihen mit Verlässlichkeit, darunter klar getrennt die Deutung als Hypothese."""
from html import escape

import numpy as np
import pandas as pd
import streamlit as st

from atom import cache, deutung, entwicklung, modell, ui, watchlist
from atom.analyse import veraenderung

ART = {"industrie": "Industrie", "logistik": "Logistik", "wohngebiet": "Wohngebiet", "hafen": "Hafen", "mine": "Mine", "region": "Stadt und Region"}


def orte() -> dict[str, dict]:
    eigene = [{"umkreis_km": max(3.0, o["radius_km"]), "art": o["kategorie"], **o, "name": f"{o['name']} (eigener Ort)"} for o in watchlist.lade_orte()]
    return {o["name"]: o for o in entwicklung.testorte() + eigene}


@st.cache_data(show_spinner=False, ttl=6 * 3600)
def laden(ort: dict, stand: int) -> dict:
    """stand = Zahl der gespeicherten Jahre. Kommt eines dazu, wird neu gelesen."""
    return entwicklung.bericht(ort, nur_lesen=True)


def gespeichert(ort: dict) -> int:
    return len(list((cache.CACHE_ORDNER / "entwicklung").glob(cache.schluessel(round(ort["lat"], 4), round(ort["lon"], 4), ort["umkreis_km"]) + "_*.npz")))


def zeitreihen(b: dict) -> None:
    links, rechts = st.columns(2, gap="large")
    f, g, n = b["flaechen"], b["gebaeude"], b["nachtlicht"]
    with links:
        st.subheader("Bebaute Fläche und offener Boden", anchor=False)
        if f is None or f.empty:
            st.info("Noch keine Messung für diesen Ort.")
        else:
            ui.linien({"Bebaut": (f["bebaut"], ui.KLASSENFARBE["bebaut"]), "Offener Boden": (f["offen"], ui.KLASSENFARBE["offen"])}, " km²", 260, True, stellen=1)
            st.caption("Eigenes Modell auf Sentinel-2, 10 m genau, ein Bild pro Jahr. Offener Boden sind Baustellen, Abbau- und Lagerflächen, aber auch trockene Erde und Wüste.")
        if n is not None:
            st.subheader("Nachtlicht", anchor=False)
            ui.linien({"Helligkeit, erstes Jahr = 100": (100 * n / n.iloc[0], ui.GELB)}, "", 220, True, stellen=0)
            st.caption("Satellit VIIRS, rund 500 m genau. LED-Umrüstung kann Orte dunkler erscheinen lassen.")
    with rechts:
        if g is not None:
            st.subheader("Gebäude: Wohnen und Gewerbe", anchor=False)
            ui.linien({"Wohnen": (g["wohnen_km2"], ui.BLAU), "Gewerbe und Industrie": (g["gewerbe_km2"], ui.ORANGE)}, " km²", 260, True, stellen=2)
            st.caption("EU-Daten (GHSL), Grundfläche der Gebäude ohne Straßen. 2020 ist von der EU hochgerechnet. Neuere Jahre gibt es nicht getrennt nach Wohnen und Gewerbe.")
            st.subheader("Einwohner im Ausschnitt", anchor=False)
            ui.linien({"Einwohner": (g["einwohner"], ui.TUERKIS)}, "", 220, True, stellen=0)
            st.caption("EU-Schätzung (GHSL) aus Volkszählungen, auf Gebäude verteilt.")


def weitere(b: dict) -> None:
    r, w, t = b.get("radar"), b.get("waerme"), b.get("wetter")
    a, c, d = st.columns(3, gap="large")
    with a:
        if r is not None and len(r):
            st.subheader("Radar", anchor=False)
            ui.linien({"Starke Rückstreuung": (r["stark_km2"], ui.BLAU)}, " km²", 220, True, stellen=2)
            st.caption("Sentinel-1, 20 m. Fläche, die das Radar stark zurückwirft: Gebäude, Metall, Schiffe, Container. Unabhängig von Wolken und Licht, immer dieselbe Umlaufbahn.")
    with c:
        if w is not None and len(w):
            st.subheader("Wärme", anchor=False)
            ui.linien({"Heißeste 5 % über der Mitte": (w["abstand_grad"], ui.ORANGE)}, " °C", 220, True, stellen=1)
            st.caption("Landsat, Sommer, vormittags. Wie viel wärmer die heißesten Stellen sind als der Ort im Mittel. Meist Sonne auf Dächern und Asphalt, nur selten Abwärme.")
    with d:
        if t is not None and len(t):
            st.subheader("Wetter", anchor=False)
            ui.linien({"Regen pro Jahr": (t["regen"][t.index >= 2000], ui.TUERKIS)}, " mm", 220, stellen=0)
            st.caption("NASA POWER, rund 50 km genau. Trockene Jahre lassen Felder wie offenen Boden aussehen, das hilft beim Einordnen von Sprüngen.")


def verlaesslichkeit(m: dict, b: dict) -> None:
    def ob(v):
        return "deutlich" if v["deutlich"] else "im üblichen Schwanken"
    st.dataframe(pd.DataFrame([{"Messwert": v["name"], "Pro Jahr": ui.zahl(v["prozent"], " Punkte" if v.get("punkte") else " %", 1), "Zeitraum": v["zeit"],
                                "Signal": ob(v) if k in ("bebaut", "offen", "licht", "radar") else "amtlich" if k.endswith(("_region", "_land")) else "geschätzt", "Quelle": v["quelle"]} for k, v in m.items()]),
                 hide_index=True, width="stretch")
    with st.expander("Wie verlässlich ist das?"):
        l = modell.guete().get("landbedeckung", {}).get("sentinel2")
        if l:
            st.markdown(f"**Bebaute Fläche:** An unbekannten Orten stimmten {l['bebaut_praezision'] * 100:.0f} % der als bebaut gemeldeten Fläche, {l['bebaut_gefunden'] * 100:.0f} % der echten wurden gefunden. "
                        f"Offener Boden ist deutlich unsicherer (Trefferwert {l['f1']['Offener Boden'] * 100:.0f} von 100).")
        st.markdown("**Signal:** „Deutlich“ heißt, die Änderung ist mindestens dreimal so groß wie das typische Schwanken der einzelnen Jahre um die Trendlinie.")
        f = b["flaechen"]
        if f is not None and len(f):
            st.markdown(f"**Bilder:** {len(f)} Jahre, {f.attrs.get('sichtbar', 0) * 100:.0f} % der Fläche in allen Jahren wolkenfrei. Aufnahmen: " + ", ".join(pd.to_datetime(f["tag"]).dt.strftime("%d.%m.%Y")) + ".")
        st.markdown("**Amtliche Zahlen** gelten für das ganze Land oder die ganze Region, nicht für den Bildausschnitt.")


def karten(ort: dict) -> None:
    da = [(j, k) for j in range(entwicklung.AB, pd.Timestamp.now().year + 1) if (k := entwicklung.klassenkarte(ort, j, True)) is not None]
    if len(da) < 2:
        return
    farben = np.zeros((256, 3), np.uint8)
    for i, n in enumerate(modell.NAMEN):
        farben[i] = veraenderung.LANDFARBEN[n]
    for spalte, (jahr, (karte, tag)) in zip(st.columns(2, gap="large"), (da[0], da[-1])):
        spalte.image(farben[karte], caption=f"Landbedeckung {jahr} (Aufnahme {pd.Timestamp(tag):%d.%m.%Y})", width="stretch")
    namen = {"wald": "Wald", "gras": "Gras und Busch", "acker": "Acker", "bebaut": "Bebaut", "offen": "Offener Boden", "wasser": "Wasser"}
    st.markdown('<div class="a-kopf">' + "".join(f'<span><span style="color:rgb{veraenderung.LANDFARBEN[k]}">■</span> {n}</span>' for k, n in namen.items()) + "</div>", unsafe_allow_html=True)


def zeige_hypothese(h: dict) -> None:
    with st.container(border=True):
        st.markdown(f'<div class="a-kopf"><span>Hypothese</span><span>Sicherheit: {h["sicherheit"]}</span></div><div class="a-aussage">{escape(h["titel"])}</div>'
                    f'<div class="a-text">{escape(h["text"])}</div>', unsafe_allow_html=True)

        def liste(werte):
            return "\n".join(f"- {v['name']}: {ui.zahl(v['prozent'], ' Punkte' if v.get('punkte') else ' %', 1)} pro Jahr ({v['zeit']}, {v['quelle']})" for v in werte)
        st.markdown("**Messwerte dahinter**\n" + liste(h["belege"]))
        if h["dagegen"]:
            st.markdown("**Spricht dagegen**\n" + liste(h["dagegen"]))
        r = h["rueckblick"]
        if r:
            def satz(wofuer, w):
                return f"{wofuer}: {w['treffer'] * 100:.0f} % richtig (± {w['unsicherheit'] * 100:.0f}), also **{deutung.urteil(w)}**"
            st.markdown("**Hat die Regel früher gestimmt?**\n- " + satz("Hauspreise 2018 bis 2025", r["preis"]) + "\n- " + satz("Mieten 2021 bis 2024", r["miete"]))
            st.caption(f"Geprüft an {r['preis']['faelle']} US-Landkreisen mit diesem Muster, jeweils gegen den eigenen Bundesstaat. Raten ergibt 50 %. Außerhalb der USA ist die Regel nicht geprüft.")
        else:
            st.caption("Diese Regel ist noch nicht rückwirkend geprüft.")


ui.kopf("Entwicklung", "Was sich an einem Ort messbar verändert hat und was das bedeuten könnte.")
alle = orte()
name = st.selectbox("Ort", list(alle), label_visibility="collapsed")
ort = alle[name]
st.caption(f"{ART.get(ort['art'], watchlist.lade_regeln().get(ort['art'], {}).get('name', ort['art']))}, Ausschnitt {2 * ort['umkreis_km']:.0f} x {2 * ort['umkreis_km']:.0f} km. "
           f"[In Google Maps öffnen](https://www.google.com/maps/@{ort['lat']},{ort['lon']},13z/data=!3m1!1e3)")
stand = gespeichert(ort)
if stand < 4:
    st.info("Dieser Ort ist noch nicht berechnet. Das lädt rund zehn Satellitenbilder und dauert etwa fünf Minuten.")
    if st.button("Jetzt berechnen", type="primary"):
        with st.spinner("Lade Bilder und Daten. Du kannst die Seite offen lassen."):
            entwicklung.bericht(ort)
        st.rerun()
    st.stop()
with st.spinner("Lade Messreihen"):
    b = laden(ort, stand)
if b["fehlt"]:
    st.warning("Gerade nicht abrufbar: " + ", ".join({"flaechen": "eigene Messung", "gebaeude": "Gebäudedaten der EU", "nachtlicht": "Nachtlicht", "amtlich": "amtliche Zahlen", "radar": "Radar", "waerme": "Wärme", "wetter": "Wetter"}[k] for k in b["fehlt"]))
m = deutung.messwerte(b)

st.header("Gemessen", anchor=False)
zeitreihen(b)
weitere(b)
verlaesslichkeit(m, b)
karten(ort)

st.header("Gedeutet", anchor=False)
st.caption("Ab hier sind es Vermutungen nach festen Regeln, keine Messwerte. Andere Ursachen sind immer möglich. Keine Anlageberatung.")
liste = deutung.hypothesen(m)
if not liste:
    st.info("Die Messwerte zeigen kein klares Muster. Dann gibt es hier bewusst keine Deutung.")
for h in liste:
    zeige_hypothese(h)

if b["amtlich"]:
    st.header("Amtliche Zahlen im Verlauf", anchor=False)
    wahl = st.selectbox("Reihe", list(b["amtlich"]), format_func=lambda k: f"{b['amtlich'][k]['name']} ({b['amtlich'][k]['gebiet']})")
    a = b["amtlich"][wahl]
    ui.linien({a["name"]: (a["reihe"][a["reihe"].index >= 2000], ui.BLAU)}, a["einheit"], 260, stellen=0 if a["reihe"].iloc[-1] > 1000 else 1)
    st.caption(f"Quelle: {a['quelle']}.")
