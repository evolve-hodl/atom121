"""Watchlist: alle Orte, getrennt in Kurzfristig und Langzeit."""
import pandas as pd
import streamlit as st

from atom import cache, lauf, ui, watchlist
from atom.analyse import fakten

REGELN, ORTE = watchlist.lade_regeln(), watchlist.lade_orte()


def alle(funktion, titel: str) -> None:
    balken = st.progress(0.0, text=titel)
    for i, ort in enumerate(ORTE):
        funktion(ort, fortschritt=lambda f, g, w, i=i, ort=ort: balken.progress((i + f / g) / len(ORTE), text=f"{ort['name']}: {w}"))
    balken.empty()


a, b, c = st.columns([4, 1, 1], vertical_alignment="bottom")
with a:
    ui.kopf("Watchlist", "Gemessene Fläche aus Satellitenbildern, erkannt vom eigenen Landbedeckungs-Modell.")
if b.button("Monate laden", type="primary", width="stretch", help="Sentinel-2, ein Bild pro Monat"):
    alle(lauf.kurzfristig, "Kurzfristig")
if c.button("Jahre laden", width="stretch", help="Landsat seit 2000. Beim ersten Mal 2 bis 5 Minuten pro Ort"):
    alle(lauf.langzeit, "Langzeit")

st.header("Kurzfristig: letzte 12 Monate", anchor=False)
zeilen = []
for ort in ORTE:
    e = cache.json_laden("kurzfristig", cache.schluessel(ort["name"]))
    if not e:
        zeilen.append({"Ort": ort["name"], "Bewertung": "noch nicht geladen"})
        continue
    rausch, v = e.get("schwankung_km2"), e.get("vergleich_12m")
    d = v["bebaut_km2"] if v else None
    if d is None:
        urteil = "kein Vorjahresbild"
    elif not rausch:
        urteil = "zu wenige Bilder"
    elif abs(d) <= 3 * rausch:
        urteil = "innerhalb der Messschwankung"
    elif not v.get("einig"):
        urteil = "Monate widersprechen sich"
    else:
        urteil = "deutlicher Anstieg" if d > 0 else "deutlicher Rückgang"
    zeilen.append({
        "Ort": ort["name"], "Bewertung": urteil, "Änderung zum Vorjahr (km²)": d,
        "Änderung 3 Monate (km²)": (e.get("vergleich_3m") or {}).get("bebaut_km2"),
        "Änderung 1 Monat (km²)": (e.get("vergleich_1m") or {}).get("bebaut_km2"),
        "Messschwankung ± (km²)": rausch, "Bebaut jetzt (km²)": e["bebaut_km2"], "Letztes Bild": e["letztes_bild"],
    })
ui.tabelle(pd.DataFrame(zeilen))
st.caption("Bewertet wird nur der Vergleich zum Vorjahr: die letzten drei Monate jeweils gegen denselben Monat im Vorjahr, davon der Median. "
           "„Deutlich“ heißt mehr als das Dreifache der üblichen Monatsschwankung, und alle Monate zeigen in dieselbe Richtung. Änderungen über 1 und 3 Monate enthalten Jahreszeit und Sonnenstand.")

st.header(f"Langzeit: seit {lauf.LANGZEIT_AB}", anchor=False)
zeilen = []
for ort in ORTE:
    e = cache.json_laden("langzeit", cache.schluessel(ort["name"], lauf.LANGZEIT_SENSOR))
    if not e or not any(r["Klasse"] == fakten.KLASSEN["bebaut"] for r in e["fakten"]):  # fehlt oder stammt vom alten Verfahren
        zeilen.append({"Ort": ort["name"], "Zeitraum": "bitte „Jahre laden“"})
        continue
    f = {r["Klasse"]: r for r in e["fakten"]}
    g = f[fakten.KLASSEN["bebaut"]]
    zeilen.append({
        "Ort": ort["name"], "Zeitraum": f"{e['von']} bis {e['bis']}", "Bebaut Anfang (km²)": g.get("Anfang (km²)"),
        "Bebaut Ende (km²)": g.get("Ende (km²)"), "Änderung (km²)": g["Änderung (km²)"], "Änderung (%)": g["Änderung (%)"],
        "Größter Sprung": str(g["größter Sprung"]), "Hinweis": "nicht aussagekräftig, fast alles offener Boden" if e.get("gesaettigt") else "",
    })
ui.tabelle(pd.DataFrame(zeilen))
st.caption("Anfang und Ende sind der Median der ersten und letzten drei Bilder. Ohne Prozentwert war die Ausgangsfläche zu klein für einen sinnvollen Vergleich.")
