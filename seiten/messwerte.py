"""Weltweite Messwerte: Seehandel, Meerengen, Meerestemperatur. Nur Zahlen, keine Deutung."""
import streamlit as st

from atom import laden, ui
from atom.analyse import welt
from atom.quellen import portwatch

e = laden.welt()
links, rechts = st.columns([5, 1], vertical_alignment="bottom")
with links:
    stand = f"Schiffsdaten bis {e['datenstand']:%d.%m.%Y}" if e["datenstand"] is not None else "Keine Schiffsdaten"
    ui.kopf("Handel und Klima", f"{stand}. 28-Tage-Schnitt, Vergleich zum Vorjahr.")
if rechts.button("Neu laden", width="stretch"):
    laden.welt.clear()
    st.rerun()
if e["fehler"]:
    st.warning("Gerade nicht verfügbar: " + ", ".join(e["fehler"]))

REIHEN = [("WLD", "import", "Seeimporte weltweit"), ("WLD", "import_container", "Container-Importe weltweit"), ("CHN", "import_dry_bulk", "Massengut-Importe China"),
          ("AUS", "export_dry_bulk", "Massengut-Exporte Australien"), ("BRA", "export_dry_bulk", "Massengut-Exporte Brasilien"), ("WLD", "export_tanker", "Öl- und Gasexporte weltweit")]
reihen = [(n, welt.vorjahr(e["land"][i][s])) for i, s, n in REIHEN if i in e["land"]]

st.header("Seehandel in Tonnen", anchor=False)
for start in range(0, len(reihen), 3):
    for spalte, (name, y) in zip(st.columns(3), reihen[start:start + 3]):
        with spalte.container(border=True):
            st.metric(name, ui.zahl(float(y.iloc[-1]), " %"), help="Geschätzt aus Schiffsgröße und Tiefgang (IMF PortWatch)")
            st.caption(f"zum Vorjahr, {welt.einordnung(y)}")
            ui.linien({name: (y, ui.BLAU)}, " %", 170, band=welt.band(y))
st.caption("Grauer Bereich: übliche Schwankung der Reihe.")

if e["enge"]:
    st.header("Schiffe durch Meerengen", anchor=False)
    kennung = st.selectbox("Meerenge", list(e["enge"]), format_func=portwatch.MEERENGEN.get, label_visibility="collapsed")
    s = e["enge"][kennung]["n_total"].rolling(28).mean().dropna()
    normal = float(e["enge"][kennung]["n_total"]["2023-01":"2023-10"].mean())
    st.markdown(f"**{ui.zahl(float(s.iloc[-1]), '', 0, False)} Schiffe pro Tag**, im Schnitt Januar bis Oktober 2023 waren es {ui.zahl(normal, '', 0, False)}.")
    ui.linien({"Schiffe pro Tag": (s, ui.BLAU)}, hoehe=260, stellen=0)
    st.caption("Gezählt werden nur Schiffe mit eingeschaltetem Signal. In Krisengebieten wie Hormus fahren viele ohne, der Rückgang ist dort kleiner als die Zahl.")

if not e["regionen"].empty:
    st.header("Regionen", anchor=False)
    r = e["regionen"]
    sauber = r[(r["Hinweis"] == "") & (r["Region"] != "Welt")].sort_values("Importe (%)", ascending=False)
    st.caption("Seeimporte, Änderung zum Vorjahr. Regionen mit unplausibel großen Sprüngen stehen nur in der Tabelle.")
    if not sauber.empty:
        ui.balken(list(sauber["Region"]), list(sauber["Importe (%)"]))
    with st.expander("Alle Regionen als Tabelle"):
        ui.tabelle(r)

if e["oni"] is not None:
    st.header("Meerestemperatur im Pazifik", anchor=False)
    o = e["oni"]
    st.markdown(f"**{ui.zahl(float(o.iloc[-1]), ' °C', 2)}** gegenüber dem Üblichen (Mittel um {o.index[-1]:%m/%Y}). Ab 0,5 °C spricht die US-Wetterbehörde NOAA von El Niño, ab -0,5 °C von La Niña.")
    ui.linien({"Abweichung": (o["2000":], ui.BLAU)}, " °C", 240)
