"""Startseite: die Karte und daneben die Auswertung zu dem, was man anklickt."""
import datetime as dt
import re
from html import escape

import pandas as pd
import requests
import streamlit as st

from atom import karte as karten_baustein
from atom import ackerlauf, cache, laden, lauf, modell, punkt, ui, watchlist
from atom.analyse import fakten, veraenderung
from atom.quellen import geodaten, portwatch, satellit

S = st.session_state
START = {"mitte": [25, 22], "zoom": 1.15, "ebenen": ["orte", "meerengen", "routen", "acker"], "metrik": "import", "hintergrund": "satellit"}
S.setdefault("fokus", {"art": "welt"})
S.setdefault("kamera", {**START, "nr": 0})

REGELN, ORTE = watchlist.lade_regeln(), watchlist.lade_orte()
welt = laden.welt()
bis = (welt["datenstand"] if welt["datenstand"] is not None else pd.Timestamp.now() - pd.Timedelta(days=5)).date()
info = laden.ebenen(bis)
MEERENGEN, HAEFEN, LAENDER, ACKER = (geodaten.lesen(n) for n in ("meerengen", "haefen", "laender", "acker"))


def fliegen(**ziel) -> None:
    S["kamera"] = {**ziel, "nr": S["kamera"]["nr"] + 1}


def fokus(neu: dict, **ziel) -> None:
    S["fokus"] = neu
    S.pop("ergebnis", None)
    S.pop("bildart", None)
    if ziel:
        fliegen(**ziel)


def zoom_fuer(radius_km: float) -> float:
    return {1: 14.2, 2: 13.2, 3: 12.6, 4: 12.2, 5: 11.9}.get(round(radius_km), 11)


def zum_ort(name: str) -> None:
    o = next((o for o in ORTE if o["name"] == name), None)
    if o:
        fokus({"art": "ort", "id": name}, mitte=[o["lon"], o["lat"]], zoom=zoom_fuer(o["radius_km"]), ebenen=["orte", "namen"], hintergrund="satellit")


def geklickt() -> None:
    a = S["weltkarte"].auswahl
    if not a:
        return
    if a["art"] == "ort":
        zum_ort(a["id"])
    elif a["art"] == "meerenge" and a["id"] in MEERENGEN:
        m = MEERENGEN[a["id"]]
        fokus(a, mitte=[m["lon"], m["lat"]], zoom=5)
    else:
        fokus(a)


def suchen() -> None:
    text = S["suche"].strip()
    if not text:
        return
    S.pop("suchfehler", None)
    k = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*[,;\s]\s*(-?\d+(?:\.\d+)?)", text)
    if k and abs(float(k[1])) <= 85 and abs(float(k[2])) <= 180:
        lat, lon, name = float(k[1]), float(k[2]), ""
    else:
        try:
            r = requests.get("https://nominatim.openstreetmap.org/search", params={"q": text, "format": "json", "limit": 1, "accept-language": "de"},
                             headers={"User-Agent": "geo-private-tool/0.4"}, timeout=15)
            r.raise_for_status()
            treffer = r.json()
        except (requests.RequestException, ValueError):
            S["suchfehler"] = "Die Ortssuche antwortet gerade nicht. Koordinaten wie „51.95, 4.0“ gehen trotzdem."
            return
        if not treffer:
            S["suchfehler"] = f"„{text}“ nicht gefunden. Versuche es genauer oder mit Koordinaten."
            return
        lat, lon, name = float(treffer[0]["lat"]), float(treffer[0]["lon"]), treffer[0]["display_name"].split(",")[0]
    fokus({"art": "punkt", "lon": round(lon, 5), "lat": round(lat, 5), "name": name}, mitte=[lon, lat], zoom=12.5, ebenen=["orte", "namen"], hintergrund="satellit")


# =============================== Auswertung rechts ===============================

def zurueck() -> None:
    st.button("Zur Weltübersicht", on_click=fokus, args=({"art": "welt"},), kwargs=START, icon=":material/public:")


def kennzahl(wert: str, text: str) -> None:
    st.markdown(f'<div class="a-zahl">{escape(wert)}</div><div class="a-text">{escape(text)}</div>', unsafe_allow_html=True)


def feld_welt() -> None:
    st.markdown('<div class="a-aussage">Klick auf die Karte und sieh, was sich dort verändert hat.</div>', unsafe_allow_html=True)
    st.markdown("Jeder Punkt der Welt geht, am besten nah herangezoomt. Meerengen, Häfen und Länder zeigen ihre Schiffsdaten. "
                "Mit „Vorher/Nachher“ unten auf der Karte vergleichst du Luftbilder ab 2014.")
    st.subheader("Meine Orte", anchor=False)
    for o in ORTE:
        e = cache.json_laden("langzeit", cache.schluessel(o["name"], lauf.LANGZEIT_SENSOR)) or {}
        g = next((r for r in e.get("fakten", []) if r["Klasse"] == fakten.KLASSEN["bebaut"]), None) if e.get("modell") else None
        zeile = f"Bebaut seit {e['von']}: {ui.zahl(g['Änderung (km²)'], ' km²', 1)}" if g else REGELN.get(o["kategorie"], {}).get("name", "")
        st.button(f"**{o['name']}**  \n{zeile}", key=f"t_{o['name']}", width="stretch", on_click=zum_ort, args=(o["name"],))
    st.caption(f"Schiffsdaten bis {bis:%d.%m.%Y}.")


@st.cache_data(show_spinner="Lade Verlauf", ttl=6 * 3600)
def verlauf(portid: str) -> pd.Series:
    return portwatch.meerenge(portid)["n_total"].rolling(28).mean().dropna()


def feld_meerenge(kennung: str) -> None:
    m = MEERENGEN[kennung]
    st.subheader(m["name"], anchor=False)
    kennzahl(ui.zahl(m["aenderung"], " %", 0), f"{ui.zahl(m['jetzt'], '', 0, False)} Schiffe pro Tag, {ui.zahl(m['vorher'], '', 0, False)} waren es im Schnitt 2023")
    try:
        s = verlauf(kennung)
        st.caption("Schiffe pro Tag, 28-Tage-Schnitt")
        ui.linien({"Schiffe pro Tag": (s, ui.BLAU)}, hoehe=220, stellen=0)
    except Exception as e:
        print(f"[karte] Verlauf {kennung}: {e!r}")
        st.info("Der Verlauf ist gerade nicht abrufbar.")
    if kennung == "chokepoint6":
        st.warning("Viele Tanker fahren hier mit abgeschaltetem Signal. Der Rückgang ist echt, aber kleiner als die Zahl.")


def feld_hafen(kennung: str) -> None:
    h = HAEFEN[kennung]
    st.subheader(h["name"], anchor=False)
    st.caption(h["land"])
    kennzahl(ui.zahl(h["aenderung"], " %", 0), f"{h['jetzt']} Schiffe in 28 Tagen, {h['vorher']} im Vorjahr")
    st.caption("Einzelne Häfen schwanken stark. Ab etwa 10 % lohnt ein genauerer Blick.")
    st.button("Hafen aus der Nähe ansehen und auswerten", type="primary", width="stretch", on_click=fokus,
              args=({"art": "punkt", "lon": h["lon"], "lat": h["lat"], "name": h["name"]},),
              kwargs=dict(mitte=[h["lon"], h["lat"]], zoom=12.5, ebenen=["orte", "namen"], hintergrund="satellit"))


def feld_land(kennung: str) -> None:
    l = LAENDER[kennung]
    st.subheader(l["name"], anchor=False)
    zeilen = [{"Seehandel": n, "Änderung (%)": l.get(m), "Tonnen pro Tag": l.get(f"{m}_t")} for m, n in geodaten.METRIKEN.items() if l.get(f"{m}_t") is not None]
    if not zeilen:
        st.info("Für dieses Land gibt es keine Schiffsdaten.")
        return
    st.dataframe(pd.DataFrame(zeilen), hide_index=True, width="stretch", column_config={
        "Änderung (%)": st.column_config.NumberColumn(format="%+.1f"), "Tonnen pro Tag": st.column_config.NumberColumn(format="localized")})
    st.caption("Letzte 28 Tage gegen Vorjahr, geschätzt aus dem Tiefgang der Schiffe. Ohne Prozentwert ist die Menge zu klein.")
    if any(abs(z["Änderung (%)"] or 0) > geodaten.UNSICHER for z in zeilen):
        st.warning("Sehr große Sprünge können auch an lückenhaften Schiffssignalen liegen.")


@st.cache_data(show_spinner="Lade Verlauf", ttl=6 * 3600)
def acker_verlauf(name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    return ackerlauf.saison_vergleich(next(r for r in ackerlauf.regionen_liste() if r["name"] == name))


def rang_text(r) -> str:
    if r is None or pd.isna(r):
        return "keine Daten"
    n = round(r / 100 * ackerlauf.VERGLEICHSJAHRE)
    return f"höher als in {n} der {ackerlauf.VERGLEICHSJAHRE} Vorjahre"


def feld_acker(name: str) -> None:
    m = ACKER[name]
    st.subheader(m["name"], anchor=False)
    if not m["saison"]:
        st.caption("Gerade außerhalb der Saison. Der Pflanzenzustand sagt jetzt wenig über die nächste Ernte.")
    kennzahl(ui.zahl(m["vhi"], "", 0, False), f"Pflanzenzustand von 100 ({m['woche']}), üblich sind {ui.zahl(m['vhi_mittel'], '', 0, False)}. Das ist {rang_text(m['vhi_rang'])}.")
    st.markdown(f"**Regen, letzte 90 Tage:** {m['regen']:.0f} mm, {ui.zahl(m['regen_prozent'], ' %', 0)} zum Üblichen, {rang_text(m['regen_rang'])}\n\n"
                f"**Bodenfeuchte, letzte 90 Tage:** {rang_text(m['boden_rang'])}")
    try:
        p, w = acker_verlauf(name)
        st.caption("Pflanzenzustand, letzte 12 Monate")
        ui.linien({"Letzte 12 Monate": (p["jetzt"], ui.BLAU), "Schnitt der 20 Jahre davor": (p["mittel"], "#8b8b86")}, hoehe=210, stellen=0)
        st.caption("Regen aufsummiert seit 12 Monaten, in mm")
        ui.linien({"Letzte 12 Monate": (w["jetzt"], ui.BLAU), "Schnitt der 20 Jahre davor": (w["mittel"], "#8b8b86")}, hoehe=210, stellen=0)
    except Exception as e:
        print(f"[karte] Acker {name}: {e!r}")
        st.info("Der Verlauf ist gerade nicht abrufbar.")
    st.caption("Quellen: NOAA Vegetation Health (Provinz, nur Anbaufläche dieser Frucht) und NASA POWER (ein Punkt im Anbaugebiet, rund 50 km genau). "
               "Der Pflanzenzustand mischt Grünheit und Temperatur. Er misst Stress, nicht den Ertrag.")


def verlaesslichkeit(e: dict) -> None:
    """Wie sicher ist das Ergebnis? Gemessene Werte, keine Schätzung."""
    def tage(l):
        return ", ".join(f"{dt.date.fromisoformat(t):%d.%m.%Y}" for t in l)
    g = modell.guete()
    st.caption(f"Bilder vorher: {tage(e['von'])}. Nachher: {tage(e['bis'])}. {e['aufloesung']} m pro Pixel, {e['sichtbar']:.0f} % der Fläche wolkenfrei.")
    with st.expander("Wie verlässlich ist das?"):
        l = g.get("landbedeckung", {}).get(e["sensor"])
        if e["modell"] and l:
            st.markdown(f"**Landbedeckung:** An unbekannten Orten waren {l['richtig'] * 100:.0f} % der Pixel richtig ({l['pruefung']}). "
                        f"Bei Bebauung stimmten {l['bebaut_praezision'] * 100:.0f} % der gemeldeten Fläche, {l['bebaut_gefunden'] * 100:.0f} % wurden gefunden. "
                        "Gras, Acker und offener Boden werden am ehesten verwechselt.")
        elif not e["modell"]:
            st.markdown("**Landbedeckung:** Für diesen Satelliten gilt noch die alte Farbregel. Sie verwechselt Bebauung oft mit offenem Boden.")
        if e["neubau_modell"]:
            t = g["neubau"]["test"]
            st.markdown(f"**Neubau:** In 9 unbekannten Städten waren {t['richtig_gemeldet'] * 100:.0f} % der gemeldeten Neubaufläche richtig, {t['gefunden'] * 100:.0f} % der echten wurden gefunden. "
                        "Sieh die roten Flächen als Hinweis und prüfe sie mit dem Vorher/Nachher-Schieber.")
        elif e["modell"]:
            st.markdown("**Neubau:** aus dem Vergleich der Landbedeckung berechnet, nicht eigens gemessen. Mit dem Vorher/Nachher-Schieber prüfen.")


def feld_flaeche(ort: dict, gespeichert: bool) -> None:
    """Auswertung eines Ortes: zwei Satellitenbilder vergleichen und auf die Karte legen."""
    st.subheader(ort["name"], anchor=False)
    st.caption(f"{ort['lat']:.4f}, {ort['lon']:.4f}" + (f". {ort['notiz']}" if ort["notiz"] else ""))
    zeit = st.segmented_control("Zeitraum", ["Langfristig", "Letztes Jahr"], default="Langfristig", key="zeit") or "Langfristig"
    if zeit == "Langfristig":
        moeglich = satellit.verfuegbare_jahre("landsat", 1985)
        a, b = st.columns(2)
        von = a.selectbox("Von", moeglich[:-1], index=moeglich.index(2000))
        nach = [j for j in moeglich if j > von]
        ende = b.selectbox("Bis", nach, index=len(nach) - 1)
    if not gespeichert:
        ort["radius_km"] = float(st.selectbox("Ausschnitt", [1, 2, 3, 5], index=1, format_func=lambda r: f"{2 * r} x {2 * r} km"))
    schluessel = (ort["lat"], ort["lon"], ort["radius_km"], ort["boden"], zeit, *((von, ende) if zeit == "Langfristig" else ()))
    if st.button("Veränderung berechnen", type="primary", width="stretch"):
        with st.spinner("Lade bis zu sechs Satellitenbilder. Bei neuen Orten dauert das ein bis zwei Minuten."):
            try:
                # Ab 2017 gibt es Sentinel-2: dreimal so scharf, und das Neubau-Modell funktioniert nur damit
                paar = punkt.jahre(ort, von, ende, "sentinel2" if von >= 2017 else "landsat") if zeit == "Langfristig" else punkt.letztes_jahr(ort)
                S["ergebnis"] = (schluessel, punkt.auswerten(ort, paar) if paar else None)
            except Exception as e:
                print(f"[karte] Auswertung: {e!r}")
                S.pop("ergebnis", None)
                st.error("Die Satellitenbilder sind gerade nicht abrufbar. Bitte noch einmal versuchen.")
    if "ergebnis" in S and S["ergebnis"][0] == schluessel:
        e = S["ergebnis"][1]
        if e is None:
            st.error("Für diesen Zeitraum gibt es kein brauchbares Bildpaar, meist wegen Wolken. Andere Jahre versuchen.")
        else:
            st.segmented_control("Auf der Karte zeigen", list(e["bilder"]), default="Veränderung", key="bildart")
            st.dataframe(pd.DataFrame([{"Fläche in km²": k, "Vorher": w["vorher"], "Nachher": w["nachher"], "Änderung": w["nachher"] - w["vorher"]} for k, w in e["flaechen"].items()]),
                         hide_index=True, width="stretch", column_config={"Vorher": st.column_config.NumberColumn(format="%.2f"), "Nachher": st.column_config.NumberColumn(format="%.2f"),
                                                                           "Änderung": st.column_config.NumberColumn(format="%+.2f")})
            verlaesslichkeit(e)
            grenzen = REGELN.get(ort.get("kategorie"), {}).get("grenzen")
            if grenzen:
                st.caption(f"Nicht messbar: {grenzen}")
    if not gespeichert:
        with st.expander("Als eigenen Ort speichern"), st.form("neu", border=False):
            name = st.text_input("Name", ort["name"] if ort["name"] != "Gewählter Punkt" else "")
            kategorie = st.selectbox("Art", list(REGELN), format_func=lambda k: REGELN[k]["name"])
            if st.form_submit_button("Ort speichern", type="primary"):
                if not name.strip():
                    st.error("Bitte einen Namen eingeben.")
                elif name.strip() in [o["name"] for o in ORTE]:
                    st.error("Diesen Namen gibt es schon.")
                else:
                    watchlist.speichere_orte(ORTE + [{**ort, "name": name.strip(), "kategorie": kategorie}])
                    S["fokus"] = {"art": "ort", "id": name.strip()}
                    st.rerun()


links, rechts = st.columns([2.55, 1], gap="small")
platz = links.container()
with rechts, st.container(key="feld"):
    f = S["fokus"]
    ort_daten = next((o for o in ORTE if f["art"] == "ort" and o["name"] == f["id"]), None)
    gueltig = {"ort": ort_daten, "meerenge": f.get("id") in MEERENGEN, "hafen": f.get("id") in HAEFEN, "land": f.get("id") in LAENDER, "acker": f.get("id") in ACKER, "punkt": True}
    st.text_input("Ort suchen", key="suche", on_change=suchen, placeholder="Ort suchen oder Koordinaten", label_visibility="collapsed", icon=":material/search:")
    if "suchfehler" in S:
        st.warning(S["suchfehler"])
    if info["fehler"] + welt["fehler"]:
        st.warning("Gerade nicht aktuell: " + ", ".join(info["fehler"] + welt["fehler"]))
    if f["art"] == "welt" or not gueltig.get(f["art"]):
        feld_welt()
    else:
        zurueck()
        if f["art"] == "meerenge":
            feld_meerenge(f["id"])
        elif f["art"] == "hafen":
            feld_hafen(f["id"])
        elif f["art"] == "land":
            feld_land(f["id"])
        elif f["art"] == "acker":
            feld_acker(f["id"])
        elif f["art"] == "ort":
            feld_flaeche(dict(ort_daten), True)
        else:
            feld_flaeche({"name": f.get("name") or "Gewählter Punkt", "lat": f["lat"], "lon": f["lon"], "radius_km": 2.0, "boden": "normal", "ticker": [], "notiz": ""}, False)

# =============================== Karte links ===============================
overlay = None
if f["art"] in ("ort", "punkt") and S.get("ergebnis") and S["ergebnis"][1]:
    e, art = S["ergebnis"][1], S.get("bildart") or "Veränderung"
    art = art if art in e["bilder"] else "Veränderung"
    overlay = {"url": e["bilder"][art], "ecken": e["ecken"], "farben": {
        "Veränderung": [("rgb({},{},{})".format(*veraenderung.FARBEN[k]), f"{n}: {ui.zahl(e['veraendert'][k], ' km²', 2, False)}") for k, n in veraenderung.FARBNAMEN.items()],
        "Landbedeckung": [("rgb({},{},{})".format(*veraenderung.LANDFARBEN[k]), n) for k, n in punkt.EINZELN.items()]}.get(art)}
stelle = {"punkt": f, "hafen": HAEFEN.get(f.get("id")), "acker": ACKER.get(f.get("id"))}.get(f["art"])
with platz:
    karten_baustein.karte({
        "version": info["version"], "ebenen": info.get("ebenen", []), "nasa": info.get("nasa", {}), "luftbilder": laden.luftbilder(), "metriken": geodaten.METRIKEN,
        "kamera": S["kamera"], "auswahl": f, "overlay": overlay, "gebiet": None,
        "punkt": [stelle["lon"], stelle["lat"]] if stelle else None,
        "belege": [],
        "meerengen": [m for m in MEERENGEN.values() if m["haupt"]], "orte": [{"name": o["name"], "lat": o["lat"], "lon": o["lon"]} for o in ORTE],
    }, "weltkarte", geklickt)
