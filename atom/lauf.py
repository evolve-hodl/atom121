"""Berechnung pro Ort und Speichern der Ergebnisse für die Watchlist.

Wird von der Oberfläche (app.py) und vom Kommandozeilen-Skript (aktualisieren.py) genutzt.
"""
from __future__ import annotations

import datetime as dt

from atom import cache, modell, watchlist
from atom.analyse import fakten, kurzfristig as kurz, veraenderung

LANGZEIT_SENSOR = "landsat"
LANGZEIT_AB = 2000


def flaeche(ort: dict) -> float:
    return veraenderung.flaeche_km2(ort["radius_km"])


def standard_jahre(schritt: int = 2) -> list[int]:
    heute = dt.date.today().year
    jahre = list(range(LANGZEIT_AB, heute + 1, schritt))
    if jahre[-1] != heute:
        jahre.append(heute)
    return jahre


def langzeit(ort: dict, jahre: list[int] | None = None, sensor: str = LANGZEIT_SENSOR, fortschritt=None) -> dict:
    bilder = veraenderung.lade_jahre(ort, jahre or standard_jahre(), sensor, ort["radius_km"], fortschritt)
    df = veraenderung.zeitreihe(bilder, boden=ort.get("boden", "normal"))
    tab = fakten.langzeit(df, flaeche(ort))
    if not tab.empty and sensor == LANGZEIT_SENSOR:
        cache.json_speichern("langzeit", cache.schluessel(ort["name"], sensor), {
            "stand": dt.datetime.now().isoformat(timespec="minutes"),
            "modell": modell.vorhanden(sensor), "von": int(df.index.min()), "bis": int(df.index.max()), "bilder": len(df),
            "gesaettigt": bool(df["bebaut_anteil"].iloc[:3].median() > fakten.SAETTIGUNG),
            "fakten": tab.astype(object).where(tab.notna(), None).to_dict("records"),
        })
    return {"bilder": bilder, "df": df, "fakten": tab}


def kurzfristig(ort: dict, anzahl: int = 12, fortschritt=None) -> dict:
    # +4 Monate, damit die letzten 3 Monate jeweils einen Vorjahresmonat haben (auch wenn der laufende noch fehlt)
    bilder = kurz.lade_monate(ort, kurz.monate(anzahl + 4), fortschritt)
    km2, boden = flaeche(ort), ort.get("boden", "normal")
    df = kurz.monatsreihe(bilder, km2, boden)
    kennzahl = watchlist.lade_regeln().get(ort["kategorie"], {}).get("kennzahl", "bebaut_anteil")
    klasse = kennzahl.removesuffix("_anteil") if kennzahl.removesuffix("_anteil") in kurz.KLASSEN else "bebaut"
    ev = kurz.ereignisse(df, bilder, km2, boden, klasse)
    verglichen = {n: kurz.vergleich(df, bilder, n, km2, boden) for n in (1, 3)}
    verglichen[12] = kurz.vorjahresvergleich(df, bilder, km2, boden)
    if not df.empty:
        cache.json_speichern("kurzfristig", cache.schluessel(ort["name"]), {
            "stand": dt.datetime.now().isoformat(timespec="minutes"),
            "letztes_bild": df["datum"].iloc[-1], "bilder": len(df),
            "bebaut_km2": float(df["bebaut_km2"].iloc[-1]), "schwankung_km2": kurz.schwankung_km2(ev),
            **{f"vergleich_{n}m": v for n, v in verglichen.items()},
            "ereignisse": [{"monat": m, "bis": r["bis"], "klasse": klasse, "km2": float(r[f"{klasse}_km2"])}
                           for m, r in ev[ev["ereignis"]].iterrows()] if not ev.empty else [],
        })
    return {"bilder": bilder, "df": df, "ereignisse": ev, "vergleiche": verglichen}
