"""Kurzfristige Ereignisse: Sentinel-2 Monat für Monat.

Sentinel-2 macht etwa alle 5 Tage ein Bild. Pro Monat wird das klarste genommen.
Dann wird jeder Monat mit dem vorherigen verglichen. Ein Monat gilt als Ereignis,
wenn sich die Hauptkennzahl deutlich stärker ändert als üblich.

VEREINFACHUNG: Vegetation schwankt mit den Jahreszeiten. Deshalb werden Ereignisse
nur für die Hauptkennzahl der Kategorie markiert (meist bebaute Fläche).
Der laufende Monat wird nicht dauerhaft gespeichert, weil noch neue Bilder kommen können.
"""
from __future__ import annotations

import calendar
import datetime as dt
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from atom import cache, modell
from atom.quellen import satellit

SENSOR = "sentinel2"
KLASSEN = ("bebaut", "offen", "vegetation", "wasser")
MIN_GUELTIG = 60.0          # Prozent gültige Pixel, sonst Monat auslassen
MIN_EREIGNIS_PP = 1.0       # Mindeständerung in Prozentpunkten für ein Ereignis
FAKTOR_EREIGNIS = 3.0       # ... und mindestens das 3-fache der üblichen Monatsänderung


def monate(anzahl: int = 12, heute: dt.date | None = None) -> list[str]:
    """Letzte `anzahl` Monate inkl. laufendem, z. B. ["2025-12", ..., "2026-12"]."""
    heute = heute or dt.date.today()
    j, m = heute.year, heute.month
    liste = []
    for _ in range(anzahl):
        liste.append(f"{j}-{m:02d}")
        j, m = (j, m - 1) if m > 1 else (j - 1, 12)
    return liste[::-1]


def _zeitraum(monat: str) -> str:
    j, m = map(int, monat.split("-"))
    return f"{j}-{m:02d}-01/{j}-{m:02d}-{calendar.monthrange(j, m)[1]}"


def bild_monat(ort: dict, monat: str) -> dict | None:
    key = cache.schluessel(SENSOR, round(ort["lat"], 4), round(ort["lon"], 4), ort["radius_km"], "M" + monat)
    laufend = monat == dt.date.today().strftime("%Y-%m")
    if not laufend:
        gespeichert = cache.bild_laden(key)
        if gespeichert is not None:
            return None if gespeichert.get("leer") else cache.bild_auffrischen(key, gespeichert, ort["lat"], ort["lon"])
    bild = satellit.lade_bild(ort["lat"], ort["lon"], None, ort["radius_km"], SENSOR,
                              zeit=_zeitraum(monat), max_wolken=40, min_gueltig=0.8)
    if not laufend:
        cache.bild_speichern(key, bild)
    return bild


def lade_monate(ort: dict, liste: list[str], fortschritt=None) -> dict[str, dict]:
    bilder = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        auftraege = {pool.submit(bild_monat, ort, m): m for m in liste}
        for i, auftrag in enumerate(auftraege, 1):
            monat = auftraege[auftrag]
            try:
                bild = auftrag.result()
            except Exception as fehler:
                print(f"[kurzfristig] {ort.get('name')} {monat}: {fehler}")
                bild = None
            if bild is not None:
                bilder[monat] = bild
            if fortschritt:
                fortschritt(i, len(liste), monat)
    return dict(sorted(bilder.items()))


def monatsreihe(bilder: dict[str, dict], flaeche_km2: float, boden: str = "normal") -> pd.DataFrame:
    zeilen = []
    for monat, bild in bilder.items():
        k = modell.kennzahlen(bild, boden)
        if k["gueltig_anteil"] < MIN_GUELTIG:
            continue
        zeile = {"monat": monat, "datum": bild["meta"]["datum"], **k}
        for name in KLASSEN:
            zeile[f"{name}_km2"] = k[f"{name}_anteil"] / 100 * flaeche_km2
        zeilen.append(zeile)
    return pd.DataFrame(zeilen).set_index("monat") if zeilen else pd.DataFrame()


def differenz(bilder: dict[str, dict], alt: str, neu: str, flaeche_km2: float, boden: str = "normal") -> dict:
    """Änderung in km² zwischen zwei Monaten, nur auf Pixeln, die in BEIDEN Bildern wolkenfrei sind.

    Sonst würde eine Wolke über dem Wasser die bebaute Fläche scheinbar wachsen lassen.
    """
    a, b = modell.klassen(bilder[alt], boden), modell.klassen(bilder[neu], boden)
    beide = a["gueltig"] & b["gueltig"]
    n = max(int(beide.sum()), 1)
    return {"von": bilder[alt]["meta"]["datum"], "bis": bilder[neu]["meta"]["datum"],
            **{f"{k}_km2": float((b[k] & beide).sum() - (a[k] & beide).sum()) / n * flaeche_km2
               for k in KLASSEN}}


def ereignisse(df: pd.DataFrame, bilder: dict[str, dict], flaeche_km2: float, boden: str = "normal",
               klasse: str = "bebaut") -> pd.DataFrame:
    """Änderung jedes Monats gegenüber dem vorherigen gültigen Monat, Ereignisse markiert."""
    if len(df) < 2:
        return pd.DataFrame()
    monate_da = list(df.index)
    out = pd.DataFrame([differenz(bilder, a, b, flaeche_km2, boden) for a, b in zip(monate_da, monate_da[1:])],
                       index=monate_da[1:])
    aend = out[f"{klasse}_km2"].abs()
    grenze = max(MIN_EREIGNIS_PP / 100 * flaeche_km2, FAKTOR_EREIGNIS * float(aend.median()) if len(aend) >= 3 else 0.0)
    out["ereignis"] = aend >= grenze
    out.attrs["grenze_km2"] = grenze
    return out


def _nr(monat: str) -> int:
    return int(monat[:4]) * 12 + int(monat[5:7]) - 1


def vergleich(df: pd.DataFrame, bilder: dict[str, dict], monate_zurueck: int, flaeche_km2: float,
              boden: str = "normal") -> dict | None:
    """Letzter Monat gegen den Monat vor `monate_zurueck` Monaten.

    Fehlt dieser Monat (Wolken), darf es bei 3 und 12 Monaten auch der Nachbarmonat sein.
    Die echten Bilddaten stehen in von/bis.
    """
    if len(df) < 2:
        return None
    letzter = df.index[-1]
    ziel, toleranz = _nr(letzter) - monate_zurueck, 0 if monate_zurueck == 1 else 1
    kandidaten = [(abs(_nr(i) - ziel), i) for i in df.index[:-1] if abs(_nr(i) - ziel) <= toleranz]
    return differenz(bilder, min(kandidaten)[1], letzter, flaeche_km2, boden) if kandidaten else None


def vorjahresvergleich(df: pd.DataFrame, bilder: dict[str, dict], flaeche_km2: float, boden: str = "normal") -> dict | None:
    """Die letzten 3 Monate jeweils gegen denselben Monat im Vorjahr, davon der Median.

    Ein einzelnes Monatspaar reicht nicht: Schnee oder tiefe Sonne in EINEM Bild sähe sonst wie Bau aus.
    `einig` heißt, dass mindestens 2 Paare da sind und alle in dieselbe Richtung zeigen.
    """
    nach_nr = {_nr(m): m for m in df.index}
    paare = [differenz(bilder, nach_nr[n - 12], nach_nr[n], flaeche_km2, boden)
             for n in sorted(nach_nr)[-3:] if n - 12 in nach_nr]
    if not paare:
        return None
    werte = pd.Series([p["bebaut_km2"] for p in paare])
    return {"von": paare[0]["von"], "bis": paare[-1]["bis"], "paare": len(paare), "bebaut_km2": float(werte.median()),
            "einig": bool(len(paare) >= 2 and ((werte > 0).all() or (werte < 0).all()))}


def schwankung_km2(ereignis_tabelle: pd.DataFrame) -> float | None:
    """Übliche Änderung der bebauten Fläche von Monat zu Monat (Median der Beträge). Das ist das Messrauschen."""
    return float(ereignis_tabelle["bebaut_km2"].abs().median()) if len(ereignis_tabelle) >= 3 else None
