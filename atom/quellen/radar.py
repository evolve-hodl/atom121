"""Radar (Sentinel-1) und Oberflächenwärme (Landsat 8/9) als Jahresreihe je Ort.

Quelle: Microsoft Planetary Computer, ohne Konto. Sentinel-1 RTC: CC BY 4.0 (Copernicus-Daten), ab Oktober 2014. Landsat: gemeinfrei.

Radar sieht durch Wolken und bei Nacht. Gebäude, Metall, Schiffe und Container werfen es stark zurück.
Wichtig: Nur Bilder derselben Umlaufbahn sind vergleichbar, weil der Blickwinkel die Helligkeit mitbestimmt.
Wärme: gemessen vormittags gegen 10:30 Uhr. Sie zeigt vor allem, wie stark sich Dächer und Asphalt aufheizen.
Echte Abwärme fällt nur bei sehr heißen Anlagen auf (Hochofen, Fackel). Deshalb wird nur der Abstand zur Umgebung gezeigt.
"""
from __future__ import annotations

import datetime as dt
from collections import Counter

import numpy as np
import pandas as pd
from rasterio.enums import Resampling

from atom import cache
from atom.quellen import satellit

RADAR_AB, WAERME_AB = 2015, 2014
STARK = 0.316  # Rückstreuung VV ab -5 dB: typisch für Gebäude und Metall


def _lesen(item, band: str, bbox, form, methode) -> np.ndarray | None:
    """Ein Band lesen. Die Links laufen nach einer Weile ab, dann einmal mit frischem Link versuchen."""
    for versuch in range(2):
        try:
            return satellit._lies_ausschnitt(item.assets[band].href, bbox, form, methode)
        except Exception as e:
            if versuch:
                print(f"[radar] {item.id} {band}: {type(e).__name__}", flush=True)
                return None
            try:
                item = next(satellit.katalog().search(collections=[item.collection_id], ids=[item.id]).items())
            except Exception:
                return None


def _suchen(sammlung: str, ort: dict, zeit: str, **kw) -> list:
    return list(satellit.katalog().search(collections=[sammlung], intersects={"type": "Point", "coordinates": [ort["lon"], ort["lat"]]}, datetime=zeit, max_items=200, **kw).items())


def _radar_jahr(ort: dict, jahr: int, bahn: int, meter: int = 20) -> dict | None:
    """Bis zu vier Bilder über das Jahr verteilt, gemittelt. Das dämpft das Radar-Rauschen."""
    items = sorted((i for i in _suchen("sentinel-1-rtc", ort, f"{jahr}-01-01/{jahr}-12-31") if i.properties["sat:relative_orbit"] == bahn and "vv" in i.assets), key=lambda i: i.datetime)
    if len(items) < 4:
        return None
    n = round(2000 * ort["umkreis_km"] / meter)
    bbox = satellit.bbox_um_punkt(ort["lat"], ort["lon"], ort["umkreis_km"])
    bilder = []
    for i in (items[round(q * (len(items) - 1))] for q in (0.1, 0.37, 0.63, 0.9)):
        a = _lesen(i, "vv", bbox, (n, n), Resampling.average)
        if a is None:
            continue
        a = a.astype(np.float32)
        a[a <= 0] = np.nan
        if np.isfinite(a).mean() > 0.95:
            bilder.append(a)
    if len(bilder) < 3:
        return None
    s = np.stack(bilder)
    mittel = np.nanmean(s, 0)
    return {"stark_km2": float(np.nanmean(mittel > STARK)) * (2 * ort["umkreis_km"]) ** 2, "helligkeit_db": float(10 * np.log10(np.nanmean(mittel))), "bilder": len(bilder)}


def radar_reihe(ort: dict) -> pd.DataFrame:
    """Je Jahr: Fläche mit starker Rückstreuung (km²) und mittlere Helligkeit (dB), immer aus derselben Umlaufbahn."""
    key = cache.schluessel(round(ort["lat"], 4), round(ort["lon"], 4), ort["umkreis_km"])
    d = cache.json_laden("radar", key) or {"jahre": {}}
    letztes = dt.date.today().year - 1  # nur ganze Jahre
    offen = [j for j in range(RADAR_AB, letztes + 1) if str(j) not in d["jahre"]]
    if offen:
        if "bahn" not in d:  # die Umlaufbahn, die in den meisten Jahren vertreten ist
            zahl = Counter(b for j in range(RADAR_AB, letztes + 1, 2) for b in {i.properties["sat:relative_orbit"] for i in _suchen("sentinel-1-rtc", ort, f"{j}-03-01/{j}-10-31")})
            if not zahl:
                return pd.DataFrame()
            d["bahn"] = zahl.most_common(1)[0][0]
            cache.json_speichern("radar", key, d)
        d["jahre"] |= cache.sammeln("radar_jahre", key, {str(j): (lambda j=j: _radar_jahr(ort, j, d["bahn"])) for j in offen}, parallel=3)
        cache.json_speichern("radar", key, d)
    df = pd.DataFrame({int(j): w for j, w in d["jahre"].items() if w}).T.sort_index()
    return df


def _waerme_jahr(ort: dict, jahr: int) -> dict | None:
    """Bis zu fünf wolkenarme Sommerbilder: wie viel wärmer sind die heißesten 5 % der Fläche als die Mitte?"""
    items = _suchen("landsat-c2-l2", ort, satellit._zeitfenster(ort["lat"], jahr), query={"eo:cloud_cover": {"lt": 30}, "platform": {"in": ["landsat-8", "landsat-9"]}})
    bbox, n = satellit.bbox_um_punkt(ort["lat"], ort["lon"], ort["umkreis_km"]), round(2000 * ort["umkreis_km"] / 30)
    werte = []
    for i in sorted(items, key=lambda i: i.properties["eo:cloud_cover"]):
        if "lwir11" not in i.assets:
            continue
        q, a = _lesen(i, "qa_pixel", bbox, (n, n), Resampling.nearest), _lesen(i, "lwir11", bbox, (n, n), Resampling.bilinear)
        if q is None or a is None:
            continue
        a = a.astype(np.float32)
        wasser = (q.astype(np.uint16) & (1 << 7)) != 0
        ok = ~satellit._maske_ungueltig(q, "landsat") & (a > 0) & ~wasser
        if ok.mean() < 0.6:
            continue
        c = a[ok] * 0.00341802 + 149.0 - 273.15
        werte.append((float(np.percentile(c, 95) - np.median(c)), float(np.median(c))))
        if len(werte) == 5:
            break
    if len(werte) < 2:
        return None
    abstand, mitte = np.median(np.array(werte), 0)
    return {"abstand_grad": float(abstand), "mitte_grad": float(mitte), "bilder": len(werte)}


def waerme_reihe(ort: dict) -> pd.DataFrame:
    """Je Sommer: Abstand der heißesten Stellen zur Umgebung und mittlere Oberflächentemperatur (°C)."""
    key = cache.schluessel(round(ort["lat"], 4), round(ort["lon"], 4), ort["umkreis_km"])
    d = cache.sammeln("waerme", key, {str(j): (lambda j=j: _waerme_jahr(ort, j)) for j in range(WAERME_AB, dt.date.today().year + 1)}, parallel=3)
    return pd.DataFrame({int(j): w for j, w in d.items() if w}).T.sort_index()
