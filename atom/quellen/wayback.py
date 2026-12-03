"""Hochauflösende Luftbilder aus dem Esri-Wayback-Archiv (ca. 0,3 bis 1 m, ab 2014).

Kein Konto nötig. Esri speichert jede Version der Weltkarte "World Imagery".
Viele Versionen zeigen an einem Ort dasselbe Bild. Deshalb werden doppelte
Bilder anhand eines Prüfwerts (Hash) aussortiert, übrig bleiben nur echte Wechsel.

VEREINFACHUNG: Das Datum ist das Datum der Kartenversion, nicht das Aufnahmedatum.
Das echte Aufnahmedatum kann Monate bis Jahre früher liegen.
Hinweis: Nur für private Ansicht gedacht (Esri-Nutzungsbedingungen).
"""
from __future__ import annotations

import hashlib
import io
import math
import re
from concurrent.futures import ThreadPoolExecutor

import requests
from PIL import Image

from atom import cache

CONFIG_URL = "https://s3-us-west-2.amazonaws.com/config.maptiles.arcgis.com/waybackconfig.json"
KOPF = {"User-Agent": "atom121-private/0.1"}


def versionen() -> list[dict]:
    """Alle Kartenversionen, älteste zuerst: [{nummer, datum, url}]."""
    daten = cache.json_laden("wayback", "config")
    if daten is None:
        daten = requests.get(CONFIG_URL, headers=KOPF, timeout=30).json()
        cache.json_speichern("wayback", "config", daten)
    liste = []
    for nummer, v in daten.items():
        treffer = re.search(r"(\d{4}-\d{2}-\d{2})", v.get("itemTitle", ""))
        if treffer:
            liste.append({"nummer": int(nummer), "datum": treffer.group(1), "url": v["itemURL"]})
    return sorted(liste, key=lambda v: v["datum"])


def _kachel(lat: float, lon: float, zoom: int) -> tuple[float, float]:
    n = 2 ** zoom
    x = (lon + 180) / 360 * n
    y = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n
    return x, y


def bild(version: dict, lat: float, lon: float, zoom: int = 16, kacheln: int = 3) -> tuple[Image.Image, str]:
    """Setzt kacheln x kacheln Kacheln um den Punkt zusammen. Gibt Bild und Hash zurück."""
    x, y = _kachel(lat, lon, zoom)
    x0, y0 = int(x) - kacheln // 2, int(y) - kacheln // 2
    gesamt = Image.new("RGB", (256 * kacheln, 256 * kacheln))
    pruef = hashlib.md5()
    for dy in range(kacheln):
        for dx in range(kacheln):
            url = version["url"].format(level=zoom, row=y0 + dy, col=x0 + dx)
            antwort = requests.get(url, headers=KOPF, timeout=30)
            if antwort.status_code != 200 or not antwort.content:
                continue
            pruef.update(antwort.content)
            gesamt.paste(Image.open(io.BytesIO(antwort.content)).convert("RGB"), (256 * dx, 256 * dy))
    return gesamt, pruef.hexdigest()


def zeitreihe(lat: float, lon: float, zoom: int = 16, pro_jahr: int = 2) -> list[dict]:
    """Bis zu `pro_jahr` Versionen pro Jahr laden, doppelte Bilder entfernen.

    Ergebnis: [{datum, bild}] nur dort, wo sich das Bild wirklich geändert hat.
    """
    alle = versionen()
    auswahl, je_jahr = [], {}
    for v in alle:
        je_jahr.setdefault(v["datum"][:4], []).append(v)
    for jahr, liste in sorted(je_jahr.items()):
        schritt = max(1, len(liste) // pro_jahr)
        auswahl += liste[::schritt][:pro_jahr]
    auswahl.append(alle[-1])  # immer die neueste

    with ThreadPoolExecutor(max_workers=6) as pool:
        ergebnisse = list(pool.map(lambda v: (v, *bild(v, lat, lon, zoom)), auswahl))

    gesehen, ergebnis = set(), []
    for v, b, h in sorted(ergebnisse, key=lambda e: e[0]["datum"]):
        if h in gesehen:
            continue
        gesehen.add(h)
        ergebnis.append({"datum": v["datum"], "bild": b})
    return ergebnis
