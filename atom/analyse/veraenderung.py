"""Veränderungserkennung über die Jahre für einen Ort.

Ablauf:
1. Für jedes gewünschte Jahr das beste Bild laden (mit Cache).
2. Kennzahlen pro Jahr berechnen -> Zeitreihe (DataFrame).
3. Bewerten: Gesamtveränderung, Trend, Auffälligkeit der letzten Jahre.
4. Veränderungskarte zwischen zwei Jahren erzeugen.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from atom import cache, modell
from atom.analyse import indizes
from atom.quellen import satellit


def bild_mit_cache(ort: dict, jahr: int, sensor: str, radius_km: float) -> dict | None:
    key = cache.schluessel(sensor, round(ort["lat"], 4), round(ort["lon"], 4), radius_km, jahr)
    gespeichert = cache.bild_laden(key)
    if gespeichert is not None:
        return None if gespeichert.get("leer") else cache.bild_auffrischen(key, gespeichert, ort["lat"], ort["lon"])
    bild = satellit.lade_bild(ort["lat"], ort["lon"], jahr, radius_km, sensor)
    cache.bild_speichern(key, bild)
    return bild


def lade_jahre(ort: dict, jahre: list[int], sensor: str = "landsat", radius_km: float = 2.0,
               fortschritt=None, parallel: int = 4) -> dict[int, dict]:
    """Lädt Bilder für alle Jahre (parallel). `fortschritt(fertig, gesamt, jahr)` optional."""
    bilder: dict[int, dict] = {}
    with ThreadPoolExecutor(max_workers=parallel) as pool:
        auftraege = {pool.submit(bild_mit_cache, ort, j, sensor, radius_km): j for j in jahre}
        for i, auftrag in enumerate(auftraege, 1):
            jahr = auftraege[auftrag]
            try:
                bild = auftrag.result()
            except Exception as fehler:
                print(f"[veraenderung] {ort.get('name')} {jahr}: {fehler}")
                bild = None
            if bild is not None:
                bilder[jahr] = bild
            if fortschritt:
                fortschritt(i, len(jahre), jahr)
    return dict(sorted(bilder.items()))


def zeitreihe(bilder: dict[int, dict], min_gueltig: float = 40.0, boden: str = "normal") -> pd.DataFrame:
    zeilen = []
    for jahr, bild in bilder.items():
        k = modell.kennzahlen(bild, boden)
        if k["gueltig_anteil"] < min_gueltig:  # zu viele Wolken, Jahr auslassen
            continue
        zeilen.append({"jahr": jahr, "datum": bild["meta"]["datum"], "satellit": bild["meta"]["plattform"], **k})
    return pd.DataFrame(zeilen).set_index("jahr") if zeilen else pd.DataFrame()


def bewertung(df: pd.DataFrame, kennzahl: str, flaeche_km2: float) -> dict | None:
    """Fasst die Zeitreihe einer Kennzahl in Zahlen zusammen."""
    if df.empty or kennzahl not in df or len(df) < 2:
        return None
    reihe = df[kennzahl].astype(float)
    # Gleitender Median über 3 Jahre glättet Ausreißer durch einzelne schlechte Bilder.
    glatt = reihe.rolling(3, center=True, min_periods=1).median()
    jahre = np.array(reihe.index, dtype=float)
    steigung = float(np.polyfit(jahre, glatt.values, 1)[0]) if len(reihe) >= 3 else float(glatt.iloc[-1] - glatt.iloc[0])

    # Letzte ~3 Jahre gegen die Zeit davor
    grenze = reihe.index.max() - 3
    vorher, zuletzt = glatt[glatt.index <= grenze], glatt[glatt.index > grenze]
    sprung = float(zuletzt.mean() - vorher.mean()) if len(vorher) and len(zuletzt) else 0.0
    schwankung = float(reihe.diff().abs().median()) if len(reihe) > 2 else 0.0
    auffaellig = sprung / schwankung if schwankung > 1e-6 else 0.0

    ist_prozent = kennzahl.endswith("_anteil")
    gesamt = float(glatt.iloc[-1] - glatt.iloc[0])
    return {
        "kennzahl": kennzahl,
        "von_jahr": int(reihe.index.min()),
        "bis_jahr": int(reihe.index.max()),
        "start": float(glatt.iloc[0]),
        "ende": float(glatt.iloc[-1]),
        "gesamt": gesamt,
        "gesamt_km2": gesamt / 100 * flaeche_km2 if ist_prozent else None,
        "trend_pro_jahr": steigung,
        "sprung_letzte_3j": sprung,
        "auffaelligkeit": auffaellig,  # >2 heißt: deutlich stärker als normales Rauschen
        "staerkstes_jahr": int(glatt.diff().abs().idxmax()) if len(glatt) > 1 else None,
    }


FARBEN = {
    "neu_bebaut": (230, 40, 40), "vegetation_weg": (245, 200, 30), "vegetation_neu": (40, 200, 70),
    "wasser_neu": (40, 120, 255), "wasser_weg": (170, 60, 220),
}
FARBNAMEN = {"neu_bebaut": "Neu bebaut", "vegetation_weg": "Vegetation verschwunden", "vegetation_neu": "Vegetation neu",
             "wasser_neu": "Wasser neu", "wasser_weg": "Wasser verschwunden"}
LANDFARBEN = {"wald": (38, 115, 60), "gras": (150, 190, 90), "acker": (235, 200, 90), "bebaut": (225, 70, 60), "offen": (175, 150, 125), "wasser": (50, 130, 230)}


def aus_klassen(ka: dict, kb: dict, beide: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "neu_bebaut": beide & kb["bebaut"] & ~ka["bebaut"],
        "vegetation_weg": beide & ka["vegetation"] & ~kb["vegetation"] & ~kb["bebaut"],
        "vegetation_neu": beide & kb["vegetation"] & ~ka["vegetation"],
        "wasser_neu": beide & kb["wasser"] & ~ka["wasser"],
        "wasser_weg": beide & ka["wasser"] & ~kb["wasser"] & ~kb["bebaut"],
    }


def putzen(maske: np.ndarray, mindestens: int = 6) -> np.ndarray:
    """Einzelne Pixel und Krümel entfernen: Flächen unter `mindestens` zusammenhängenden Pixeln sind fast immer Rauschen."""
    import cv2
    n, nr, st, _ = cv2.connectedComponentsWithStats(maske.astype(np.uint8), connectivity=8)
    gross = st[:, cv2.CC_STAT_AREA] >= mindestens
    gross[0] = False
    return gross[nr]


def masken(bild_a: dict, bild_b: dict, boden: str = "normal") -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Wo hat sich was geändert? Dazu die Maske der Pixel, die in beiden Bildern sichtbar sind."""
    ka, kb = modell.klassen(bild_a, boden), modell.klassen(bild_b, boden)
    beide = ka["gueltig"] & kb["gueltig"]
    return {k: putzen(m) for k, m in aus_klassen(ka, kb, beide).items()}, beide


def veraenderungskarte(bild_a: dict, bild_b: dict, boden: str = "normal") -> tuple[np.ndarray, dict]:
    """Abgedunkeltes Echtfarbbild von B mit eingefärbten Veränderungen gegenüber A, dazu Anteile in Prozent."""
    m, beide = masken(bild_a, bild_b, boden)
    bild = indizes.echtfarben(bild_b["baender"]).astype(np.float32) * 0.6
    for name, maske in m.items():
        bild[maske] = FARBEN[name]
    n = max(int(beide.sum()), 1)
    return bild.astype(np.uint8), {name: 100 * maske.sum() / n for name, maske in m.items()}


def flaeche_km2(radius_km: float) -> float:
    return (2 * radius_km) ** 2
