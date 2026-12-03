"""Spektral-Indizes und Flächenanteile aus einem Bild.

Alle Schwellenwerte stehen oben, damit man sie leicht anpassen kann.

VEREINFACHUNG: Feste Schwellen statt trainierter Klassifikation. "Bebaut" heißt hier
"bebaut oder offener Boden" (Gebäude, Beton, Tagebau, Baustelle, Wüste lassen sich
mit 5 Bändern bei 30 m nicht sauber trennen). Deshalb zählt vor allem die Veränderung
über die Zeit, nicht der absolute Wert.
"""
from __future__ import annotations

import numpy as np

SCHWELLE_VEGETATION_NDVI = 0.3
SCHWELLE_WASSER_MNDWI = 0.0
SCHWELLE_BEBAUT_NDBI = 0.0
SCHWELLE_BEBAUT_MAX_NDVI = 0.2

# Wüste: Sand sieht für die normale Regel wie "bebaut" aus. Deshalb zählt dort nur, was sich vom
# glatten Sand abhebt: anderes Spektrum ODER raue Oberfläche (Kanten, Straßen, Schatten).
# Geprüft an der Neuen Hauptstadt Ägyptens (2014: unter 1 %, danach stark steigend) und an zwei
# unbebauten Wüstenflächen daneben: Landsat meist 0 bis 7 % Fehlalarm, Sentinel-2 im Winter bis etwa 15 %.
WUESTE_MAX_NDBI = 0.06
WUESTE_MIN_RAUHEIT = 0.08

KENNZAHLEN = {
    "bebaut_anteil": "Bebaut / offener Boden (%)",
    "vegetation_anteil": "Vegetation (%)",
    "wasser_anteil": "Wasser (%)",
    "ndvi_mittel": "NDVI Mittelwert",
    "helligkeit": "Helligkeit",
}


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return (a - b) / (a + b)


def indizes(baender: dict) -> dict:
    return {
        "ndvi": _ratio(baender["nir"], baender["rot"]),      # Pflanzen
        "ndbi": _ratio(baender["swir"], baender["nir"]),     # Gebäude / Boden
        "mndwi": _ratio(baender["gruen"], baender["swir"]),  # Wasser
    }


def _rauheit(band: np.ndarray) -> np.ndarray:
    """Schwankung in jedem 3x3-Fenster, relativ zur Helligkeit. NaN neben Wolken."""
    fenster = np.lib.stride_tricks.sliding_window_view(np.pad(band, 1, mode="edge"), (3, 3))
    with np.errstate(divide="ignore", invalid="ignore"):
        return fenster.std(axis=(2, 3)) / fenster.mean(axis=(2, 3))


def klassen(baender: dict, boden: str = "normal") -> dict:
    """Boolesche Masken pro Klasse (False wo ungültig). boden: "normal" oder "wueste"."""
    ix = indizes(baender)
    gueltig = ~np.isnan(ix["ndvi"]) & ~np.isnan(ix["ndbi"]) & ~np.isnan(ix["mndwi"])
    wasser = gueltig & (ix["mndwi"] > SCHWELLE_WASSER_MNDWI)
    vegetation = gueltig & ~wasser & (ix["ndvi"] > SCHWELLE_VEGETATION_NDVI)
    bebaut = gueltig & ~wasser & (ix["ndbi"] > SCHWELLE_BEBAUT_NDBI) & (ix["ndvi"] < SCHWELLE_BEBAUT_MAX_NDVI)
    if boden == "wueste":
        bebaut = gueltig & ~wasser & ~vegetation & (
            (ix["ndbi"] < WUESTE_MAX_NDBI) | (_rauheit(baender["rot"]) > WUESTE_MIN_RAUHEIT))
    return {"gueltig": gueltig, "wasser": wasser, "vegetation": vegetation, "bebaut": bebaut, **ix}


def kennzahlen(baender: dict, boden: str = "normal") -> dict:
    k = klassen(baender, boden)
    n = max(int(k["gueltig"].sum()), 1)
    rgb = np.stack([baender["rot"], baender["gruen"], baender["blau"]])
    return {
        "bebaut_anteil": 100 * k["bebaut"].sum() / n,
        "vegetation_anteil": 100 * k["vegetation"].sum() / n,
        "wasser_anteil": 100 * k["wasser"].sum() / n,
        "ndvi_mittel": float(np.nanmean(k["ndvi"])),
        "helligkeit": float(np.nanmean(rgb)),
        "gueltig_anteil": 100 * float(k["gueltig"].mean()),
    }


def echtfarben(baender: dict, gamma: float = 0.8, hell: float = 3.2) -> np.ndarray:
    """RGB-Bild (uint8) zum Anschauen. Ungültige Pixel werden grau."""
    rgb = np.stack([baender["rot"], baender["gruen"], baender["blau"]], axis=-1)
    bild = np.clip(np.nan_to_num(rgb, nan=0.12) * hell, 0, 1) ** gamma
    return (bild * 255).astype(np.uint8)
