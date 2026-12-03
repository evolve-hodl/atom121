"""Weltweite Messreihen einordnen: Änderung zum Vorjahr und ob sie größer ist als die übliche Schwankung.

Nur Messwerte. Keine Aussage darüber, was sie für Preise, Aktien oder Branchen bedeuten.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FENSTER = 28              # Tage im gleitenden Schnitt
JAHR = 364                # 52 Wochen, damit Wochentage zueinander passen
MIN_BAND = 2.0            # Prozent, darunter gilt alles als unverändert
UNPLAUSIBEL = 35.0        # Prozent, so große Sprünge einer Region sind oft Messlücken
MAX_ALTER = 30            # Tage, ältere Daten werden nicht mehr gezeigt


def vorjahr(reihe: pd.Series) -> pd.Series:
    """Änderung des 28-Tage-Schnitts zum Vorjahr in Prozent."""
    glatt = reihe.asfreq("D").rolling(FENSTER, min_periods=FENSTER - 4).mean()
    return ((glatt / glatt.shift(JAHR) - 1) * 100).replace([np.inf, -np.inf], np.nan).dropna()


def band(yoy: pd.Series) -> float:
    """Übliche Schwankung: die halbe Standardabweichung aller Vorjahresvergleiche seit 2020."""
    return max(MIN_BAND, 0.5 * float(yoy.std()))


def einordnung(yoy: pd.Series) -> str:
    wert = float(yoy.iloc[-1])
    if abs(wert) < band(yoy):
        return "innerhalb der üblichen Schwankung"
    return "über der üblichen Schwankung" if wert > 0 else "unter der üblichen Schwankung"


def regionen(land: dict, namen: dict) -> pd.DataFrame:
    """Änderung der Seeimporte und Seeexporte je Region zum Vorjahr."""
    zeilen = []
    for iso, df in land.items():
        i, e = vorjahr(df["import"]), vorjahr(df["export"])
        wi, we = float(i.iloc[-1]), float(e.iloc[-1])
        zeilen.append({"Region": namen[iso], "Importe (%)": round(wi, 1), "Exporte (%)": round(we, 1),
                       "Hinweis": "Sprung ungewöhnlich groß, Messlücke möglich" if max(abs(wi), abs(we)) > UNPLAUSIBEL else ""})
    return pd.DataFrame(zeilen)
