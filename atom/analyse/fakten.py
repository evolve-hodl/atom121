"""Klare Zahlen statt Wertungen: Werte am Anfang und Ende, Änderung absolut und in Prozent."""
from __future__ import annotations

import pandas as pd

KLASSEN = {"bebaut": "Bebaut", "offen": "Offener Boden", "vegetation": "Vegetation", "wasser": "Wasser"}


SAETTIGUNG = 85.0  # Prozent: ist anfangs schon fast alles "bebaut / offener Boden", kann die Messung kaum noch steigen


def langzeit(df: pd.DataFrame, flaeche_km2: float) -> pd.DataFrame:
    """Pro Klasse: Fläche am Anfang (Median der ersten 3 Bilder) und am Ende (Median der letzten 3), Änderung."""
    if len(df) < 6:
        return pd.DataFrame()
    dauer = float(pd.Series(df.index[-3:]).median() - pd.Series(df.index[:3]).median())
    zeilen = []
    for name, titel in KLASSEN.items():
        km2 = df[f"{name}_anteil"].astype(float) / 100 * flaeche_km2
        start, ende = float(km2.iloc[:3].median()), float(km2.iloc[-3:].median())
        glatt = km2.rolling(3, center=True, min_periods=2).median()
        zeilen.append({
            "Klasse": titel, "Anfang (km²)": round(start, 2), "Ende (km²)": round(ende, 2),
            "Änderung (km²)": round(ende - start, 2),
            # Bei winziger Ausgangsfläche wäre ein Prozentwert riesig und nichtssagend
            "Änderung (%)": round((ende / start - 1) * 100, 1) if start > 0.01 * flaeche_km2 else None,
            "pro Jahr (km²)": round((ende - start) / max(dauer, 1), 3),
            "größter Sprung": int(glatt.diff().abs().idxmax()),
        })
    return pd.DataFrame(zeilen)
