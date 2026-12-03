"""Bitcoin-Netzdaten von mempool.space (kostenlos, ohne Konto): Rechenleistung und Difficulty."""
from __future__ import annotations

import pandas as pd
import requests

KOPF = {"User-Agent": "atom121-private/0.1"}


def hashrate(zeitraum: str = "3y") -> pd.DataFrame:
    """Tägliche Hashrate (EH/s) und Difficulty. zeitraum: 1m, 3m, 6m, 1y, 2y, 3y, all."""
    d = requests.get(f"https://mempool.space/api/v1/mining/hashrate/{zeitraum}", headers=KOPF, timeout=30).json()
    hr = pd.DataFrame(d["hashrates"])
    hr["datum"] = pd.to_datetime(hr["timestamp"], unit="s")
    hr["hashrate_ehs"] = hr["avgHashrate"].astype(float) / 1e18
    df = hr.set_index("datum")[["hashrate_ehs"]]
    diff = pd.DataFrame(d.get("difficulty", []))
    if not diff.empty:
        diff["datum"] = pd.to_datetime(diff["time"], unit="s")
        df = pd.merge_asof(df.reset_index().sort_values("datum"), diff[["datum", "difficulty"]].sort_values("datum"),
                           on="datum", direction="backward").set_index("datum")
    return df


def difficulty_anpassungen(zeitraum: str = "1y") -> pd.DataFrame:
    """Vergangene Difficulty-Anpassungen: Datum, Blockhöhe, Difficulty, Änderung in %."""
    d = requests.get(f"https://mempool.space/api/v1/mining/difficulty-adjustments/{zeitraum}", headers=KOPF, timeout=30).json()
    df = pd.DataFrame(d, columns=["zeit", "block", "difficulty", "faktor"])
    df["datum"] = pd.to_datetime(df["zeit"], unit="s")
    df["aenderung_prozent"] = (df["faktor"] - 1) * 100
    return df.sort_values("datum")[["datum", "block", "difficulty", "aenderung_prozent"]]


def naechste_anpassung() -> dict:
    """Schätzung für die nächste Difficulty-Anpassung."""
    d = requests.get("https://mempool.space/api/v1/difficulty-adjustment", headers=KOPF, timeout=30).json()
    return {
        "geschaetzte_aenderung_prozent": d["difficultyChange"],
        "datum": pd.to_datetime(d["estimatedRetargetDate"], unit="ms"),
        "restliche_bloecke": d["remainingBlocks"],
        "fortschritt_prozent": d["progressPercent"],
    }
