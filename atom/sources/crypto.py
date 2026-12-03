"""Bitcoin network data from mempool.space (free, no account): hash rate and difficulty."""
from __future__ import annotations

import pandas as pd
import requests

HEADERS = {"User-Agent": "atom121-private/0.1"}


def hashrate(timespan: str = "3y") -> pd.DataFrame:
    """Daily hash rate (EH/s) and difficulty. timespan: 1m, 3m, 6m, 1y, 2y, 3y, all."""
    d = requests.get(f"https://mempool.space/api/v1/mining/hashrate/{timespan}", headers=HEADERS, timeout=30).json()
    hr = pd.DataFrame(d["hashrates"])
    hr["date"] = pd.to_datetime(hr["timestamp"], unit="s")
    hr["hashrate_ehs"] = hr["avgHashrate"].astype(float) / 1e18
    df = hr.set_index("date")[["hashrate_ehs"]]
    diff = pd.DataFrame(d.get("difficulty", []))
    if not diff.empty:
        diff["date"] = pd.to_datetime(diff["time"], unit="s")
        df = pd.merge_asof(df.reset_index().sort_values("date"), diff[["date", "difficulty"]].sort_values("date"),
                           on="date", direction="backward").set_index("date")
    return df


def difficulty_adjustments(timespan: str = "1y") -> pd.DataFrame:
    """Past difficulty adjustments: date, block height, difficulty, change in %."""
    d = requests.get(f"https://mempool.space/api/v1/mining/difficulty-adjustments/{timespan}", headers=HEADERS, timeout=30).json()
    df = pd.DataFrame(d, columns=["period", "block", "difficulty", "factor"])
    df["date"] = pd.to_datetime(df["period"], unit="s")
    df["change_percent"] = (df["factor"] - 1) * 100
    return df.sort_values("date")[["date", "block", "difficulty", "change_percent"]]


def next_adjustment() -> dict:
    """Estimate for the next difficulty adjustment."""
    d = requests.get("https://mempool.space/api/v1/difficulty-adjustment", headers=HEADERS, timeout=30).json()
    return {
        "estimated_change_percent": d["difficultyChange"],
        "date": pd.to_datetime(d["estimatedRetargetDate"], unit="ms"),
        "remaining_blocks": d["remainingBlocks"],
        "progress_percent": d["progressPercent"],
    }
