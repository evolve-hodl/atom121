"""Watchlist und Regeln aus config/*.yaml lesen und schreiben."""
from __future__ import annotations

from pathlib import Path

import yaml

CONFIG = Path(__file__).resolve().parent.parent / "config"
WATCHLIST = CONFIG / "watchlist.yaml"
REGELN = CONFIG / "regeln.yaml"


def lade_orte() -> list[dict]:
    daten = yaml.safe_load(WATCHLIST.read_text(encoding="utf-8")) or {}
    orte = daten.get("orte", [])
    for ort in orte:
        ort.setdefault("radius_km", 2.0)
        ort.setdefault("ticker", [])
        ort.setdefault("notiz", "")
        ort.setdefault("boden", "normal")
        ort["lat"], ort["lon"] = float(ort["lat"]), float(ort["lon"])
    return orte


def speichere_orte(orte: list[dict]) -> None:
    kopf = "".join(z for z in WATCHLIST.read_text(encoding="utf-8").splitlines(True) if z.startswith("#"))
    text = yaml.safe_dump({"orte": orte}, allow_unicode=True, sort_keys=False, default_flow_style=None)
    WATCHLIST.write_text(kopf + text, encoding="utf-8")


def lade_regeln() -> dict:
    return yaml.safe_load(REGELN.read_text(encoding="utf-8"))["kategorien"]
