"""Read and write the watchlist and rules from config/*.yaml."""
from __future__ import annotations

from pathlib import Path

import yaml

CONFIG = Path(__file__).resolve().parent.parent / "config"
WATCHLIST = CONFIG / "watchlist.yaml"
RULES = CONFIG / "rules.yaml"


def load_places() -> list[dict]:
    data = yaml.safe_load(WATCHLIST.read_text(encoding="utf-8")) or {}
    places = data.get("places", [])
    for place in places:
        place.setdefault("radius_km", 2.0)
        place.setdefault("ticker", [])
        place.setdefault("note", "")
        place.setdefault("ground", "normal")
        place["lat"], place["lon"] = float(place["lat"]), float(place["lon"])
    return places


def save_places(places: list[dict]) -> None:
    head = "".join(z for z in WATCHLIST.read_text(encoding="utf-8").splitlines(True) if z.startswith("#"))
    text = yaml.safe_dump({"places": places}, allow_unicode=True, sort_keys=False, default_flow_style=None)
    WATCHLIST.write_text(head + text, encoding="utf-8")


def load_rules() -> dict:
    return yaml.safe_load(RULES.read_text(encoding="utf-8"))["categories"]
