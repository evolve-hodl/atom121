"""Ertragsmodell rückblickend prüfen und Ergebnis nach modelle/ertrag.json schreiben.

Vergleich für jedes Jahr ab 2006: einfacher Trend, unser Modell, und bei den USA die August-Prognose des USDA.
Das USDA befragt dafür Tausende Landwirte. Es ist der Maßstab, nicht der Gegner.
"""
import datetime as dt
import json
import sys
from pathlib import Path

W = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(W))
from atom.analyse import ertrag  # noqa: E402
from atom import ackerlauf  # noqa: E402

if __name__ == "__main__":
    aus = {}
    for k, m in ertrag.MAERKTE.items():
        ert, pf, we = ackerlauf.markt_daten(k)
        letztes = int(ert.dropna(subset=["ertrag"])["jahr"].max())
        aus[k] = {"stichtage": {}}
        for name, bis in m["stichtage"].items():
            x = ertrag.merkmale(m, pf, we, list(range(1984, letztes + 1)), bis)
            land, staat = ertrag.rueckblick(ert, x, letztes)
            e = {s: ertrag.fehler(land, s) for s in ("trend", "modell", "usda") if s in land and land[s].notna().any()}
            es = {s: ertrag.fehler(staat, s) for s in ("trend", "modell", "usda") if s in staat and staat[s].notna().any()}
            aus[k]["stichtage"][name] = {"land": e, "staaten": es, "jahre": land.round(2).where(land.notna(), None).to_dict("records")}
            print(m["name"], name, land["jahr"].min(), "bis", land["jahr"].max())
            for s in e:
                print(f"   {s:7s} Land: {e[s]}   Staaten: {es[s]}")
    (W / "modelle/ertrag.json").write_text(json.dumps({"stand": str(dt.date.today()), "maerkte": aus}, ensure_ascii=False, indent=1, default=float))
