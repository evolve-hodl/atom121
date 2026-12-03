"""Rückblick: Stimmten die Deutungs-Regeln früher? Geprüft an US-Landkreisen. Kein Training.

  .venv/bin/python training/deutung_pruefen.py     schreibt modelle/deutung.json

Gemessen wird nur bis 2015 (Gebäudefläche und Einwohner, GHSL). Danach zählt, was mit den Hauspreisen 2018 bis 2025 geschah (FHFA).
Treffer = Preise stiegen stärker (oder schwächer) als im mittleren Landkreis des eigenen Bundesstaats. Raten ergibt 50 %.
Es gelten dieselben Grenzen wie in atom/deutung.py. Sie wurden vor der Auswertung festgelegt und nicht an den Preisen ausgerichtet.
Die App wendet die Regeln auf 2010 bis 2020 an, hier sind es zehn Jahre bis 2015.
VEREINFACHUNG: Die EU trennt Wohnen und Nicht-Wohnen anhand von Bildern aus 2018 und rechnet zurück. Die Vergangenheit
ist deshalb etwas zu glatt. Hauspreise stehen stellvertretend für Mieten, für die es keine so lange Kreisreihe ohne Konto gibt.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(W))
from atom.deutung import SCHNELL  # noqa: E402
from atom.quellen import statistik  # noqa: E402

VON, BIS, PREIS_VON, PREIS_BIS = 2005, 2015, 2018, 2025


def rate(d, spalte):
    return 100 * ((d[f"{spalte}_{BIS}"] / d[f"{spalte}_{VON}"]) ** (1 / (BIS - VON)) - 1)


d = pd.read_csv(W / "daten/rueckblick/kreise.csv", dtype={"kreis": str, "staat": str})
for j in (VON, BIS):
    d[f"wohnen_{j}"] = d[f"gebaeude_{j}"] - d[f"gewerbe_{j}"]
d = d[(d[f"einwohner_{VON}"] >= 20000) & (d[f"gewerbe_{VON}"] > 0.3) & (d[f"wohnen_{VON}"] > 1)].copy()
d["g"], d["w"], d["e"] = rate(d, "gewerbe"), rate(d, "wohnen"), rate(d, "einwohner")
hp = statistik.fhfa_alle()
d["preis"] = d["kreis"].map(np.log(hp.loc[PREIS_BIS] / hp.loc[PREIS_VON])) * 100
m = statistik.zensus_mieten()
d["miete"] = d["kreis"].map(np.log(m.loc[m.index.max()] / m.loc[m.index.min()])) * 100
d = d.dropna(subset=["g", "w", "e", "preis"]).replace([np.inf, -np.inf], np.nan).dropna(subset=["g", "w", "e", "preis"])
for z in ("preis", "miete"):
    d[f"{z}_rel"] = d[z] - d.groupby("staat")[z].transform("median")

REGELN = {  # Name: (Bedingung, erwartete Richtung der Preise)
    "gewerbe_vor_wohnen": ((d["g"] >= SCHNELL) & (d["g"] - d["w"] >= 0.5), 1),
    "einwohner_vor_wohnen": ((d["e"] > 0) & (d["e"] - d["w"] >= 1.0), 1),
    "beides_waechst": ((d["g"] >= SCHNELL) & (d["w"] >= SCHNELL) & (d["g"] - d["w"] < 0.5), 1),
    "schrumpft": (d["e"] <= -0.1, -1),
}
aus = {"stand": pd.Timestamp.now().date().isoformat(), "kreise": len(d), "messung": f"{VON} bis {BIS}", "preise": f"{PREIS_VON} bis {PREIS_BIS}", "regeln": {}}
for name, (maske, richtung) in REGELN.items():
    r = {}
    for ziel in ("preis", "miete"):
        t = d.loc[maske, f"{ziel}_rel"].dropna()
        if not len(t):
            r[ziel] = {"faelle": 0, "treffer": 0.0, "unsicherheit": 1.0, "abstand_median_prozentpunkte": 0.0}
            continue
        treffer = float((np.sign(t) == richtung).mean())
        r[ziel] = {"faelle": len(t), "treffer": round(treffer, 3), "unsicherheit": round(1.96 * np.sqrt(max(treffer * (1 - treffer), 1e-9) / max(len(t), 1)), 3), "abstand_median_prozentpunkte": round(float(t.median()), 2)}
    aus["regeln"][name] = r
    print(name, r)
(W / "modelle/deutung.json").write_text(json.dumps(aus, ensure_ascii=False, indent=1))
print(d[["g", "w", "e", "preis", "miete"]].describe().round(2), d[["g", "w", "e", "preis_rel", "miete_rel"]].corr("spearman").round(2), sep="\n")
