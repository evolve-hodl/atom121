"""Weltweite Messreihen laden: Schiffsverkehr, Seehandel, Meerestemperatur.

Fällt eine Quelle aus, fehlt nur der betroffene Teil. Er steht dann in `fehler`.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from atom.analyse import welt
from atom.quellen import klima, portwatch


def rechnen() -> dict:
    fehler: list[str] = []

    def versuch(name, f):
        try:
            return f()
        except Exception as e:
            print(f"[welt] {name}: {e!r}")
            fehler.append(name)
            return None

    with ThreadPoolExecutor(max_workers=4) as pool:
        land = {i: pool.submit(versuch, f"Schiffsdaten {n}", lambda i=i: portwatch.land(i)) for i, n in portwatch.LAENDER.items()}
        enge = {i: pool.submit(versuch, f"Meerenge {n}", lambda i=i: portwatch.meerenge(i)) for i, n in portwatch.MEERENGEN.items()}
        land = {i: f.result() for i, f in land.items() if f.result() is not None}
        enge = {i: f.result() for i, f in enge.items() if f.result() is not None}
    heute = pd.Timestamp.now().normalize()
    for name, gruppe in (("Länder", land), ("Meerengen", enge)):
        for i in [i for i, d in gruppe.items() if (heute - d.index[-1]).days > welt.MAX_ALTER]:
            fehler.append(f"{name} {i}: Daten älter als {welt.MAX_ALTER} Tage")
            del gruppe[i]
    oni = versuch("El-Niño-Index", klima.oni)
    return {"land": land, "enge": enge, "oni": oni, "regionen": welt.regionen(land, portwatch.LAENDER), "fehler": fehler,
            "datenstand": max((d.index[-1] for d in land.values()), default=None)}
