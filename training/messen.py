"""Genauigkeit messen: Wie gut findet ein Verfahren Neubau, den Menschen im Bild markiert haben?"""
import sys
from pathlib import Path

import numpy as np

WURZEL = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WURZEL))
from atom.analyse import indizes  # noqa: E402

O = WURZEL / "daten/training/oscd"
TRAIN = "aguasclaras,bercy,bordeaux,nantes,paris,rennes,saclay_e,abudhabi,cupertino,pisa,beihai,hongkong,beirut,mumbai".split(",")
TEST = "brasilia,montpellier,norcia,rio,saclay_w,valencia,dubai,lasvegas,milano,chongqing".split(",")
BAENDER = ["blau", "gruen", "rot", "nir", "swir", "swir2"]


def lade(name: str) -> dict | None:
    p = O / f"{name}.npz"
    if not p.exists():
        return None
    d = np.load(p)
    return {"maske": d["maske"], "b1": d["bild1"].astype(np.float32), "b2": d["bild2"].astype(np.float32), "scl1": d["scl1"], "scl2": d["scl2"]}


def gueltig(d: dict) -> np.ndarray:
    schlecht = [0, 1, 3, 8, 9, 10]
    return ~np.isin(d["scl1"], schlecht) & ~np.isin(d["scl2"], schlecht) & ~np.isnan(d["b1"]).any(0) & ~np.isnan(d["b2"]).any(0)


def zahlen(tp: float, fp: float, fn: float) -> dict:
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"richtig_gemeldet": p, "gefunden": r, "f1": 2 * p * r / max(p + r, 1e-9)}


def bewerte(verfahren, staedte=TEST, einzeln=True) -> dict:
    """verfahren(daten) -> Maske. Zählt nur Pixel, die in beiden Bildern wolkenfrei sind."""
    s = np.zeros(3)
    for n in staedte:
        d = lade(n)
        if d is None:
            continue
        ok, soll = gueltig(d), d["maske"]
        ist = verfahren(d) & ok
        z = np.array([(ist & soll).sum(), (ist & ~soll).sum(), (~ist & soll & ok).sum()], float)
        s += z
        if einzeln:
            k = zahlen(*z)
            print(f"  {n:12s} gemeldet {ist.mean():6.1%}  wirklich {soll[ok].mean():6.1%}  Präzision {k['richtig_gemeldet']:.2f}  gefunden {k['gefunden']:.2f}  F1 {k['f1']:.2f}")
    return zahlen(*s)


def alt(boden="normal"):
    def f(d):
        a, b = (indizes.klassen(dict(zip(BAENDER, np.where(gueltig(d), d[k], np.nan))), boden) for k in ("b1", "b2"))
        return a["gueltig"] & b["gueltig"] & b["bebaut"] & ~a["bebaut"]
    return f


if __name__ == "__main__":
    for boden in ("normal", "wueste"):
        print("Bisheriges Verfahren,", boden)
        print("  Gesamt", {k: round(v, 3) for k, v in bewerte(alt(boden)).items()})
