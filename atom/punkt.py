"""Einen beliebigen Punkt der Erde untersuchen: zwei Zeiträume vergleichen und das Ergebnis als Kartenbild ablegen.

Jeder Zeitraum besteht aus bis zu drei Bildern. Das Modell urteilt über jedes einzeln, dann wird gemittelt.
So entscheidet nicht eine Wolke, ein trockener Monat oder ein tiefer Sonnenstand allein.
"""
from __future__ import annotations

import datetime as dt
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

from atom import lauf, modell
from atom.analyse import indizes, kurzfristig, veraenderung
from atom.quellen import satellit

BILDER = Path(__file__).resolve().parent.parent / "static" / "geo"
MAX_BILDER = 60
MIN_UNTERSCHIED = 0.45  # so stark muss sich die Wahrscheinlichkeit einer Klasse ändern, damit es als Veränderung zählt
EINZELN = {"wald": "Wald", "gras": "Gras und Busch", "acker": "Acker", "bebaut": "Bebaut", "offen": "Offener Boden", "wasser": "Wasser"}


def jahre(ort: dict, von: int, bis: int, sensor: str = "landsat") -> tuple[list[dict], list[dict]] | None:
    """Bilder rund um `von` (von bis von+2) und rund um `bis` (bis-2 bis bis), ohne Überschneidung."""
    mitte = (von + bis) / 2
    gruppe_a = [j for j in range(von, von + 3) if j < mitte]
    gruppe_b = [j for j in range(bis - 2, bis + 1) if j > mitte]
    b = veraenderung.lade_jahre(ort, gruppe_a + gruppe_b, sensor, ort["radius_km"])
    alt, neu = ([b[j] for j in g if j in b and b[j]["meta"]["gueltig_anteil"] > 0.5] for g in (gruppe_a, gruppe_b))
    return (alt, neu) if alt and neu else None


def letztes_jahr(ort: dict) -> tuple[list[dict], list[dict]] | None:
    """Die letzten bis zu 3 brauchbaren Monate, jeweils mit demselben Monat im Vorjahr (Sentinel-2, 10 m)."""
    alt, neu = [], []
    for monat in reversed(kurzfristig.monate(6, dt.date.today())):
        b = kurzfristig.bild_monat(ort, monat)
        if b is None or b["meta"]["gueltig_anteil"] < 0.6:
            continue
        a = kurzfristig.bild_monat(ort, f"{int(monat[:4]) - 1}{monat[4:]}")
        if a is not None and a["meta"]["gueltig_anteil"] >= 0.6:
            alt.append(a)
            neu.append(b)
        if len(neu) == 3:
            break
    return (alt[::-1], neu[::-1]) if neu else None


def zusammen(bilder: list[dict], boden: str) -> dict:
    """Ein Urteil aus mehreren Bildern: Wahrscheinlichkeiten mitteln, jedes Pixel nur über wolkenfreie Bilder."""
    sensor = bilder[0]["meta"]["sensor"]
    if modell.vorhanden(sensor) and all("swir2" in b["baender"] for b in bilder):
        ok = np.stack([~np.isnan(modell.stapel(b)).any(0) for b in bilder])
        p = np.stack([modell.wahrscheinlichkeit(b) for b in bilder])
        n = ok.sum(0)
        m = (p * ok[:, None]).sum(0) / np.maximum(n, 1)
        beste = m.argmax(0)
        k = {name: (n > 0) & (beste == i) for i, name in enumerate(modell.NAMEN)}
        return {"gueltig": n > 0, **k, "vegetation": k["wald"] | k["gras"] | k["acker"], "modell": True, "p": m}
    return {**modell.klassen(bilder[-1], boden), "modell": False}


def _ablegen(bild: np.ndarray, kennung: str) -> str:
    BILDER.mkdir(parents=True, exist_ok=True)
    name = f"bild_{hashlib.md5(kennung.encode()).hexdigest()[:16]}.png"
    Image.fromarray(bild).save(BILDER / name)
    for alt in sorted(BILDER.glob("bild_*.png"), key=lambda p: p.stat().st_mtime, reverse=True)[MAX_BILDER:]:
        alt.unlink(missing_ok=True)
    return f"geo/{name}"


def _neubau(alt: list[dict], neu: list[dict]) -> tuple[np.ndarray, float] | None:
    """Neubau-Modell auf jedes Bildpaar anwenden und mitteln. Nur für Sentinel-2."""
    g = modell.guete().get("neubau")
    if alt[0]["meta"]["sensor"] != "sentinel2" or not g or not (modell.ORDNER / "neubau_sentinel2.pt").exists():
        return None
    if not all("swir2" in b["baender"] for b in alt + neu):
        return None
    p = np.stack([modell.neubau(a, b) for a, b in zip(alt, neu)])
    da = ~np.isnan(p)
    return np.where(da, p, 0).sum(0) / np.maximum(da.sum(0), 1), g["schwelle"]


def auswerten(ort: dict, paar: tuple[list[dict], list[dict]]) -> dict:
    """Flächen in km², dazu Kartenbilder: Veränderung, Landbedeckung, vorher, nachher."""
    alt, neu = paar
    ka, kb = zusammen(alt, ort["boden"]), zusammen(neu, ort["boden"])
    beide = ka["gueltig"] & kb["gueltig"]
    masken = veraenderung.aus_klassen(ka, kb, beide)
    if ka["modell"] and kb["modell"]:
        # Nur zählen, wenn das Modell vorher und nachher klar verschieden urteilt. Unscharfe Ränder fallen so weg.
        def p(k, gruppe):
            return k["p"][[modell.NAMEN.index(n) for n in gruppe]].sum(0)
        gruppen = {"neu_bebaut": (["bebaut"], 1), "vegetation_neu": (["wald", "gras", "acker"], 1), "vegetation_weg": (["wald", "gras", "acker"], -1), "wasser_neu": (["wasser"], 1), "wasser_weg": (["wasser"], -1)}
        for name, (gruppe, richtung) in gruppen.items():
            masken[name] &= richtung * (p(kb, gruppe) - p(ka, gruppe)) > MIN_UNTERSCHIED
    nb = _neubau(alt, neu)
    if nb is not None:
        masken["neu_bebaut"] = beide & (nb[0] > nb[1])
        for k in masken:
            if k != "neu_bebaut":
                masken[k] &= ~masken["neu_bebaut"]
    masken = {k: veraenderung.putzen(m) for k, m in masken.items()}
    flaeche = lauf.flaeche(ort)
    n = max(int(beide.sum()), 1)

    def farbig(teile):
        bild = np.zeros((*beide.shape, 4), dtype=np.uint8)
        for maske, farbe in teile:
            bild[maske] = (*farbe, 255)
        return bild

    def echt(bild):
        rgb = indizes.echtfarben(bild["baender"])
        return np.dstack([rgb, np.where(np.isnan(bild["baender"]["rot"]), 0, 255).astype(np.uint8)])

    stand = "-".join(str(int(f.stat().st_mtime)) for f in sorted(modell.ORDNER.glob("*.pt")))  # neues Modell, neues Bild
    kennung = "_".join([stand] + [str(ort[k]) for k in ("lat", "lon", "radius_km", "boden")] + [b["meta"]["id"] for b in alt + neu])
    bilder = {"Veränderung": _ablegen(farbig([(m, veraenderung.FARBEN[k]) for k, m in masken.items()]), kennung + "v")}
    if kb["modell"]:
        bilder["Landbedeckung"] = _ablegen(farbig([(kb[k], veraenderung.LANDFARBEN[k]) for k in EINZELN]), kennung + "l")
    bilder |= {"Bild vorher": _ablegen(echt(alt[0]), kennung + "a"), "Bild nachher": _ablegen(echt(neu[-1]), kennung + "b")}
    namen = EINZELN if kb["modell"] else {"bebaut": "Bebaut oder offener Boden", "vegetation": "Vegetation", "wasser": "Wasser"}
    return {
        "von": [b["meta"]["datum"] for b in alt], "bis": [b["meta"]["datum"] for b in neu], "aufloesung": neu[0]["meta"]["aufloesung_m"], "sensor": neu[0]["meta"]["sensor"],
        "sichtbar": float(beide.mean()) * 100, "modell": kb["modell"], "neubau_modell": nb is not None,
        "flaechen": {t: {"vorher": float((ka[k] & beide).sum()) / n * flaeche, "nachher": float((kb[k] & beide).sum()) / n * flaeche} for k, t in namen.items()},
        "veraendert": {k: float(m.sum()) / n * flaeche for k, m in masken.items()},
        "ecken": satellit.ecken(ort["lat"], ort["lon"], ort["radius_km"]), "bilder": bilder,
    }
