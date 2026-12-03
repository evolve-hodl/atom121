"""Eigene trainierte Modelle anwenden. Dateien in modelle/, Entstehung und Messung in training/.

klassen()   Landbedeckung eines Bildes: Wald, Gras und Busch, Acker, Bebaut, Offener Boden, Wasser
neubau()    Wahrscheinlichkeit je Pixel, dass zwischen zwei Sentinel-2-Bildern gebaut wurde
Fehlt ein Modell (noch), nutzt die App für dieses Satellitenbild die alten Farbregeln aus analyse/indizes.py.
"""
from __future__ import annotations

import json
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np

from atom.analyse import indizes

ORDNER = Path(__file__).resolve().parent.parent / "modelle"
BAENDER = ["blau", "gruen", "rot", "nir", "swir", "swir2"]
NAMEN = ["wald", "gras", "acker", "bebaut", "offen", "wasser"]
_sperre = threading.Lock()  # Streamlit arbeitet mit mehreren Fäden, die Grafikeinheit nur mit einem


def vorhanden(sensor: str) -> bool:
    return (ORDNER / f"landbedeckung_{sensor}.pt").exists()


def guete() -> dict:
    """Gemessene Genauigkeit aller Modelle."""
    return {p.stem: json.loads(p.read_text()) for p in ORDNER.glob("*.json")}


def _geraet():
    import torch
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _gewichte(netz, datei):
    import torch
    netz.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(ORDNER / datei, map_location="cpu").items()})
    return netz.to(_geraet()).eval()


def unet():
    import segmentation_models_pytorch as smp
    return smp.Unet("resnet18", encoder_weights=None, in_channels=6, classes=6, decoder_channels=(128, 96, 64, 48, 32))


@lru_cache
def _land(sensor: str):
    return _gewichte(unet(), f"landbedeckung_{sensor}.pt")


def stapel(bild: dict) -> np.ndarray:
    return np.stack([bild["baender"][b] for b in BAENDER])


def normieren(b: np.ndarray) -> np.ndarray:
    """Wie beim Training: Reflexion auf ungefähr -1 bis 3, Lücken auf 0."""
    return np.nan_to_num((np.clip(b.astype(np.float32), -0.05, 1.2) - 0.18) / 0.15, nan=0.0)


def _rand(b: np.ndarray):
    """Auf ein Vielfaches von 32 spiegeln, damit das Netz am Rand nicht ins Leere schaut."""
    h, w = b.shape[1:]
    return np.pad(b, ((0, 0), (0, (-h) % 32), (0, (-w) % 32)), mode="reflect")[None]


def wahrscheinlichkeit(bild: dict) -> np.ndarray:
    """Klassenwahrscheinlichkeiten (6, Höhe, Breite), gemittelt über zwei Spiegelungen."""
    if "_p" not in bild:
        import torch
        b = normieren(stapel(bild))
        h, w = b.shape[1:]
        with _sperre, torch.no_grad():
            x = torch.from_numpy(_rand(b)).to(_geraet())
            n = _land(bild["meta"]["sensor"])
            p = (n(x).softmax(1) + n(x.flip(3)).softmax(1).flip(3)) / 2
            bild["_p"] = p[0, :, :h, :w].cpu().numpy()
    return bild["_p"]


def klassen(bild: dict, boden: str = "normal") -> dict:
    """Wahr/Falsch-Karte je Klasse. "vegetation" fasst Wald, Gras und Acker zusammen."""
    if not vorhanden(bild["meta"]["sensor"]) or "swir2" not in bild["baender"]:
        k = indizes.klassen(bild["baender"], boden)
        return {**k, "offen": np.zeros_like(k["bebaut"])}
    gueltig = ~np.isnan(stapel(bild)).any(0)
    beste = wahrscheinlichkeit(bild).argmax(0)
    k = {n: gueltig & (beste == i) for i, n in enumerate(NAMEN)}
    return {"gueltig": gueltig, **k, "vegetation": k["wald"] | k["gras"] | k["acker"]}


def kennzahlen(bild: dict, boden: str = "normal") -> dict:
    """Flächenanteile in Prozent der sichtbaren Pixel."""
    k = klassen(bild, boden)
    n = max(int(k["gueltig"].sum()), 1)
    aus = {f"{name}_anteil": 100 * float(m.sum()) / n for name, m in k.items() if name in (*NAMEN, "vegetation")}
    ix = indizes.indizes(bild["baender"])
    return {**aus, "ndvi_mittel": float(np.nanmean(ix["ndvi"])), "gueltig_anteil": 100 * float(k["gueltig"].mean())}


@lru_cache
def _neubau():
    import torch
    from torch import nn

    class Neubau(nn.Module):
        def __init__(self):
            super().__init__()
            self.netz = unet()
            self.kopf = nn.Sequential(nn.Conv2d(96 + 12, 48, 3, padding=1), nn.GroupNorm(8, 48), nn.ReLU(), nn.Dropout2d(0.1), nn.Conv2d(48, 1, 1))

        def merkmale(self, x):
            f = self.netz.decoder(self.netz.encoder(x))
            return f, self.netz.segmentation_head(f)

        def forward(self, a, b):
            (fa, la), (fb, lb) = self.merkmale(a), self.merkmale(b)
            return self.kopf(torch.cat([(fa - fb).abs(), fa, fb, la.softmax(1), lb.softmax(1)], 1))[:, 0]
    return _gewichte(Neubau(), "neubau_sentinel2.pt")


def neubau(alt: dict, neu: dict) -> np.ndarray:
    """Wahrscheinlichkeit für Neubau, gemittelt über vier Drehungen. Lücken in einem der Bilder sind NaN."""
    import torch
    a, b = stapel(alt), stapel(neu)
    h, w = a.shape[1:]
    with _sperre, torch.no_grad():
        x, y = (torch.from_numpy(_rand(normieren(v))).to(_geraet()) for v in (a, b))
        s = sum(torch.rot90(_neubau()(torch.rot90(x, k, (2, 3)), torch.rot90(y, k, (2, 3))).sigmoid(), -k, (1, 2)) for k in range(4)) / 4
    p = s[0, :h, :w].cpu().numpy()
    return np.where(np.isnan(a).any(0) | np.isnan(b).any(0), np.nan, p)
