"""Jedes Radarbild auf die Karte ausrichten.

Die Umbra-Bilder liegen je nach Aufnahmewinkel und Geländehöhe um einige bis einige Dutzend Meter verschoben.
Gesucht wird die eine Verschiebung je Bild, bei der die kartierten Tankumrisse am besten auf das Bild passen:
helle Kante auf dem Rand, dunkles Dach innen. Berechnet über alle Tanks gleichzeitig (Kreuzkorrelation).
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import rasterio
from scipy.fft import irfft2, rfft2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tank_daten as t  # noqa: E402

MAX = 90  # Pixel, also 54 m


def verschiebung(bild: np.ndarray, umrisse: list[np.ndarray]) -> dict:
    g = cv2.GaussianBlur(bild.astype(np.float32), (0, 0), 2.0)
    g -= cv2.GaussianBlur(g, (0, 0), 40)  # großflächige Helligkeit herausnehmen
    rand, innen = np.zeros(bild.shape, np.float32), np.zeros(bild.shape, np.float32)
    for u in umrisse:
        p = [np.round(u).astype(np.int32)]
        cv2.fillPoly(innen, p, 1.0)
        cv2.polylines(rand, p, True, 1.0, 4)
    innen[rand > 0] = 0
    muster = rand / max(rand.sum(), 1) - innen / max(innen.sum(), 1)
    k = irfft2(rfft2(g) * np.conj(rfft2(muster)), s=g.shape)
    i = np.r_[-MAX:MAX + 1]
    feld = k[np.ix_(i, i)]
    y, x = np.unravel_index(feld.argmax(), feld.shape)
    zweit = feld.copy()
    zweit[max(0, y - 12):y + 13, max(0, x - 12):x + 13] = -np.inf
    return {"dx": int(i[x]), "dy": int(i[y]), "guete": float(feld.max() / feld.std()), "vorher": float(feld[MAX, MAX] / feld.std()), "zweitbeste": float(zweit.max() / feld.std())}


if __name__ == "__main__":
    aus = {}
    for p in sorted(t.Z.glob("*.tif")):
        with rasterio.open(p) as s:
            bild, u = t.strecken(s.read(1)), t.tanks_roh(p.name.split("_")[0], s)
        u = [x for x in u if (x.min(0) > 100).all() and x[:, 0].max() < bild.shape[1] - 100 and x[:, 1].max() < bild.shape[0] - 100 and bild[int(x[:, 1].mean()), int(x[:, 0].mean())] > 0]
        aus[p.stem] = v = verschiebung(bild, u)
        print(p.stem, len(u), {k: round(w, 1) for k, w in v.items()}, flush=True)
    (t.Z / "lage.json").write_text(json.dumps(aus, indent=1))
