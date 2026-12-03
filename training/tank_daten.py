"""Aus Umbra-Radarbildern und OpenStreetMap-Umrissen Trainingskacheln für die Tank-Erkennung machen."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import rasterio
from rasterio.warp import transform

WURZEL = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WURZEL))
from atom.tanks import strecken  # noqa: E402

Z = WURZEL / "daten/training/tanks"
KACHEL, SCHRITT = 640, 480
MIN_DURCHMESSER = 12.0  # Meter, kleinere Behälter sind im 0,6-m-Radarbild kaum von Rohrleitungen zu trennen
TRAIN, VAL, TEST = ["Antwerp", "Hamburg"], 0.15, ["Rotterdam", "Jebel"]


def tanks(hafen: str, bild) -> list[np.ndarray]:
    """Umrisse in Pixelkoordinaten, mit der Lagekorrektur dieses Bildes (siehe tank_lage.py)."""
    lage = json.loads((Z / "lage.json").read_text())[Path(bild.name).stem]
    return [u + [lage["dx"], lage["dy"]] for u in tanks_roh(hafen, bild)]


def tanks_roh(hafen: str, bild) -> list[np.ndarray]:
    """Umrisse so, wie sie laut Karte liegen müssten."""
    aus = []
    for t in json.loads((Z / f"{hafen}_osm.json").read_text())["tanks"]:
        x, y = transform("EPSG:4326", bild.crs, [p["lon"] for p in t["geometry"]], [p["lat"] for p in t["geometry"]])
        if ((max(x) - min(x)) + (max(y) - min(y))) / 2 >= MIN_DURCHMESSER:
            s, z = ~bild.transform * (np.array(x), np.array(y))
            u = np.stack([s, z], 1)
            f, l = cv2.contourArea(u.astype(np.float32)), cv2.arcLength(u.astype(np.float32), True)
            if l and 4 * np.pi * f / l**2 > 0.82:  # nur runde Behälter, keine Becken und Gebäude
                aus.append(u)
    return aus


def in_kachel(umrisse, x0, y0, n=KACHEL):
    """Umrisse, die zu mindestens 60 % in der Kachel liegen."""
    aus = []
    for u in umrisse:
        v = u - [x0, y0]
        if v.max(0).min() < 0 or v.min(0).max() > n:
            continue
        g = cv2.contourArea(v.astype(np.float32))
        w = np.clip(v, 0, n - 1)
        if g > 0 and cv2.contourArea(w.astype(np.float32)) > 0.6 * g:
            aus.append(w)
    return aus


if __name__ == "__main__":
    aus = Z / "yolo"
    z = np.random.default_rng(3)
    zahl = {"train": [0, 0], "val": [0, 0]}
    for teil in zahl:
        (aus / f"images/{teil}").mkdir(parents=True, exist_ok=True)
        (aus / f"labels/{teil}").mkdir(parents=True, exist_ok=True)
    for pfad in sorted(Z.glob("*.tif")):
        hafen = pfad.name.split("_")[0]
        if hafen not in TRAIN:
            continue
        with rasterio.open(pfad) as s:
            bild, umrisse = strecken(s.read(1)), tanks(hafen, s)
        for y0 in range(0, bild.shape[0] - KACHEL, SCHRITT):
            for x0 in range(0, bild.shape[1] - KACHEL, SCHRITT):
                k = bild[y0:y0 + KACHEL, x0:x0 + KACHEL]
                if (k > 0).mean() < 0.9:
                    continue
                u = in_kachel(umrisse, x0, y0)
                if not u and z.random() > 0.12:  # einige leere Kacheln behalten, damit das Modell auch Nein sagen lernt
                    continue
                # Prüfteil nach Ort, nicht nach Aufnahme: ein fester Streifen des Hafens
                teil = "val" if (y0 // SCHRITT) % 7 == 3 else "train"
                name = f"{pfad.stem}_{y0}_{x0}"
                cv2.imwrite(str(aus / f"images/{teil}/{name}.png"), np.repeat(k[..., None], 3, 2))
                (aus / f"labels/{teil}/{name}.txt").write_text("\n".join("0 " + " ".join(f"{v:.5f}" for v in (w / KACHEL).ravel()) for w in u))
                zahl[teil][0] += 1
                zahl[teil][1] += len(u)
    (aus / "daten.yaml").write_text(f"path: {aus}\ntrain: images/train\nval: images/val\nnames:\n  0: tank\n")
    print("Kacheln und Tanks", zahl)
