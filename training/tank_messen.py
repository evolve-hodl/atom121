"""Tank-Erkennung in Häfen messen, die kein Modell beim Lernen gesehen hat, und Verfahren vergleichen.

Die Schwelle wird auf dem Prüfstreifen von Antwerpen und Hamburg gewählt, nie auf den Testhäfen.
Vergleich mit OpenStreetMap: Was dort fehlt, zählt hier als Fehlalarm. Die Präzision ist deshalb eher zu niedrig angegeben.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import rasterio

W = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(W), str(W / "training")]
import tank_daten as t  # noqa: E402
from atom import tanks  # noqa: E402

PIXEL = 0.6


def iou(a, b) -> float:
    o = np.floor(np.minimum(a.min(0), b.min(0))) - 2
    n = np.ceil(np.maximum(a.max(0), b.max(0)) - o).astype(int) + 3
    m = [cv2.fillPoly(np.zeros(n[::-1], np.uint8), [np.round(u - o).astype(np.int32)], 1) for u in (a, b)]
    return (m[0] & m[1]).sum() / max((m[0] | m[1]).sum(), 1)


def vergleichen(funde, soll, grenze=0.5) -> dict:
    frei, treffer, paare = set(range(len(soll))), 0, []
    mitten = np.array([s.mean(0) for s in soll]).reshape(-1, 2)
    fehl = []
    for f in sorted(funde, key=lambda x: -x["sicherheit"]):
        nah = [i for i in np.argsort(np.abs(mitten - f["umriss"].mean(0)).sum(1))[:4] if i in frei] if len(soll) else []
        w = [(iou(f["umriss"], soll[i]), i) for i in nah]
        if w and max(w)[0] >= grenze:
            q, i = max(w)
            frei.remove(i)
            treffer += 1
            d = [np.sqrt(4 * cv2.contourArea(u.astype(np.float32)) / np.pi) * PIXEL for u in (f["umriss"], soll[i])]
            paare.append((q, abs(d[0] - d[1])))
        else:
            fehl.append(f)
    return {"treffer": treffer, "fehlalarm": len(funde) - treffer, "verpasst": len(frei), "paare": paare, "fehlliste": fehl}


def fassen(e: list[dict]) -> dict:
    tp, fp, fn = (sum(x[k] for x in e) for k in ("treffer", "fehlalarm", "verpasst"))
    p = [q for x in e for q in x["paare"]]
    a, b = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"praezision": round(a, 3), "gefunden": round(b, 3), "f1": round(2 * a * b / max(a + b, 1e-9), 3),
            "deckung_iou": round(float(np.mean([q for q, _ in p])), 3) if p else 0, "durchmesserfehler_m": round(float(np.median([d for _, d in p])), 2) if p else 0, "tanks": tp + fn}


def sichtbar(u, bild) -> bool:
    x, y = np.round(u.mean(0)).astype(int)
    return 40 < x < bild.shape[1] - 40 and 40 < y < bild.shape[0] - 40 and (bild[y - 30:y + 30, x - 30:x + 30] > 0).mean() > 0.95


if __name__ == "__main__":
    val = [(cv2.imread(str(p), 0), [np.array(z.split()[1:], float).reshape(-1, 2) * 640 for z in (t.Z / f"yolo/labels/val/{p.stem}.txt").read_text().splitlines()])
           for p in sorted((t.Z / "yolo/images/val").glob("*.png"))]
    ergebnis = {}
    for v in tanks.VERFAHREN:
        funde = [[{"sicherheit": c, "umriss": u} for c, _, u in tanks.VERFAHREN[v](b, 0.1)] for b, _ in val]
        kurve = {s: fassen([vergleichen([f for f in fs if f["sicherheit"] >= s], so) for fs, (_, so) in zip(funde, val)]) for s in np.round(np.arange(0.15, 0.9, 0.05), 2)}
        s = max(kurve, key=lambda k: kurve[k]["f1"])
        print(v, "Schwelle", s, "Prüfstreifen", kurve[s], flush=True)
        ergebnis[v] = {"schwelle": float(s), "pruefstreifen": kurve[s], "test": {}}
    alle = {v: [] for v in ergebnis}
    for hafen in t.TEST:
        teil = {v: [] for v in ergebnis}
        for p in sorted(t.Z.glob(f"{hafen}_*.tif")):
            with rasterio.open(p) as q:
                bild = tanks.strecken(q.read(1))
                soll = [u for u in t.tanks(hafen, q) if sichtbar(u, bild)]
            for v in ergebnis:
                funde = [f for f in tanks.finden(bild, v, ergebnis[v]["schwelle"]) if np.sqrt(4 * cv2.contourArea(f["umriss"].astype(np.float32)) / np.pi) * PIXEL >= t.MIN_DURCHMESSER and sichtbar(f["umriss"], bild)]
                r = vergleichen(funde, soll)
                teil[v].append(r)
                if v == "kombiniert":
                    np.save(t.Z / f"fehl_{p.stem}.npy", np.array([f["umriss"].mean(0) for f in r["fehlliste"]]))
        for v in ergebnis:
            ergebnis[v]["test"][hafen] = fassen(teil[v])
            alle[v] += teil[v]
            print("TEST", hafen, v, ergebnis[v]["test"][hafen], flush=True)
    for v in ergebnis:
        ergebnis[v]["gesamt"] = fassen(alle[v])
        print("TEST Gesamt", v, ergebnis[v]["gesamt"], flush=True)
    (W / "modelle/tanks.json").write_text(json.dumps(ergebnis, indent=1))
