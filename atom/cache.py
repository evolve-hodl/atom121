"""Einfacher Datei-Cache, damit Bilder nur einmal aus dem Internet geladen werden.

Gespeichert wird unter daten/cache/. Den Ordner kann man jederzeit löschen.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

CACHE_ORDNER = Path(__file__).resolve().parent.parent / "daten" / "cache"


def schluessel(*teile) -> str:
    text = "_".join(str(t) for t in teile)
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", text)


def _pfad(bereich: str, key: str, endung: str) -> Path:
    ordner = CACHE_ORDNER / bereich
    ordner.mkdir(parents=True, exist_ok=True)
    return ordner / f"{key}.{endung}"


def bild_laden(key: str) -> dict | None:
    pfad = _pfad("bilder", key, "npz")
    if not pfad.exists():
        return None
    with np.load(pfad, allow_pickle=False) as d:
        meta = json.loads(str(d["meta"]))
        if meta.get("leer"):
            return {"leer": True}
        baender = {k[2:]: d[k] for k in d.files if k.startswith("b_")}
    return {"baender": baender, "meta": meta}


def bild_speichern(key: str, bild: dict | None) -> None:
    pfad = _pfad("bilder", key, "npz")
    if bild is None:  # merken, dass es für dieses Jahr nichts gibt
        np.savez_compressed(pfad, meta=json.dumps({"leer": True}))
        return
    arrays = {f"b_{k}": v.astype(np.float32) for k, v in bild["baender"].items()}
    np.savez_compressed(pfad, meta=json.dumps(bild["meta"]), **arrays)


def bild_auffrischen(key: str, bild: dict, lat: float, lon: float) -> dict:
    """Gespeichertes Bild um neu hinzugekommene Bänder ergänzen. Ohne Internet bleibt es, wie es ist."""
    from atom.quellen import satellit
    try:
        if satellit.ergaenzen(bild, lat, lon):
            bild_speichern(key, bild)
    except Exception as e:
        print(f"[cache] {key}: {e!r}")
    return bild


def sammeln(bereich: str, key: str, aufgaben: dict, parallel: int = 4, versuche: int = 4) -> dict:
    """Viele kleine Abrufe ausführen und jedes Ergebnis sofort merken: {Name: Funktion ohne Argumente} -> {Name: Ergebnis}.

    Netzfehler werden wiederholt. Klappt einer gar nicht, bleiben die anderen gespeichert und beim nächsten Mal fehlt nur er.
    """
    import time
    from concurrent.futures import ThreadPoolExecutor

    def mit_wiederholung(f):
        for v in range(versuche):
            try:
                return f()
            except Exception:
                if v == versuche - 1:
                    raise
                time.sleep(3 + 5 * v)
    d = json_laden(bereich, key) or {}
    offen = {n: f for n, f in aufgaben.items() if n not in d}
    fehler = None
    if offen:
        with ThreadPoolExecutor(parallel) as pool:
            for n, auftrag in {n: pool.submit(mit_wiederholung, f) for n, f in offen.items()}.items():
                try:
                    d[n] = auftrag.result()
                    json_speichern(bereich, key, d)
                except Exception as e:
                    fehler = e
        if fehler:
            raise RuntimeError(f"{bereich} {key}: {sum(n not in d for n in aufgaben)} von {len(aufgaben)} Abrufen fehlen") from fehler
    return {n: d[n] for n in aufgaben}


def json_laden(bereich: str, key: str):
    pfad = _pfad(bereich, key, "json")
    return json.loads(pfad.read_text()) if pfad.exists() else None


def json_speichern(bereich: str, key: str, daten) -> None:
    _pfad(bereich, key, "json").write_text(json.dumps(daten, ensure_ascii=False, indent=1))
