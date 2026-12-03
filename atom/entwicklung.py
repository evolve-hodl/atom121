"""Entwicklung eines Ortes über die Jahre: eigene Messung, EU-Gebäudedaten, Nachtlicht und amtliche Zahlen an einer Stelle.

  flaechen()   eigenes Landbedeckungs-Modell auf Sentinel-2, jedes Jahr ab 2017, 10 m: bebaut, offener Boden, ...
  trend()      Änderung mit Verlässlichkeit: größer als das übliche Schwanken oder nicht?
  bericht()    alles zusammen für die Seite "Entwicklung"

Gespeichert werden nur die Klassenkarten je Jahr (daten/cache/entwicklung), nicht die Satellitenbilder.
  .venv/bin/python -m atom.entwicklung       rechnet alle Testorte durch, Fertiges wird übersprungen
"""
from __future__ import annotations

import datetime as dt
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from atom import cache, modell
from atom.quellen import acker, ghsl, nachtlicht, radar, satellit, statistik

ORTE = Path(__file__).resolve().parent.parent / "config" / "testorte.yaml"
AB = 2017
MIN_SICHTBAR = 0.85
LEER = 255


def testorte() -> list[dict]:
    return [{"boden": "normal", **o} for o in yaml.safe_load(ORTE.read_text())["orte"]]


def _pfad(ort: dict, jahr: int) -> Path:
    ordner = cache.CACHE_ORDNER / "entwicklung"
    ordner.mkdir(parents=True, exist_ok=True)
    return ordner / f"{cache.schluessel(round(ort['lat'], 4), round(ort['lon'], 4), ort['umkreis_km'], jahr)}.npz"


def klassenkarte(ort: dict, jahr: int, nur_lesen: bool = False) -> tuple[np.ndarray, str] | None:
    """Klasse je Pixel (Nummer in modell.NAMEN, 255 = verdeckt) und Aufnahmetag."""
    pfad = _pfad(ort, jahr)
    if not pfad.exists():
        if nur_lesen:
            return None
        bild = satellit.lade_bild(ort["lat"], ort["lon"], jahr, ort["umkreis_km"], "sentinel2", min_gueltig=0.97)
        if bild is None:
            return None
        gueltig = ~np.isnan(modell.stapel(bild)).any(0)
        karte = np.where(gueltig, modell.wahrscheinlichkeit(bild).argmax(0), LEER).astype(np.uint8)
        np.savez_compressed(pfad, karte=karte, tag=bild["meta"]["datum"])
    with np.load(pfad) as d:
        return d["karte"], str(d["tag"])


def flaechen(ort: dict, nur_lesen: bool = False) -> pd.DataFrame:
    """Fläche je Klasse und Jahr in km². Gezählt werden nur Pixel, die in allen benutzten Jahren sichtbar sind."""
    jahre = range(AB, dt.date.today().year + 1)
    with ThreadPoolExecutor(1 if nur_lesen else 3) as pool:
        alle = dict(zip(jahre, pool.map(lambda j: _sicher(ort, j, nur_lesen), jahre)))
    alle = {j: k for j, k in alle.items() if k is not None and (k[0] != LEER).mean() >= MIN_SICHTBAR}
    if not alle:
        return pd.DataFrame()
    stapel = np.stack([k for k, _ in alle.values()])
    da = (stapel != LEER).all(0)
    km2 = (2 * ort["umkreis_km"]) ** 2
    df = pd.DataFrame({n: (stapel[:, da] == i).mean(1) * km2 for i, n in enumerate(modell.NAMEN)}, index=list(alle))
    df["tag"] = [t for _, t in alle.values()]
    df.attrs["sichtbar"] = float(da.mean())
    return df


def _sicher(ort, jahr, nur_lesen):
    try:
        return klassenkarte(ort, jahr, nur_lesen)
    except Exception as e:
        print(f"[entwicklung] {ort['name']} {jahr}: {e!r}", flush=True)
        return None


def trend(s: pd.Series, mindestens: float = 0.0) -> dict | None:
    """Änderung zwischen Anfang und Ende einer Jahresreihe und ob sie aus dem üblichen Schwanken herausragt.

    Gerade nach Theil-Sen (Median aller Steigungen), damit ein schlechtes Jahr nicht alles kippt.
    schwankung = typischer Abstand der Einzeljahre von der Geraden. deutlich = Änderung mindestens dreimal so groß.
    `mindestens`: kleinere Änderungen gelten nie als deutlich (gleiche Einheit wie die Reihe).
    """
    s = s.dropna().astype(float)
    if len(s) < 4:
        return None
    x, y = s.index.to_numpy(float), s.to_numpy()
    i, j = np.triu_indices(len(x), 1)
    steigung = float(np.median((y[j] - y[i]) / (x[j] - x[i])))
    achse = float(np.median(y - steigung * x))
    schwankung = float(1.4826 * np.median(np.abs(y - steigung * x - achse)))
    von, bis = achse + steigung * x[0], achse + steigung * x[-1]
    aenderung = bis - von
    return {"von_jahr": int(x[0]), "bis_jahr": int(x[-1]), "von": von, "bis": bis, "aenderung": aenderung, "prozent": 100 * aenderung / von if von > 1e-9 else None,
            "pro_jahr_prozent": 100 * ((bis / von) ** (1 / (x[-1] - x[0])) - 1) if von > 1e-9 and bis > 1e-9 else None, "schwankung": schwankung,
            "deutlich": abs(aenderung) > 3 * schwankung and abs(aenderung) >= mindestens, "jahre": len(s)}


def wetter_jahre(ort: dict) -> pd.DataFrame:
    """Je volles Jahr: Regen (mm) und mittlere Tageshöchsttemperatur (°C), NASA POWER, rund 50 km genau."""
    w = acker.wetter(round(ort["lat"], 2), round(ort["lon"], 2))
    g = w.groupby(w.index.year)
    df = pd.DataFrame({"regen": g["regen"].sum(min_count=350), "tmax": g["tmax"].mean()})
    return df[g["regen"].count() >= 350]


def bericht(ort: dict, nur_lesen: bool = False) -> dict:
    """Alle Reihen eines Ortes. Fällt eine Quelle aus, fehlt nur sie."""
    aus = {"ort": ort, "fehlt": []}
    for name, laden in (("flaechen", lambda: flaechen(ort, nur_lesen)), ("gebaeude", lambda: ghsl.reihe(ort)), ("nachtlicht", lambda: nachtlicht.reihe(ort)), ("amtlich", lambda: statistik.fuer_ort(ort)),
                        ("radar", lambda: radar.radar_reihe(ort)), ("waerme", lambda: radar.waerme_reihe(ort)), ("wetter", lambda: wetter_jahre(ort))):
        try:
            aus[name] = laden()
        except Exception as e:
            print(f"[entwicklung] {ort['name']} {name}: {e!r}", flush=True)
            aus[name] = None
            aus["fehlt"].append(name)
    return aus


if __name__ == "__main__":
    import sys
    if "radar" in sys.argv:  # Radar, Wärme und Wetter
        for o in testorte():
            for name, laden in (("Radar", radar.radar_reihe), ("Wärme", radar.waerme_reihe), ("Wetter", wetter_jahre)):
                try:
                    print(o["name"], name, f"{len(laden(o))} Jahre", flush=True)
                except Exception as e:
                    print(o["name"], name, repr(e), flush=True)
        sys.exit()
    if "nachtlicht" in sys.argv:  # der Dienst begrenzt die Abrufe pro Minute, deshalb mehrere Durchgänge mit Pause
        import time
        for durchgang in range(12):
            offen = []
            for o in testorte():
                try:
                    nachtlicht.reihe(o)
                except Exception:
                    offen.append(o["name"])
            print(f"Nachtlicht, Durchgang {durchgang + 1}: {len(offen)} Orte unvollständig", flush=True)
            if not offen:
                break
            time.sleep(60)
        sys.exit()
    if "gebaeude" in sys.argv:  # nur die langsamen EU-Daten, kann nebenher laufen
        for o in testorte():
            try:
                print(o["name"], ghsl.reihe(o).round(2).to_dict("index"), flush=True)
            except Exception as e:
                print(o["name"], repr(e), flush=True)
        sys.exit()
    for o in testorte():
        f = flaechen(o)
        t = trend(f["bebaut"]) if len(f) else None
        print(o["name"], f"{len(f)} Jahre", {k: round(float(v), 2) for k, v in (t or {}).items() if v is not None}, flush=True)
