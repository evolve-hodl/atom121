"""Alle Daten für die Ackerbau-Auswertung laden (Regionen aus config/ackerbau.yaml, dazu die Staaten für das Ertragsmodell).

Unterbrechbar: Jede fertige Reihe liegt in daten/cache/acker/ und wird beim nächsten Mal übersprungen.
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

W = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(W))
from atom.analyse import ertrag  # noqa: E402
from atom.quellen import acker  # noqa: E402


def sicher(name, f, *a):
    for i in range(3):
        try:
            f(*a)
            return f"{name}: ok"
        except Exception as e:
            fehler = repr(e)[:150]
            time.sleep(5 * (i + 1))
    return f"{name}: FEHLER {fehler}"


if __name__ == "__main__":
    jobs = []
    for r in yaml.safe_load((W / "config/ackerbau.yaml").read_text())["regionen"]:
        n = acker.provinz_nummer(r["land"], r["suche"]) if r.get("suche") else r["provinz"]
        jobs += [(f"Pflanzen {r['name']}", acker.pflanzen, r["land"], n, r["frucht"]), (f"Wetter {r['name']}", acker.wetter, *r["punkt"])]
    for k, m in ertrag.MAERKTE.items():
        for st, s in m["staaten"].items():
            jobs.append((f"Pflanzen {k} {st}", acker.pflanzen, m["land"], s[0], m["maske"]))
            jobs += [(f"Wetter {k} {st}", acker.wetter, *p) for p in ertrag.punkte(s)]
    jobs = list({j[1:]: j for j in jobs}.values())
    print(len(jobs), "Reihen", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(5) as p:
        for i, z in enumerate(p.map(lambda j: sicher(*j), jobs), 1):
            if "FEHLER" in z or i % 25 == 0:
                print(i, f"{time.time() - t0:.0f}s", z, flush=True)
    for k in ("mais", "soja"):
        print(k, len(acker.usda(k)))
    print("ibge", len(acker.ibge()), "fertig")
