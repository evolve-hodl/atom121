"""Trainingsdaten für das Landbedeckungs-Modell: Satellitenbilder aus aller Welt plus ESA WorldCover 2021 als Lösung.

WorldCover ist selbst ein Modellergebnis (laut ESA rund 77 % richtig), aber weltweit und mit 10 m Auflösung.
Orte im Umkreis von 60 km um Teststädte und eigene Orte werden ausgelassen, damit die Prüfung fair bleibt.
"""
import datetime as dt
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform

WURZEL = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WURZEL))
from atom import watchlist  # noqa: E402
from atom.quellen import satellit as s  # noqa: E402

ZIEL = WURZEL / "daten/training/landbedeckung"
STAEDTE = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_populated_places_simple.geojson"
TABU = [(-15.8, -47.9), (43.6, 3.9), (42.8, 13.1), (-22.9, -43.2), (48.7, 2.2), (39.5, -0.4), (25.2, 55.3), (36.2, -115.1), (45.5, 9.2), (29.6, 106.5)]
PIX = {"sentinel2": (320, 10), "landsat": (160, 30)}
BAND6 = {"sentinel2": ["B02", "B03", "B04", "B08", "B11", "B12"], "landsat": ["blue", "green", "red", "nir08", "swir16", "swir22"]}


def abstand(a, b):
    return 111 * np.hypot(a[0] - b[0], (a[1] - b[1]) * np.cos(np.radians(a[0])))


def orte(anzahl: int = 330) -> list[tuple[float, float]]:
    z = np.random.default_rng(7)
    tabu = TABU + [(o["lat"], o["lon"]) for o in watchlist.lade_orte()]
    st = [f["geometry"]["coordinates"][::-1] for f in requests.get(STAEDTE, timeout=60).json()["features"]]
    aus = []
    while len(aus) < anzahl:
        la, lo = st[z.integers(len(st))]
        km = z.uniform(2, 12) if z.random() < 0.6 else z.uniform(20, 90)  # 60 % Stadtrand, 40 % Land
        w = z.uniform(0, 2 * np.pi)
        p = (la + km / 111 * np.sin(w), lo + km / 111 / np.cos(np.radians(la)) * np.cos(w))
        if abs(p[0]) < 62 and all(abstand(p, t) > 60 for t in tabu):
            aus.append((round(p[0], 4), round(p[1], 4)))
    return aus


def orte_gemaessigt(anzahl: int = 220) -> list[tuple[float, float]]:
    """Zusatz: Wald- und Ackerland in Mittel- und Nordeuropa, Russland, Nordamerika und Nordostasien.

    Anlass: Das Modell hielt Kiefernwald in Brandenburg für Acker. Die Expertenkarten enthalten aus Mitteleuropa nur rund 70 Orte.
    Der Raum um die eigenen Orte (60 km, also auch Berlin-Grünheide) bleibt ausgespart und dient weiter als Prüfung.
    """
    z = np.random.default_rng(21)
    tabu = TABU + [(o["lat"], o["lon"]) for o in watchlist.lade_orte()]
    st = [f["geometry"]["coordinates"][::-1] for f in requests.get(STAEDTE, timeout=60).json()["features"]]
    europa = [p for p in st if 44 < p[0] < 61 and -9 < p[1] < 42]
    rest = [p for p in st if 38 < p[0] < 61 and (p[1] < -60 or 42 <= p[1] < 140)]
    aus = []
    while len(aus) < anzahl:
        g = europa if z.random() < 0.65 else rest
        la, lo = g[z.integers(len(g))]
        km, w = z.uniform(5, 110), z.uniform(0, 2 * np.pi)
        p = (la + km / 111 * np.sin(w), lo + km / 111 / np.cos(np.radians(la)) * np.cos(w))
        if p[0] < 62 and all(abstand(p, t) > 60 for t in tabu):
            aus.append((round(p[0], 4), round(p[1], 4)))
    return aus


def lies(href, crs, trafo, n, methode):
    with rasterio.Env(**s.GDAL_ENV), rasterio.open(href) as src, WarpedVRT(src, crs=crs, transform=trafo, width=n, height=n, resampling=methode, nodata=0) as v:
        return v.read(1)


def laden(nr: int, lat: float, lon: float) -> str:
    ziel = ZIEL / f"{nr:04d}.npz"
    if ziel.exists():
        return "da"
    crs = s._gitter(lat, lon)
    x, y = (v[0] for v in transform("EPSG:4326", crs, [lon], [lat]))
    punkt = {"type": "Point", "coordinates": [lon, lat]}
    wc = [i for i in s.katalog().search(collections=["esa-worldcover"], intersects=punkt).items() if "2021" in i.id]
    if not wc:
        return "kein WorldCover"
    aus = {"lat": lat, "lon": lon}
    for sensor, (n, m) in PIX.items():
        trafo = from_origin(round(x / m) * m - n * m / 2, round(y / m) * m + n * m / 2, m, m)
        karte = lies(wc[0].assets["map"].href, crs, trafo, n, Resampling.nearest if m == 10 else Resampling.mode)
        if (karte == 80).mean() > 0.9 or (karte == 0).mean() > 0.2:
            return "nur Wasser"
        aus[f"{sensor}_karte"] = karte
        k = 0
        for zeit in ("2021-01-01/2021-05-31", "2021-06-01/2021-09-30", "2021-10-01/2021-12-31"):
            for item in s.finde_szenen(lat, lon, None, sensor, max_wolken=25, zeit=zeit)[:2]:
                if sensor == "landsat" and item.properties["platform"] == "landsat-7":
                    continue
                maske = s._maske_ungueltig(lies(item.assets[s.SENSOREN[sensor]["maske"]].href, crs, trafo, n, Resampling.nearest), sensor)
                if maske.mean() > 0.15:
                    continue
                f, o = s._skalierung(item, sensor)
                b = np.stack([lies(item.assets[a].href, crs, trafo, n, Resampling.bilinear).astype(np.float32) for a in BAND6[sensor]])
                aus[f"{sensor}_{k}"] = np.where(maske | (b == 0).any(0), np.nan, b * f + o).astype(np.float16)
                k += 1
                break
        if k == 0:
            return f"keine Bilder {sensor}"
    np.savez_compressed(ziel, **aus)
    return "ok"


if __name__ == "__main__":
    ZIEL.mkdir(parents=True, exist_ok=True)
    zusatz = len(sys.argv) > 1 and sys.argv[1] == "gemaessigt"
    liste = orte_gemaessigt() if zusatz else orte()

    def sicher(a):
        for _ in range(2):
            try:
                return laden(*a)
            except Exception as e:
                f = repr(e)[:90]
        return f
    with ThreadPoolExecutor(12) as p:
        for i, e in enumerate(p.map(sicher, [(i + (1000 if zusatz else 0), *o) for i, o in enumerate(liste)])):
            if e != "ok" or i % 25 == 0:
                print(dt.datetime.now().strftime("%H:%M"), i, e, flush=True)
    print("fertig", len(list(ZIEL.glob("*.npz"))))
