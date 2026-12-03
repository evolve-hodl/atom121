"""Umbra-Radarbilder (Open Data, CC BY 4.0) für die Tank-Erkennung laden und auf ein gemeinsames Gitter bringen.

Lösung sind die Tankumrisse aus OpenStreetMap. Aufteilung nach HÄFEN, nicht nach Bildern:
  Training   Antwerpen, Hamburg
  Prüfung    Rotterdam, Jebel Ali (sieht das Modell nie beim Lernen)
"""
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject, transform_bounds

WURZEL = Path(__file__).resolve().parent.parent
Z = WURZEL / "daten/training/tanks"
URL = "/vsicurl/https://umbra-open-data-catalog.s3.us-west-2.amazonaws.com/"
AUFLOESUNG = 0.6
ANZAHL = {"Antwerp": 7, "Hamburg": 7, "Rotterdam": 4, "Newark": 2, "Jebel": 3}
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="120", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="3",
                  VSI_CACHE="TRUE", GDAL_CACHEMAX="1024", CPL_VSIL_CURL_CHUNK_SIZE="1048576")


def laden(auftrag) -> str:
    hafen, adresse, grenzen = auftrag
    tag = re.search(r"(\d{4}-\d\d-\d\d-\d\d-\d\d-\d\d)", adresse.split("/")[-1])[1]
    ziel = Z / f"{hafen}_{tag}.tif"
    if ziel.exists():
        return f"{ziel.name} da"
    crs = f"EPSG:{32600 + int((grenzen[0] + 180) // 6) + 1}"
    x0, y0, x1, y1 = transform_bounds("EPSG:4326", crs, *grenzen)
    b, h = int((x1 - x0) / AUFLOESUNG), int((y1 - y0) / AUFLOESUNG)
    trafo = from_origin(x0, y1, AUFLOESUNG, AUFLOESUNG)
    # Erst die halb aufgelöste Fassung am Stück laden, dann im Speicher drehen. Direktes Umrechnen lädt dieselben Teile mehrfach.
    with rasterio.open(URL + quote(adresse), overview_level=0) as q:
        roh, lage, quelle = q.read(1), q.transform, q.crs
    bild = np.zeros((h, b), np.uint8)
    reproject(roh, bild, src_transform=lage, src_crs=quelle, dst_transform=trafo, dst_crs=crs, resampling=Resampling.average, src_nodata=0, dst_nodata=0, num_threads=4)
    tmp = ziel.with_suffix(".teil")
    with rasterio.open(tmp, "w", driver="GTiff", width=b, height=h, count=1, dtype="uint8", crs=crs, transform=trafo, nodata=0, compress="deflate", tiled=True) as d:
        d.write(bild, 1)
    tmp.rename(ziel)
    return f"{ziel.name} {bild.shape} belegt {(bild > 0).mean():.0%}"


if __name__ == "__main__":
    liste = []
    for hafen, n in ANZAHL.items():
        d = json.loads((Z / f"{hafen}_osm.json").read_text())
        # über die Zeit verteilte Aufnahmen
        b = sorted(d["bilder"], key=lambda k: k.split("/")[-1])
        liste += [(hafen, b[i], d["grenzen"]) for i in np.linspace(0, len(b) - 1, n).astype(int)]
    nur = sys.argv[1:]

    def sicher(a):
        for _ in range(3):
            try:
                return laden(a)
            except Exception as e:
                f = repr(e)[:150]
        return f"FEHLER {a[0]} {f}"
    with ThreadPoolExecutor(3) as p:
        for z in p.map(sicher, [l for l in liste if not nur or l[0] in nur]):
            print(z, flush=True)
