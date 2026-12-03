"""Prüfdatensatz OSCD: für jede Stadt dieselben Aufnahmetage als Sentinel-2 L2A laden, so wie die App sie nutzt.

OSCD (Onera Satellite Change Detection) enthält 24 Städte, in denen Menschen Neubau zwischen zwei Aufnahmen markiert haben.
14 Städte sind zum Trainieren, 10 zum Testen vorgesehen. Diese Aufteilung wird nie vermischt.
"""
import glob
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

WURZEL = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WURZEL))
from atom.quellen import satellit as s  # noqa: E402

O = WURZEL / "daten/training/oscd"
BILD = O / "x_Images/Onera Satellite Change Detection dataset - Images"
Image.MAX_IMAGE_PIXELS = None


def stadt(name: str) -> str:
    ziel = O / f"{name}.npz"
    if ziel.exists():
        return f"{name}: vorhanden"
    cm = sorted(glob.glob(f"{O}/x_*Labels/*/{name}/cm/cm.png"))[0]
    maske = np.array(Image.open(cm).convert("L")) > 127
    b = {}
    for nr in (1, 2):
        datei = sorted(glob.glob(f"{BILD}/{name}/imgs_{nr}/*B04.tif"))[0]
        kachel = re.search(r"T\d\d[A-Z]{3}", datei)[0]
        tag = re.findall(r"date_\d:\s*(\d{8})", (BILD / name / "dates.txt").read_text())[nr - 1]
        if nr == 1:
            with rasterio.open(datei) as r:
                crs, grenzen, form = r.crs, r.bounds, r.shape
                trafo = r.transform
        t = f"{tag[:4]}-{tag[4:6]}-{tag[6:]}"
        mitte = rasterio.warp.transform(crs, "EPSG:4326", [(grenzen.left + grenzen.right) / 2], [(grenzen.bottom + grenzen.top) / 2])
        items = list(s.katalog().search(collections=["sentinel-2-l2a"], intersects={"type": "Point", "coordinates": [mitte[0][0], mitte[1][0]]}, datetime=f"{t}/{t}").items())
        if not items:
            return f"{name}: kein L2A am {t}"
        item = sorted(items, key=lambda i: kachel not in i.id)[0]
        faktor, offset = s._skalierung(item, "sentinel2")
        kanaele = []
        for asset in ("B02", "B03", "B04", "B08", "B11", "B12"):
            with rasterio.Env(**s.GDAL_ENV), rasterio.open(item.assets[asset].href) as src, WarpedVRT(src, crs=crs, transform=trafo, width=form[1], height=form[0], resampling=Resampling.bilinear, nodata=0) as v:
                roh = v.read(1).astype(np.float32)
            kanaele.append(np.where(roh == 0, np.nan, roh * faktor + offset))
        with rasterio.Env(**s.GDAL_ENV), rasterio.open(item.assets["SCL"].href) as src, WarpedVRT(src, crs=crs, transform=trafo, width=form[1], height=form[0], resampling=Resampling.nearest, nodata=0) as v:
            b[f"scl{nr}"] = v.read(1)
        b[f"bild{nr}"] = np.stack(kanaele).astype(np.float16)
        b[f"tag{nr}"] = t
    if maske.shape != form:
        return f"{name}: Maske {maske.shape} passt nicht zu {form}"
    np.savez_compressed(ziel, maske=maske, **b)
    return f"{name}: {form}, {maske.mean():.1%} Veränderung, {b['tag1']} bis {b['tag2']}"


if __name__ == "__main__":
    namen = (BILD / "all.txt").read_text().strip().split(",")

    def sicher(n):
        for _ in range(3):
            try:
                return stadt(n)
            except Exception as e:
                fehler = repr(e)[:160]
        return f"{n}: FEHLER {fehler}"
    with ThreadPoolExecutor(5) as p:
        for z in p.map(sicher, namen):
            print(z, flush=True)
