"""Test dataset OSCD: load the same capture dates as Sentinel-2 L2A for every city, the way the app uses them.

OSCD (Onera Satellite Change Detection) contains 24 cities in which people marked new construction between two captures.
14 cities are meant for training and 10 for testing. This split is never mixed.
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from atom.sources import satellite as s  # noqa: E402

O = ROOT / "data/training/oscd"
IMAGE = O / "x_Images/Onera Satellite Change Detection dataset - Images"
Image.MAX_IMAGE_PIXELS = None


def city(name: str) -> str:
    target = O / f"{name}.npz"
    if target.exists():
        return f"{name}: already there"
    cm = sorted(glob.glob(f"{O}/x_*Labels/*/{name}/cm/cm.png"))[0]
    mask = np.array(Image.open(cm).convert("L")) > 127
    b = {}
    for no in (1, 2):
        file = sorted(glob.glob(f"{IMAGE}/{name}/imgs_{no}/*B04.tif"))[0]
        tile = re.search(r"T\d\d[A-Z]{3}", file)[0]
        day = re.findall(r"date_\d:\s*(\d{8})", (IMAGE / name / "dates.txt").read_text())[no - 1]
        if no == 1:
            with rasterio.open(file) as r:
                crs, limitations, form = r.crs, r.bounds, r.shape
                geo_transform = r.transform
        t = f"{day[:4]}-{day[4:6]}-{day[6:]}"
        center = rasterio.warp.transform(crs, "EPSG:4326", [(limitations.left + limitations.right) / 2], [(limitations.bottom + limitations.top) / 2])
        items = list(s.catalog().search(collections=["sentinel-2-l2a"], intersects={"type": "Point", "coordinates": [center[0][0], center[1][0]]}, datetime=f"{t}/{t}").items())
        if not items:
            return f"{name}: no L2A on {t}"
        item = sorted(items, key=lambda i: tile not in i.id)[0]
        factor, offset = s._scaling(item, "sentinel2")
        channels = []
        for asset in ("B02", "B03", "B04", "B08", "B11", "B12"):
            with rasterio.Env(**s.GDAL_ENV), rasterio.open(item.assets[asset].href) as src, WarpedVRT(src, crs=crs, transform=geo_transform, width=form[1], height=form[0], resampling=Resampling.bilinear, nodata=0) as v:
                raw = v.read(1).astype(np.float32)
            channels.append(np.where(raw == 0, np.nan, raw * factor + offset))
        with rasterio.Env(**s.GDAL_ENV), rasterio.open(item.assets["SCL"].href) as src, WarpedVRT(src, crs=crs, transform=geo_transform, width=form[1], height=form[0], resampling=Resampling.nearest, nodata=0) as v:
            b[f"scl{no}"] = v.read(1)
        b[f"image{no}"] = np.stack(channels).astype(np.float16)
        b[f"day{no}"] = t
    if mask.shape != form:
        return f"{name}: mask {mask.shape} does not match {form}"
    np.savez_compressed(target, mask=mask, **b)
    return f"{name}: {form}, {mask.mean():.1%} change, {b['day1']} to {b['day2']}"


if __name__ == "__main__":
    names = (IMAGE / "all.txt").read_text().strip().split(",")

    def safe(n):
        for _ in range(3):
            try:
                return city(n)
            except Exception as e:
                failed = repr(e)[:160]
        return f"{n}: ERROR {failed}"
    with ThreadPoolExecutor(5) as p:
        for z in p.map(safe, names):
            print(z, flush=True)
