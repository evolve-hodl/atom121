"""Load Umbra radar images (open data, CC BY 4.0) for tank detection and bring them onto a common grid.

The targets are tank outlines from OpenStreetMap. The split is by PORT, not by image:
  training     Antwerp, Hamburg
  evaluation   Rotterdam, Jebel Ali (never seen by the model during training)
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

ROOT = Path(__file__).resolve().parent.parent
Z = ROOT / "data/training/tanks"
URL = "/vsicurl/https://umbra-open-data-catalog.s3.us-west-2.amazonaws.com/"
RESOLUTION = 0.6
COUNT = {"Antwerp": 7, "Hamburg": 7, "Rotterdam": 4, "Newark": 2, "Jebel": 3}
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="120", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="3",
                  VSI_CACHE="TRUE", GDAL_CACHEMAX="1024", CPL_VSIL_CURL_CHUNK_SIZE="1048576")


def load(future) -> str:
    port, address, limitations = future
    day = re.search(r"(\d{4}-\d\d-\d\d-\d\d-\d\d-\d\d)", address.split("/")[-1])[1]
    target = Z / f"{port}_{day}.tif"
    if target.exists():
        return f"{target.name} present"
    crs = f"EPSG:{32600 + int((limitations[0] + 180) // 6) + 1}"
    x0, y0, x1, y1 = transform_bounds("EPSG:4326", crs, *limitations)
    b, h = int((x1 - x0) / RESOLUTION), int((y1 - y0) / RESOLUTION)
    geo_transform = from_origin(x0, y1, RESOLUTION, RESOLUTION)
    # First load the half-resolution version in one go, then rotate in memory. Direct reprojection loads the same parts repeatedly.
    with rasterio.open(URL + quote(address), overview_level=0) as q:
        raw, alignment, source = q.read(1), q.transform, q.crs
    image = np.zeros((h, b), np.uint8)
    reproject(raw, image, src_transform=alignment, src_crs=source, dst_transform=geo_transform, dst_crs=crs, resampling=Resampling.average, src_nodata=0, dst_nodata=0, num_threads=4)
    tmp = target.with_suffix(".part")
    with rasterio.open(tmp, "w", driver="GTiff", width=b, height=h, count=1, dtype="uint8", crs=crs, transform=geo_transform, nodata=0, compress="deflate", tiled=True) as d:
        d.write(image, 1)
    tmp.rename(target)
    return f"{target.name} {image.shape} occupied {(image > 0).mean():.0%}"


if __name__ == "__main__":
    entries = []
    for port, n in COUNT.items():
        d = json.loads((Z / f"{port}_osm.json").read_text())
        # captures spread over time
        b = sorted(d["images"], key=lambda k: k.split("/")[-1])
        entries += [(port, b[i], d["limitations"]) for i in np.linspace(0, len(b) - 1, n).astype(int)]
    only = sys.argv[1:]

    def safe(a):
        for _ in range(3):
            try:
                return load(a)
            except Exception as e:
                f = repr(e)[:150]
        return f"ERROR {a[0]} {f}"
    with ThreadPoolExecutor(3) as p:
        for z in p.map(safe, [l for l in entries if not only or l[0] in only]):
            print(z, flush=True)
