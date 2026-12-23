"""Step 3b: light at night per region and year, 1992 to 2025.

Source: Harmonized Nighttime Lights (Chiovelli, Michalopoulos, Papaioannou and Regan 2026, "Illuminating the Global
South", The Economic Journal), Zenodo record 20558766, CC BY 4.0, about 1 km. The variant with corrected blooming and
corrected city centres is used. Only 2014 to 2025 is shown: before that, another satellite series was used.
"""
import os
from pathlib import Path

BUILD = Path(os.environ.get("ATOM_WORLD_BUILD", Path(__file__).resolve().parent.parent / "data" / "world_build"))
BUILD.mkdir(parents=True, exist_ok=True)
os.chdir(BUILD)
os.makedirs("ntl/x", exist_ok=True)

import urllib.request, zipfile
import numpy as np, rasterio
from concurrent.futures import ProcessPoolExecutor
URL = "https://zenodo.org/api/records/20558766/files/bloomtopcode_fix.zip/content"
UN = np.load("units.npy", mmap_mode="r")


def one(y):
    r = rasterio.open(f"ntl/x/bloomtopcode_fix/DMSP{y}_bltcfix.tif"); t = r.transform; H, W = r.shape
    lat = t.f + (np.arange(H) + .5) * t.e; lon = t.c + (np.arange(W) + .5) * t.a
    ur = np.clip(((90 - lat) * 100).astype(int), 0, 17999); uc = np.clip(((lon + 180) * 100).astype(int), 0, 35999)
    a, e2 = 6378.137, .00669438; ph = np.radians(lat)
    area = np.radians(t.a) * np.radians(-t.e) * a * a * (1 - e2) * np.cos(ph) / (1 - e2 * np.sin(ph) ** 2) ** 2   # km2 of a pixel
    total = np.zeros(4597)
    for s in range(0, H, 512):
        v = r.read(1, window=((s, min(H, s + 512)), (0, W))); u = np.asarray(UN[ur[s:s + 512]])[:, uc]
        i, j = np.nonzero((v > 0) & (u > 0))
        if len(i): total += np.bincount(u[i, j], v[i, j] * area[s + i], 4597)
    np.savez_compressed(f"ntl/{y}.npz", sum=total)
    return y, total.sum()


if __name__ == "__main__":
    if not Path("ntl/x/bloomtopcode_fix").exists():
        urllib.request.urlretrieve(URL, "ntl/light.zip"); zipfile.ZipFile("ntl/light.zip").extractall("ntl/x")
    if not Path("gdp.json").exists():  # only to test whether light follows the economy
        urllib.request.urlretrieve("https://api.worldbank.org/v2/country/all/indicator/NY.GDP.MKTP.KD?format=json&per_page=20000&date=2013:2025", "gdp.json")
    with ProcessPoolExecutor(4) as ex:
        for x in ex.map(one, range(2014, 2026)): print(*x, flush=True)
