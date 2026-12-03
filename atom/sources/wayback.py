"""High-resolution imagery from the Esri Wayback archive (about 0.3 to 1 m, from 2014).

No account needed. Esri stores every version of its "World Imagery" basemap.
Many versions show the same image at a given place. Duplicate images are therefore
removed using a hash, which leaves only real changes.

SIMPLIFICATION: the date is the release date of the map version, not the capture date.
The actual capture can be months or years earlier.
Note: intended for private viewing only (Esri terms of use).
"""
from __future__ import annotations

import hashlib
import io
import math
import re
from concurrent.futures import ThreadPoolExecutor

import requests
from PIL import Image

from atom import cache

CONFIG_URL = "https://s3-us-west-2.amazonaws.com/config.maptiles.arcgis.com/waybackconfig.json"
HEADERS = {"User-Agent": "atom121-private/0.1"}


def versions() -> list[dict]:
    """All map versions, oldest first: [{number, date, url}]."""
    data = cache.load_json("wayback", "config")
    if data is None:
        data = requests.get(CONFIG_URL, headers=HEADERS, timeout=30).json()
        cache.save_json("wayback", "config", data)
    entries = []
    for number, v in data.items():
        hits = re.search(r"(\d{4}-\d{2}-\d{2})", v.get("itemTitle", ""))
        if hits:
            entries.append({"number": int(number), "date": hits.group(1), "url": v["itemURL"]})
    return sorted(entries, key=lambda v: v["date"])


def _tile(lat: float, lon: float, zoom: int) -> tuple[float, float]:
    n = 2 ** zoom
    x = (lon + 180) / 360 * n
    y = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n
    return x, y


def image(version: dict, lat: float, lon: float, zoom: int = 16, tiles: int = 3) -> tuple[Image.Image, str]:
    """Assembles tiles x tiles tiles around the point. Returns image and hash."""
    x, y = _tile(lat, lon, zoom)
    x0, y0 = int(x) - tiles // 2, int(y) - tiles // 2
    overall = Image.new("RGB", (256 * tiles, 256 * tiles))
    check = hashlib.md5()
    for dy in range(tiles):
        for dx in range(tiles):
            url = version["url"].format(level=zoom, row=y0 + dy, col=x0 + dx)
            response = requests.get(url, headers=HEADERS, timeout=30)
            if response.status_code != 200 or not response.content:
                continue
            check.update(response.content)
            overall.paste(Image.open(io.BytesIO(response.content)).convert("RGB"), (256 * dx, 256 * dy))
    return overall, check.hexdigest()


def time_series(lat: float, lon: float, zoom: int = 16, per_year_count: int = 2) -> list[dict]:
    """Load up to `per_year_count` versions per year and remove duplicate images.

    Result: [{date, image}] only where the image really changed.
    """
    every = versions()
    selection, per_year = [], {}
    for v in every:
        per_year.setdefault(v["date"][:4], []).append(v)
    for year, entries in sorted(per_year.items()):
        step = max(1, len(entries) // per_year_count)
        selection += entries[::step][:per_year_count]
    selection.append(every[-1])  # always the latest

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda v: (v, *image(v, lat, lon, zoom)), selection))

    seen, result = set(), []
    for v, b, h in sorted(results, key=lambda e: e[0]["date"]):
        if h in seen:
            continue
        seen.add(h)
        result.append({"date": v["date"], "image": b})
    return result
