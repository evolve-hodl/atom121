"""All buildings of a year, on pixels of 2.5 m. Everything else in the app says what changed, this says what stands there.

Two sources, never mixed at one place:
- Google's yearly map (atom/sources/open_buildings.py), wherever it exists. There two years can be compared as well.
- A network of our own everywhere else. It sees the mean of all clear Sentinel-2 images of half a year. The images have pixels of 10 m, so it does not see
  a single house, it recognises the pattern of houses it has learned. It was never tested for what is new between two years, so it only shows one year.

Trained by training/all_buildings_training.py on Kaggle (non-commercial use only). How good both are: models/all_buildings.json.
The result is a layer of its own and changes no other number.
"""
from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from functools import lru_cache

import numpy as np
import rasterio
import requests
from rasterio.warp import transform
from rasterio.windows import from_bounds
from scipy import ndimage

from atom import cache, model, progress
from atom.sources import open_buildings, satellite

NAME = "all_buildings"
IMAGES = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/"  # the same files as in training
BANDS = ["B02", "B03", "B04", "B08"]
FIRST_YEAR = 2019   # of the network. Before, large parts of the world have no images in this bucket
LARGEST_KM = 3      # half the width of the area
MOST = 24           # images that are averaged at most
HIDDEN = (3, 8, 9, 10)  # shadow and clouds in the scene classes
BEFORE = 0.2        # below this, nothing stood there in Google's map
SMALLEST = 8        # pixels of 2.5 m, smaller new patches are left out (50 m²)
GAP = 3             # years between two maps that are compared. Less far apart, too much of the difference is scatter
NEW, OLD = (255, 0, 200), (255, 255, 255)


def available() -> bool:
    return (model.FOLDER / f"{NAME}.pt").exists()


def about() -> dict:
    return json.loads((model.FOLDER / f"{NAME}.json").read_text())


def square(lat: float, lon: float, radius_km: float) -> tuple[int, int, int, int]:
    """(epsg, west, north, side in metres). It lies exactly on the pixels of the satellite, so nothing has to be resampled."""
    epsg, side = satellite._grid(lat, lon).to_epsg(), round(radius_km * 2000)
    (x,), (y,) = transform("EPSG:4326", f"EPSG:{epsg}", [lon], [lat])
    return epsg, round((x - side / 2) / 60) * 60, round((y + side / 2) / 60) * 60, side


def corners(epsg: int, west: int, north: int, side: int) -> list[list[float]]:
    """As [lon, lat]: top left, top right, bottom right, bottom left."""
    lons, lats = transform(f"EPSG:{epsg}", "EPSG:4326", [west, west + side, west + side, west], [north, north, north - side, north - side])
    return [[round(a, 6), round(b, 6)] for a, b in zip(lons, lats)]


# ---------------------------------------------------------------- images for the network

def tiles(epsg: int, west: int, north: int) -> list[str]:
    """Folder of the satellite tile whose first corner is nearest to the north west of a point. A tile is 110 km wide and its neighbours start every 100 km,
    so it holds every square of up to 10 km that starts in it. Near the border of two latitude bands either letter is possible."""
    zone = epsg % 100
    column = "ABCDEFGHJKLMNPQRSTUVWXYZ"[(zone - 1) % 3 * 8 + int(west // 100_000) - 1]
    row = "ABCDEFGHJKLMNPQRSTUV"[(int(north // 100_000) + (0 if zone % 2 else 5)) % 20]
    _, lats = transform(f"EPSG:{epsg}", "EPSG:4326", [west, west], [north, north - 100_000])
    bands = ["CDEFGHJKLMNPQRSTUVWX"[min(max(int((lat + 80) // 8), 0), 19)] for lat in lats]
    return [f"{zone}/{b}/{column}{row}" for b in dict.fromkeys(bands)]


def _scenes(folder: str, year: int) -> dict[str, str]:
    """Day -> the newest version of the scene."""
    def month(m):
        r = requests.get(IMAGES, params={"list-type": 2, "delimiter": "/", "prefix": f"sentinel-s2-l2a-cogs/{folder}/{year}/{m}/"}, timeout=40)
        r.raise_for_status()
        return re.findall(r"<Prefix>(sentinel-s2-l2a-cogs/\d+/\w/\w\w/\d+/\d+/[^/<]+)/</Prefix>", r.text)
    with ThreadPoolExecutor(12) as pool:
        return {p.split("_")[-3]: p for part in pool.map(lambda m: cache.with_retries(month, m), range(1, 13)) for p in part}


def _read(scene: str, name: str, epsg: int, west: int, north: int, side: int, pixel: int) -> np.ndarray | None:
    with rasterio.Env(**satellite.GDAL_ENV), rasterio.open(f"/vsicurl/{IMAGES}{scene}/{name}.tif") as src:
        if src.crs.to_epsg() % 100 != epsg % 100:
            return None
        a = src.read(1, window=from_bounds(west, north - side, west + side, north, src.transform))
    return a if a.shape == (side // pixel, side // pixel) else None


def best_months(months: np.ndarray) -> tuple[int, int]:
    """(first month, number of months): the six in a row with most images, or the whole year if that is fewer than eight."""
    count = [int(np.isin(months, range(a, a + 6)).sum()) for a in range(1, 8)]
    return (int(np.argmax(count)) + 1, 6) if max(count) >= 8 else (1, 12)


def mean_image(frames: np.ndarray) -> tuple[np.ndarray, int]:
    """Brings all images (number, band, height, width) to the same light, leaves out those that do not look like the others, and averages the rest."""
    f = frames.astype(np.float32)
    middle, scatter = np.median(f, (2, 3), keepdims=True), np.maximum(f.std((2, 3), keepdims=True), 1e-3)
    f = (f - middle) / scatter * np.median(scatter, 0) + np.median(middle, 0)
    usual = np.median(f[:, 1:3].mean(1), 0).ravel()
    alike = np.array([np.corrcoef(x[1:3].mean(0).ravel(), usual)[0, 1] for x in f])
    keep = alike > max(0.5, np.median(alike) - 0.25)
    return f[keep].mean(0) if keep.any() else f[0], int(keep.sum())


def images(place: tuple[int, int, int, int], year: int) -> tuple[np.ndarray, int, list[str]]:
    """Mean of the clear images of half a year, how many there are, and the first and last day."""
    progress.say("Looking for clear images")
    for folder in tiles(*place[:3]):
        scenes = _scenes(folder, year)
        if scenes:
            break

    def clear(item):
        try:
            c = _read(item[1], "SCL", *place, 20)
        except rasterio.errors.RasterioIOError:  # one scene less does not matter
            return None
        if c is None or (c == 0).mean() > 0.001 or (c == 11).mean() > 0.1 or np.isin(c, HIDDEN).mean() > 0.04:
            return None
        return item[0], item[1], float(np.isin(c, HIDDEN).mean())

    def load(scene):
        try:
            f = [_read(scene, b, *place, 10) for b in BANDS]
        except rasterio.errors.RasterioIOError:
            return None
        return None if any(b is None for b in f) or (np.stack(f) > 0).mean() <= 0.999 else np.stack(f)
    with ThreadPoolExecutor(16) as pool:
        good = [c for c in pool.map(clear, scenes.items()) if c]
        if len(good) >= 2:
            first, many = best_months(np.array([int(d[4:6]) for d, *_ in good]))
            good = sorted((c for c in good if first <= int(c[0][4:6]) < first + many), key=lambda c: c[2])[:MOST]
            progress.say(f"Loading {len(good)} clear images")
            loaded = [(d, f) for (d, *_), f in zip(good, pool.map(load, [s for _, s, _ in good])) if f is not None]
            if len(loaded) >= 2:
                mean, n = mean_image(np.stack([f for _, f in loaded]))
                days = sorted(f"{d[:4]}-{d[4:6]}-{d[6:]}" for d, _ in loaded)
                if n >= 2:
                    return mean, n, [days[0], days[-1]]
    raise ValueError(f"fewer than two clear images in {year}")


# ---------------------------------------------------------------- the network

def network(width: int = 192):
    """Residual blocks at 10 and 20 m, then every pixel is divided into 4 x 4."""
    from torch import nn
    from torch.nn import functional as F

    class Block(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.a, self.b, self.n = nn.Conv2d(c, c, 3, padding=1), nn.Conv2d(c, c, 3, padding=1), nn.GroupNorm(8, c)

        def forward(self, x):
            return x + self.b(F.gelu(self.a(self.n(x))))

    class Net(nn.Module):
        def __init__(self, t):
            super().__init__()
            c = 12 * t // 64
            self.i = nn.Conv2d(5, t, 3, padding=1)
            self.t1 = nn.Sequential(Block(t), Block(t), Block(t))
            self.d = nn.Conv2d(t, t, 3, stride=2, padding=1)
            self.t2 = nn.Sequential(Block(t), Block(t), Block(t))
            self.t3 = nn.Sequential(Block(t), Block(t))
            self.u = nn.Conv2d(t, 16 * c, 3, padding=1)
            self.h = nn.Sequential(nn.GELU(), nn.Conv2d(c, c, 3, padding=1), nn.GELU(), nn.Conv2d(c, 1, 3, padding=1))

        def forward(self, x):
            z = self.t1(self.i(x))
            z = self.t3(z + F.interpolate(self.t2(self.d(z)), scale_factor=2, mode="bilinear"))
            return self.h(F.pixel_shuffle(self.u(z), 4))[:, 0]
    return Net(width)


def prepared(mean: np.ndarray, n: int) -> np.ndarray:
    """What the network sees: every band with median 0 and scatter 1, quiet places not blown up, and how many images there were."""
    x = mean.astype(np.float32)
    x = (x - np.median(x, (1, 2), keepdims=True)) / np.maximum(x.std((1, 2), keepdims=True), 250)
    return np.concatenate([x, np.full((1, *x.shape[1:]), np.log2(n) / 4 - 0.75, np.float32)])


@lru_cache
def _net():
    return model._load_weights(network(), f"{NAME}.pt")


def recognised(mean: np.ndarray, n: int) -> np.ndarray:
    import torch
    net = _net()
    with model._lock, torch.no_grad():
        return torch.sigmoid(net(torch.from_numpy(prepared(mean, n))[None].to(model._device())))[0].float().cpu().numpy()


# ---------------------------------------------------------------- at a place

def google(place: tuple[int, int, int, int], year: int) -> np.ndarray:
    """Google's map for the square, kept for the next time."""
    key = cache.slug("google", *place, year)
    path = cache._path(NAME, key, "npz")
    if not path.exists():
        progress.say(f"Loading Google's map of buildings, {year}")
        p = open_buildings.presence(*place[:3], int(place[3] / 2.5), year)
        np.savez_compressed(path, p=np.where(np.isfinite(p), np.nan_to_num(p).clip(0, 1) * 200, 255).round().astype(np.uint8))
    with np.load(path, allow_pickle=False) as d:
        return np.where(d["p"] == 255, np.nan, d["p"] / 200).astype(np.float32)


def choices(lat: float, lon: float) -> dict:
    """Which source counts at this point, and for which years. Google's map counts if it covers at least half of the kilometre around the point."""
    lat, lon = round(lat, 3), round(lon, 3)
    epsg, west, north, side = square(lat, lon, 0.5)
    key = cache.slug("source", lat, lon)
    stored = cache.load_json(NAME, key)
    if stored is None:
        p = open_buildings.presence(epsg, west, north, 100, open_buildings.YEARS[-1], 10)
        stored = {"google": bool(np.isfinite(p).mean() >= 0.5)}
        cache.save_json(NAME, key, stored)
    if stored["google"]:
        return {"source": "google", "years": list(open_buildings.YEARS), "gap": GAP}
    # A year only counts once there can be images of its first months
    return {"source": "network", "years": list(range(FIRST_YEAR, (date.today() - timedelta(days=150)).year + 1)) if available() else [], "gap": None}


def clean_up(mask: np.ndarray, smallest: int) -> np.ndarray:
    label, _ = ndimage.label(mask)
    keep = np.bincount(label.ravel()) >= smallest
    keep[0] = False
    return keep[label]


def find(lat: float, lon: float, radius_km: float, until: int, since: int | None = None) -> dict:
    """{"source", "standing" and "new": masks at 2.5 m, "seen": where there is an answer, "place", and for the network "images" and "days"}.
    since: only with Google's map. New is what stands there in the later year where nothing stood in the earlier one."""
    what, limit, place = choices(lat, lon), about()["threshold"], square(lat, lon, radius_km)
    if until not in what["years"] or since is not None and (what["source"] != "google" or since not in what["years"] or until - since < GAP):
        raise ValueError(f"no map of {until}" + (f" against {since}" if since else ""))
    if what["source"] == "google":
        p = google(place, until)
        seen, standing, new = np.isfinite(p), np.nan_to_num(p) >= limit["google"], np.zeros(p.shape, bool)
        if since is not None:
            q = google(place, since)
            seen &= np.isfinite(q)
            new = clean_up(seen & standing & (np.nan_to_num(q, nan=1) < BEFORE), SMALLEST)
        return {"source": "google", "standing": standing & seen, "new": new, "seen": seen, "place": place}
    path = cache._path(NAME, cache.slug("network", *place, until, *([] if until < date.today().year else [date.today().strftime("%m")]), int((model.FOLDER / f"{NAME}.pt").stat().st_mtime)), "npz")
    if not path.exists():
        mean, n, days = images(place, until)
        progress.say("Recognising buildings")
        np.savez_compressed(path, p=(recognised(mean, n) * 250).round().astype(np.uint8), n=n, days=days)
    with np.load(path, allow_pickle=False) as d:
        standing = d["p"] / 250 >= limit["network"]
        return {"source": "network", "standing": standing, "new": np.zeros_like(standing), "seen": np.ones_like(standing), "place": place, "images": int(d["n"]), "days": [str(v) for v in d["days"]]}


def colored(standing: np.ndarray, new: np.ndarray, compared: bool) -> np.ndarray:
    """The image on the map shows through. Without a comparison all buildings are bright."""
    image = np.zeros((*standing.shape, 4), np.uint8)
    image[standing] = (*OLD, 170) if compared else (*NEW, 230)
    image[new] = (*NEW, 255)
    return image
