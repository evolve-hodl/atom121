"""Buildings, paved areas and roads on US aerial images (NAIP), with the model from training/buildings_training.py.

The model works at 1 m. Newer NAIP images (0.3 to 0.6 m) are averaged down to 1 m, as in training.
Two years can be compared: a pixel counts as a new building if it is a building in the later year and was
vegetation or bare soil before. Shifted roofs and shadows produce thin edges, so small patches are removed.
The model was trained on Kaggle, so it may only be used non-commercially.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
import rasterio
import rasterio.errors
from affine import Affine
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds

from atom import model
from atom.sources import satellite

NAME = "buildings_naip"
CLASSES = ["Low vegetation", "Trees", "Bare soil", "Building", "Paved area", "Road", "Water"]
COLORS = [(170, 214, 120), (40, 120, 60), (196, 160, 110), (230, 60, 50), (150, 150, 160), (250, 200, 60), (60, 120, 220)]
NEW_COLOR = (255, 0, 200)
OLD_COLOR = (255, 255, 255)
MIN_NEW_PIXELS = 25  # 25 m², smaller patches are mostly shifted roof edges


def available() -> bool:
    return (model.FOLDER / f"{NAME}.pt").exists()


def accuracy() -> dict:
    p = model.FOLDER / f"{NAME}.json"
    return json.loads(p.read_text()) if p.exists() else {}


def years(lat: float, lon: float) -> list[int]:
    """NAIP years at this point, oldest first. Empty outside the US."""
    items = satellite.catalog().search(collections=["naip"], intersects={"type": "Point", "coordinates": [lon, lat]}, max_items=100).items()
    return sorted({i.datetime.year for i in items if i.datetime})


def load(lat: float, lon: float, radius_km: float, year: int) -> tuple[np.ndarray, str]:
    """4 bands (red, green, blue, near infrared) at 1 m on the map grid of the location, 0 where nothing was flown."""
    bbox = satellite.bbox_around_point(lat, lon, radius_km)
    grid = satellite._grid(lat, lon)
    x0, y0, x1, y1 = transform_bounds("EPSG:4326", grid, *bbox, densify_pts=21)
    side = round(2 * radius_km * 1000)
    target = from_origin(x0, y1, (x1 - x0) / side, (y1 - y0) / side)
    items = list(satellite.catalog().search(collections=["naip"], bbox=bbox, datetime=f"{year}-01-01/{year}-12-31", max_items=50).items())
    if not items:
        raise ValueError(f"No NAIP images from {year} here.")
    items.sort(key=lambda i: i.properties.get("gsd", 1))  # sharpest first
    image = np.zeros((4, side, side), np.uint8)
    days = set()
    BLOCK = 500

    def read(item, i, j):
        """One block of 500 x 500 m. Blocks are read in parallel, because the time goes into waiting for the server."""
        h, w = min(BLOCK, side - i), min(BLOCK, side - j)
        # 0.3 m images: read the 0.6 m overview, four times less data, and average that down to 1 m
        level = {"overview_level": 0} if item.properties.get("gsd", 1) < 0.5 else {}
        with rasterio.Env(**satellite.GDAL_ENV), rasterio.open(item.assets["image"].href, **level) as src, \
                WarpedVRT(src, crs=grid, transform=target * Affine.translation(j, i), width=w, height=h, resampling=Resampling.average, nodata=0) as vrt:
            return i, j, vrt.read(indexes=[1, 2, 3, 4])

    def patiently(item, i, j):
        for attempt in range(4):
            try:
                return read(item, i, j)
            except rasterio.errors.RasterioIOError:
                if attempt == 3:
                    raise
                time.sleep(2 + 3 * attempt)

    with ThreadPoolExecutor(6) as pool:
        for item in items:
            for i, j, part in pool.map(lambda ij: patiently(item, *ij), [(i, j) for i in range(0, side, BLOCK) for j in range(0, side, BLOCK)]):
                window = image[:, i:i + part.shape[1], j:j + part.shape[2]]
                gap = (window == 0).all(0) & (part != 0).any(0)
                if gap.any():
                    window[:, gap] = part[:, gap]
                    days.add(item.datetime.date().isoformat())
            if not (image == 0).all(0).any():
                break
    return image, ", ".join(sorted(days))


@lru_cache
def _net():
    import segmentation_models_pytorch as smp
    net = smp.Unet("resnet34", encoder_weights=None, in_channels=4, classes=len(CLASSES))
    return model._load_weights(net, f"{NAME}.pt")


def probability(image: np.ndarray, size: int = 512, step: int = 384) -> np.ndarray:
    """Class probabilities per pixel. Overlapping tiles, averaged, so that tile edges do not show."""
    import torch
    x = (image.astype(np.float32) - 120) / 60  # as in training
    h, w = x.shape[1:]
    x = np.pad(x, ((0, 0), (0, max(size - h, 0)), (0, max(size - w, 0))), mode="reflect")
    H, W = x.shape[1:]
    corners = [(i, j) for i in sorted({*range(0, H - size, step), H - size}) for j in sorted({*range(0, W - size, step), W - size})]
    total, count = np.zeros((len(CLASSES), H, W), np.float32), np.zeros((H, W), np.float32)
    net = _net()
    with model._lock, torch.no_grad():
        for k in range(0, len(corners), 4):
            part = corners[k:k + 4]
            o = net(torch.from_numpy(np.stack([x[:, i:i + size, j:j + size] for i, j in part])).to(model._device())).softmax(1).cpu().numpy()
            for (i, j), v in zip(part, o):
                total[:, i:i + size, j:j + size] += v
                count[i:i + size, j:j + size] += 1
    return (total / count)[:, :h, :w]


def classify(image: np.ndarray) -> np.ndarray:
    """Class number per pixel, 255 where there is no image."""
    c = probability(image).argmax(0).astype(np.uint8)
    c[(image == 0).all(0)] = 255
    return c


def new_buildings(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    import cv2
    new = (after == 3) & np.isin(before, [0, 1, 2])
    new = cv2.morphologyEx(new.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, label, stats, _ = cv2.connectedComponentsWithStats(new, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= MIN_NEW_PIXELS
    keep[0] = False
    return keep[label]


def areas(c: np.ndarray) -> dict:
    """km² per class. One pixel is 1 m²."""
    return {name: float((c == i).sum()) / 1e6 for i, name in enumerate(CLASSES)}


def colored(c: np.ndarray) -> np.ndarray:
    image = np.zeros((*c.shape, 4), np.uint8)
    for i, color in enumerate(COLORS):
        image[c == i] = (*color, 255)
    return image


def colored_new(c: np.ndarray, new: np.ndarray) -> np.ndarray:
    """Only buildings, so that the aerial image shows through: existing ones pale, new ones bright."""
    image = np.zeros((*c.shape, 4), np.uint8)
    image[c == 3] = (*OLD_COLOR, 150)
    image[new] = (*NEW_COLOR, 255)
    return image
