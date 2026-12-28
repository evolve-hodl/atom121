"""Apply the own trained models. Files in models/, training and evaluation in training/.

classes()   land cover of an image: forest, grass and shrub, cropland, built-up, bare soil, water
new_construction()    probability per pixel that something was built between two Sentinel-2 images
If a model is missing, the app uses the old colour rules from analysis/indices.py for that satellite image.
"""
from __future__ import annotations

import json
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np

from atom.analysis import indices

FOLDER = Path(__file__).resolve().parent.parent / "models"
BANDS = ["blue", "green", "red", "nir", "swir", "swir2"]
NAMES = ["forest", "grass", "cropland", "built", "bare", "water"]
_lock = threading.Lock()  # the server works with several threads, the GPU only with one


def available(sensor: str) -> bool:
    return (FOLDER / f"land_cover_{sensor}.pt").exists() or second_version(sensor)


def second_version(sensor: str) -> bool:
    """The newer land cover model (TerraMind). Exported by training/export_for_app.py, so far for Sentinel-2 only."""
    return (FOLDER / f"land_cover_{sensor}_v2.ts").exists()


def land_cover_tag(sensor: str) -> str:
    """Part of the name of stored results, so that a new model does not reuse those of the old one."""
    return "_v2" if second_version(sensor) else ""


def accuracy() -> dict:
    """Measured accuracy of all models."""
    a = {p.stem: json.loads(p.read_text()) for p in FOLDER.glob("*.json")}
    if second_version("sentinel2") and "land_cover_sentinel2_v2" in a:
        a.setdefault("land_cover", {})["sentinel2"] = a["land_cover_sentinel2_v2"]
    if "built_use_sentinel2" in a:
        a["built_use"] = a["built_use_sentinel2"]
    return a


def _device():
    import torch
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _load_weights(net, file):
    import torch
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(FOLDER / file, map_location="cpu").items()})
    return net.to(_device()).eval()


def unet():
    import segmentation_models_pytorch as smp
    return smp.Unet("resnet18", encoder_weights=None, in_channels=6, classes=6, decoder_channels=(128, 96, 64, 48, 32))


@lru_cache
def _land_cover(sensor: str):
    return _load_weights(unet(), f"land_cover_{sensor}.pt")


def stacked(image: dict) -> np.ndarray:
    return np.stack([image["bands"][b] for b in BANDS])


def scale_reflectance(b: np.ndarray) -> np.ndarray:
    """As in training: reflectance to roughly -1 to 3, gaps to 0."""
    return np.nan_to_num((np.clip(b.astype(np.float32), -0.05, 1.2) - 0.18) / 0.15, nan=0.0)


def _pad_edges(b: np.ndarray):
    """Mirror to a multiple of 32, so that the network does not look into the void at the edge."""
    h, w = b.shape[1:]
    return np.pad(b, ((0, 0), (0, (-h) % 32), (0, (-w) % 32)), mode="reflect")[None]


@lru_cache
def _exported(name: str):
    """Network exported for the app plus the mean and standard deviation it was trained with."""
    import torch
    d = json.loads((FOLDER / f"{name}.json").read_text())
    net = torch.jit.load(str(FOLDER / f"{name}.ts"), map_location="cpu").to(_device()).eval()
    return net, *(np.array(d[k], np.float32)[:, None, None] for k in ("mean", "std"))


def _in_tiles(name: str, bands: np.ndarray, size: int = 224, step: int = 148) -> np.ndarray:
    """Apply an exported network to an image of any size, in overlapping tiles whose results are averaged."""
    import torch
    net, mean, std = _exported(name)
    x = np.nan_to_num((np.clip(bands.astype(np.float32), -0.05, 1.2) - mean) / std, nan=0.0)
    h, w = x.shape[1:]
    x = np.pad(x, ((0, 0), (0, max(size - h, 0)), (0, max(size - w, 0))), mode="reflect")
    H, W = x.shape[1:]
    corners = [(i, j) for i in sorted({*range(0, H - size, step), H - size}) for j in sorted({*range(0, W - size, step), W - size})]
    total, count = None, np.zeros((H, W), np.float32)
    with _lock, torch.no_grad():
        for k in range(0, len(corners), 16):
            part = corners[k:k + 16]
            o = net(torch.from_numpy(np.stack([x[:, i:i + size, j:j + size] for i, j in part])).to(_device())).softmax(1).cpu().numpy()
            total = np.zeros((o.shape[1], H, W), np.float32) if total is None else total
            for (i, j), v in zip(part, o):
                total[:, i:i + size, j:j + size] += v
                count[i:i + size, j:j + size] += 1
    return (total / count)[:, :h, :w]


def probability(image: dict) -> np.ndarray:
    """Class probabilities (6, height, width)."""
    if "_p" not in image and second_version(image["meta"]["sensor"]):
        image["_p"] = _in_tiles(f"land_cover_{image['meta']['sensor']}_v2", stacked(image))
    if "_p" not in image:
        import torch
        b = scale_reflectance(stacked(image))
        h, w = b.shape[1:]
        with _lock, torch.no_grad():
            x = torch.from_numpy(_pad_edges(b)).to(_device())
            n = _land_cover(image["meta"]["sensor"])
            p = (n(x).softmax(1) + n(x.flip(3)).softmax(1).flip(3)) / 2
            image["_p"] = p[0, :, :h, :w].cpu().numpy()
    return image["_p"]


BUILT_USE = ["No buildings", "Residential", "Commercial and industrial"]


def built_use_available() -> bool:
    return (FOLDER / "built_use_sentinel2.ts").exists() and (FOLDER / "built_use_sentinel2.json").exists()


def built_use(image: dict) -> np.ndarray:
    """Probabilities (3, height, width) for no buildings, residential, commercial and industrial. Sentinel-2 only."""
    if "_u" not in image:
        image["_u"] = _in_tiles("built_use_sentinel2", stacked(image))
    return image["_u"]


def classes(image: dict, ground: str = "normal") -> dict:
    """True/false map per class. "vegetation" combines forest, grass and cropland."""
    if not available(image["meta"]["sensor"]) or "swir2" not in image["bands"]:
        k = indices.classes(image["bands"], ground)
        return {**k, "bare": np.zeros_like(k["built"])}
    valid = ~np.isnan(stacked(image)).any(0)
    best = probability(image).argmax(0)
    k = {n: valid & (best == i) for i, n in enumerate(NAMES)}
    return {"valid": valid, **k, "vegetation": k["forest"] | k["grass"] | k["cropland"]}


def indicators(image: dict, ground: str = "normal") -> dict:
    """Area shares in percent of the visible pixels."""
    k = classes(image, ground)
    n = max(int(k["valid"].sum()), 1)
    output = {f"{name}_share": 100 * float(m.sum()) / n for name, m in k.items() if name in (*NAMES, "vegetation")}
    ix = indices.indices(image["bands"])
    return {**output, "ndvi_mean": float(np.nanmean(ix["ndvi"])), "valid_share": 100 * float(k["valid"].mean())}


@lru_cache
def _new_construction():
    import torch
    from torch import nn

    class NewConstruction(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = unet()
            self.head = nn.Sequential(nn.Conv2d(96 + 12, 48, 3, padding=1), nn.GroupNorm(8, 48), nn.ReLU(), nn.Dropout2d(0.1), nn.Conv2d(48, 1, 1))

        def features_of(self, x):
            f = self.net.decoder(self.net.encoder(x))
            return f, self.net.segmentation_head(f)

        def forward(self, a, b):
            (fa, la), (fb, lb) = self.features_of(a), self.features_of(b)
            return self.head(torch.cat([(fa - fb).abs(), fa, fb, la.softmax(1), lb.softmax(1)], 1))[:, 0]
    return _load_weights(NewConstruction(), "new_construction_sentinel2.pt")


NEW_BUILDINGS = "new_buildings_sentinel2"
# Boxes where the trial model is not offered: it was trained and tested outside Europe and the US, and there it misses large halls
_HOME_REGIONS = [(-25, 34, 45, 72), (-125, 24, -66, 50)]


def new_buildings_available(lat: float, lon: float) -> bool:
    """Trial model for single new roofs (training 4), offered only outside Europe and the contiguous US."""
    there = (FOLDER / f"{NEW_BUILDINGS}.ts").exists() and (FOLDER / f"{NEW_BUILDINGS}.json").exists()
    return there and not any(a <= lon <= c and b <= lat <= d for a, b, c, d in _HOME_REGIONS)


def pair_in_tiles(name: str, before: np.ndarray, after: np.ndarray, side: np.ndarray, size: int = 224, step: int = 144) -> np.ndarray:
    """Apply an exported network that compares two images (six bands each), in overlapping tiles whose results are averaged: probabilities (outputs, height,
    width). side: what it sees next to the images, on the same grid, first the five layers of the radar. 0 there means unknown."""
    import torch
    net, mean, std = _exported(name)
    x = np.concatenate([np.nan_to_num((np.clip(v.astype(np.float32), -0.05, 1.2) - mean) / std, nan=0.0) for v in (before, after)])
    h, w = x.shape[1:]
    x, side = (np.pad(v, ((0, 0), (0, max(size - h, 0)), (0, max(size - w, 0))), mode="reflect") for v in (x, side))
    H, W = x.shape[1:]
    corners = [(i, j) for i in sorted({*range(0, H - size, step), H - size}) for j in sorted({*range(0, W - size, step), W - size})]
    total, count = 0, np.zeros((H, W), np.float32)
    with _lock, torch.no_grad():
        for k in range(0, len(corners), 8):
            part = corners[k:k + 8]
            p = net(*(torch.from_numpy(np.stack([v[:, i:i + size, j:j + size] for i, j in part])).to(_device()) for v in (x, side))).sigmoid().cpu().numpy()
            p = p.reshape(len(part), -1, size, size)  # a network with one output leaves its number out
            total = np.zeros((p.shape[1], H, W), np.float32) if k == 0 else total
            for (i, j), v in zip(part, p):
                total[:, i:i + size, j:j + size] += v
                count[i:i + size, j:j + size] += 1
    return (total / count)[:, :h, :w]


def new_buildings(alt: dict, new: dict) -> np.ndarray:
    """Probability of a new roof per pixel, without radar. Gaps in either image are NaN."""
    a, b = stacked(alt), stacked(new)
    p = pair_in_tiles(NEW_BUILDINGS, a, b, np.zeros((5, *a.shape[1:]), np.float32))[0]
    return np.where(np.isnan(a).any(0) | np.isnan(b).any(0), np.nan, p)


def new_construction(alt: dict, new: dict) -> np.ndarray:
    """Probability of new construction, averaged over four rotations. Gaps in either image are NaN."""
    import torch
    a, b = stacked(alt), stacked(new)
    h, w = a.shape[1:]
    with _lock, torch.no_grad():
        x, y = (torch.from_numpy(_pad_edges(scale_reflectance(v))).to(_device()) for v in (a, b))
        s = sum(torch.rot90(_new_construction()(torch.rot90(x, k, (2, 3)), torch.rot90(y, k, (2, 3))).sigmoid(), -k, (1, 2)) for k in range(4)) / 4
    p = s[0, :h, :w].cpu().numpy()
    return np.where(np.isnan(a).any(0) | np.isnan(b).any(0), np.nan, p)
