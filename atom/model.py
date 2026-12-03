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
_lock = threading.Lock()  # Streamlit works with several threads, the GPU only with one


def available(sensor: str) -> bool:
    return (FOLDER / f"land_cover_{sensor}.pt").exists()


def accuracy() -> dict:
    """Measured accuracy of all models."""
    return {p.stem: json.loads(p.read_text()) for p in FOLDER.glob("*.json")}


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


def probability(image: dict) -> np.ndarray:
    """Class probabilities (6, height, width), averaged over two reflections."""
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
