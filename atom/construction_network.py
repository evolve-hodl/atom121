"""The worldwide network, a second judge of new construction next to the decision trees of atom/combined.py.

The trees judge every pixel by a few numbers from its surroundings, the network looks at shapes. It also learned from maps of buildings, so it finds new
buildings on land that was built up before, where the trees miss most of them. Both get the same data: the images, where the sun stood, the time of
year, light at night and the change of the yearly embeddings.

Two of its outputs count: "building" and "developed" (built up, cleared or covered with solar panels). They are not sure of themselves in the same way, so
each has a threshold of its own, and so have the trees. together() brings all three onto one scale.

training/world_change_training.py makes the network, on Kaggle, so what it says is for non-commercial use only. construction_network_test.py chooses the
thresholds and measures the result, with exactly the trees it will work with. Without its two files, or with other trees, the trees judge alone.
"""
from __future__ import annotations

import datetime as dt
import json
import zipfile

import numpy as np

from atom import model

NAME = "new_construction_network"
RADAR = 5  # layers of the radar come first, the app has none
SIDE = {"light": 6, "evidence": 6}  # then these
OUTPUTS = ["building", "developed"]  # there is a third one, "cleared", which never learned anything


def info() -> dict | None:
    """What is known about the network: thresholds, results and the trees that both were measured with. None if one of its files is missing or they come from
    different trainings: the .json is public and the network is not, so they can arrive at different times."""
    path = model.FOLDER / f"{NAME}.json"
    if not path.exists() or not path.with_suffix(".ts").exists():
        return None
    known = json.loads(path.read_text())
    with zipfile.ZipFile(path.with_suffix(".ts")) as z:
        weights = [z.read(n).decode() for n in z.namelist() if n.endswith("extra/weights")]  # written by export_for_app.py
    if weights == [known.get("weights")]:
        return known
    print(f"[construction network] models/{NAME}.ts and its .json come from different trainings, the network is not used", flush=True)
    return None


def light(sun_before, sun_after, day_before: str, day_after: str) -> np.ndarray:
    """Six numbers: height of the sun in both images, how far it moved sideways, time of year, and how far apart the two dates are within the year.
    sun = elevation and azimuth in degrees. Unknown ones become 0."""
    (e0, a0), (e1, a1) = sun_before, sun_after
    d0, d1 = (dt.date.fromisoformat(d).timetuple().tm_yday for d in (day_before, day_after))
    year = 2 * np.pi / 365.25
    return np.nan_to_num(np.array([np.sin(np.radians(e0)), np.sin(np.radians(e1)), np.cos(np.radians(a1 - a0)), np.sin(year * d0), np.cos(year * d0), np.cos(year * (d1 - d0))], np.float32))


def evidence(night: np.ndarray, change: np.ndarray) -> np.ndarray:
    """From combined.night() and combined.change(): light at night before and after, its mean change in the surroundings, 1 where it is known, change of the
    embeddings, 1 where it is known. What is unknown becomes 0."""
    before, after, _, around = night
    return np.nan_to_num(np.stack([before / 3, after / 3, around / 3, np.isfinite(before), change[0] * 2, np.isfinite(change[0])]).astype(np.float32))


def outputs(before: np.ndarray, after: np.ndarray, light_values: np.ndarray, evidence_layers: np.ndarray) -> np.ndarray:
    """Probability of a new building and of newly developed land from one image pair: (2, height, width)."""
    shape = before.shape[1:]
    side = np.concatenate([np.zeros((RADAR, *shape)), np.broadcast_to(light_values[:, None, None], (SIDE["light"], *shape)), evidence_layers], dtype=np.float32)
    return model.pair_in_tiles(NAME, before, after, side)[:len(OUTPUTS)]


def at_half(p: np.ndarray, threshold: float) -> np.ndarray:
    """The same verdict on a scale where the threshold is 0.5. The odds are divided by those of the threshold."""
    return p * (1 - threshold) / (p * (1 - threshold) + (1 - p) * threshold)


def either(building: np.ndarray, developed: np.ndarray, thresholds: dict) -> np.ndarray:
    """The network alone: the stronger one of its two outputs, each on the scale of its own threshold."""
    return np.maximum(at_half(building, thresholds["building"]), at_half(developed, thresholds["developed"]))


def together(trees: np.ndarray, building: np.ndarray, developed: np.ndarray, thresholds: dict) -> np.ndarray:
    """Mean of both judges, each on the scale of its own threshold."""
    return (at_half(trees, thresholds["trees"]) + either(building, developed, thresholds)) / 2
