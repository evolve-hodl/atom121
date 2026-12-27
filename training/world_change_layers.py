"""Checked answers and extra input layers for world_change_training.py. Needs only NumPy.

Both use the file written by world_change_evidence.py: for every window the change that AlphaEarth saw between the two years and the night light
of both years. Without the file the answers are used unchecked and there are no evidence layers.
agreed() makes the stricter answers of world_change_answers.py: only what the land cover map and the combined model of the app both say.
"""
from pathlib import Path

import numpy as np

LAYERS = {"light": 6, "evidence": 6}  # number of layers of each group, always in this order
NO_CHANGE = 0.16  # up to this change of the embeddings "newly developed" and "cleared" are not believed
LEFT_OUT = 0.4  # share of the training samples without night light, and independently without change
SURE_NEW, SURE_OLD = 0.5, 0.1  # how sure the combined model has to be to confirm new land, and land that stayed as it was (made for its training of 23 December 2026)
BUILT, BARE, GREEN, NO_DATA = 7, 8, [2, 4, 5, 11], [0, 10]  # Impact Observatory land cover. Green: trees, flooded vegetation, crops, rangeland. No data or clouds.


def extra_layers(text: str) -> tuple[str, ...]:
    """ATOM_EXTRA -> names of the groups. "1" is the old name of "light", empty and "0" mean none."""
    names = {{"1": "light"}.get(v.strip(), v.strip()) for v in text.split(",")} - {"", "0"}
    if names - set(LAYERS):
        raise ValueError(f"unknown extra layers {sorted(names - set(LAYERS))}, possible are {list(LAYERS)}")
    return tuple(k for k in LAYERS if k in names)


def land_cover_answers(old: np.ndarray, new: np.ndarray) -> dict[str, np.ndarray]:
    """What the land cover maps of two years say, 255 = unknown."""
    unknown = np.isin(old, NO_DATA) | np.isin(new, NO_DATA)
    developed = ((new == BUILT) & (old != BUILT)).astype(np.uint8)
    cleared = (np.isin(old, GREEN) & (new == BARE)).astype(np.uint8)
    developed[unknown], cleared[unknown] = 255, 255
    return {"developed": developed, "cleared": cleared}


def load_evidence(path) -> dict:
    """Name of the window -> (change 64 x 64 with NaN = unknown, night light 2 x 13 x 13, row and column of the window's centre in it)."""
    if not Path(path).exists():
        return {}
    with np.load(path) as d:
        change = np.where(d["change"] == 255, np.nan, d["change"] / np.float32(200)).astype(np.float32)
        return {str(n): v for n, *v in zip(d["names"], change, d["night"], d["night_centre"])}


def load_answers(path, name: str) -> dict[str, np.ndarray]:
    """Name of the window -> better answers of one kind, 255 = unknown: "building" (world_change_buildings.py), "developed" (world_change_answers.py)
    or "solar" (world_change_solar.py). Only windows where something is known."""
    if not Path(path).exists():
        return {}
    with np.load(path) as d:
        return {str(n): v for n, v in zip(d["names"], d[name]) if (v != 255).any()}


def enlarge(c: np.ndarray, shape) -> np.ndarray:
    """The coarse pixels repeated until they fill the window."""
    return c.repeat(shape[0] // c.shape[0], 0).repeat(shape[1] // c.shape[1], 1)


def check_answers(y: np.ndarray, evidence) -> np.ndarray:
    """y: (building, developed, cleared). Newly developed or cleared although nothing changed -> unknown. Unknown change leaves the answer as it is."""
    if evidence is None:
        return y
    y = y.copy()
    y[1:][(y[1:] == 1) & (enlarge(evidence[0], y.shape[1:]) <= NO_CHANGE)] = 255
    return y


def agreed(y: np.ndarray, verdict: np.ndarray, solar=None) -> np.ndarray:
    """One answer for all newly developed land: built up, cleared, or a new solar park, which the land cover map does not know. y: the checked answers
    (building, developed, cleared), verdict: probability of the combined model, NaN = unknown. 1 or 0 only where both agree, 255 everywhere else."""
    parts = np.stack([*y[1:], *([] if solar is None else [solar])])
    new, unknown = (parts == 1).any(0), (parts == 255).any(0)
    with np.errstate(invalid="ignore"):
        return np.where(new & (verdict > SURE_NEW), 1, np.where(~new & ~unknown & (verdict < SURE_OLD), 0, 255)).astype(np.uint8)


def night_on_grid(box: np.ndarray, centre, lat: float, shape, metres: float = 10) -> np.ndarray:
    """13 x 13 pixels of 15 arc seconds -> the pixels of the window, in between interpolated. Brightness as a logarithm, roughly 0 to 1.5."""
    v = np.log1p(np.maximum(np.nan_to_num(box), 0)) / 3
    step = metres * 240 / 111_320  # one pixel of the window in pixels of the night light
    rows, columns = (c + (np.arange(n) - (n - 1) / 2) * step / k for c, n, k in zip(centre, shape, (1, np.cos(np.radians(lat)))))
    at = np.arange(len(v))
    v = np.stack([np.interp(rows, at, c) for c in v.T], 1)
    return np.stack([np.interp(columns, at, r) for r in v]).astype(np.float32)


def evidence_input(evidence, lat: float, shape) -> np.ndarray:
    """Night light before and after, its mean change around the window, 1 where there is night light, change of the embeddings, 1 where it is known."""
    out = np.zeros((LAYERS["evidence"], *shape), np.float32)
    if evidence is None:
        return out
    change, night, centre = evidence
    if np.isfinite(night).any(axis=(1, 2)).all():
        out[0], out[1] = (night_on_grid(v, centre, lat, shape) for v in night)
        bright = np.log1p(np.maximum(np.nan_to_num(night), 0)) / 3
        out[2], out[3] = bright[1].mean() - bright[0].mean(), 1
    c = enlarge(change, shape)
    out[4], out[5] = np.nan_to_num(c) * 2, np.isfinite(c)
    return out


def leave_out(e: np.ndarray, z: np.random.Generator) -> np.ndarray:
    """Sometimes without night light, sometimes without change, so that the model does not rely on them."""
    e = e.copy()
    for part in (slice(0, 4), slice(4, 6)):
        if z.random() < LEFT_OUT:
            e[part] = 0
    return e


def backwards(e: np.ndarray) -> np.ndarray:
    """The evidence layers for the same window with the images in the opposite order."""
    e = e[[1, 0, 2, 3, 4, 5]].copy()
    e[2] *= -1
    return e
