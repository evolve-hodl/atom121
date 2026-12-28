"""What the tests of new construction share: how a place of the worldwide test is read, and how every model is counted in the same way.

The threshold is the highest one whose F1 for newly developed land stays within 0.01 of the best at the places checked by eye. Its value is
judged fairly: chosen on four fifths of the places, applied to the last fifth, in turns.
"""
import datetime as dt
import sys
from pathlib import Path

import cv2
import numpy as np

W = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(W))
from atom import combined as c, construction_network  # noqa: E402

COUNTS = W / "data/world_test_counts"  # one file per model, see keep()
cv2.setNumThreads(1)  # several places are counted at once, more threads for each would only wait for each other

THRESHOLDS = np.round(np.arange(0.04, 0.96, 0.02), 2)
CLOSE = 0.01


def world_places(folder: Path, *evidence: dict):
    """Every place of the worldwide test that all of the evidence files know (load_evidence()): its file, its name "source/file.npz", its entry in each."""
    for p in sorted(folder.glob("*/*.npz")):
        with np.load(p) as d:
            key = next((k for k in (p.name, f"{float(d['lat']):.4f}_{float(d['lon']):.4f}.npz") if all(k in e for e in evidence)), None)
        if key:
            yield p, f"{p.parent.name}/{p.name}", *(e[key] for e in evidence)


def counts(p, building, developed, ok, thresholds=THRESHOLDS) -> np.ndarray:
    """One place: for every threshold the labelled building areas, those found, false areas of at least 5 pixels, then right, wrong and missed pixels of
    newly developed land, and right, wrong and missed pixels of new buildings."""
    p = np.where(ok, np.nan_to_num(p), 0)
    n, label = cv2.connectedComponents(((building == 1) & ok).astype(np.uint8), connectivity=8)
    best = [p[label == k].max() for k in range(1, n)]
    fine, out = (building == 1) | (building == 255), []
    for t in thresholds:
        marked = p > t
        m, number, stats, _ = cv2.connectedComponentsWithStats(marked.astype(np.uint8), connectivity=8)
        touches = np.bincount(number[fine], minlength=m) > 0
        pixels = [int((a & ok).sum()) for y in (developed, building) for a in (marked & (y == 1), marked & (y == 0), ~marked & (y == 1))]
        out.append([n - 1, sum(v > t for v in best), int(((stats[1:, cv2.CC_STAT_AREA] >= 5) & ~touches[1:]).sum()), *pixels])
    return np.array(out, float)


def keep(path: Path, names: list[str], ways: dict[str, list[np.ndarray]]):
    """Stores the counts of all places. names: "source/file.npz", ways: how the model was used -> counts() of each place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, names=names, **{way: np.stack(z).astype(np.int32) for way, z in ways.items()})


def answers(d) -> tuple[np.ndarray, np.ndarray]:
    """New buildings and newly developed land of a place. Replaced buildings count as new. In the USA only newly developed land is known."""
    building, developed = np.where(d["building"] == 2, 1, d["building"]), d["developed"]
    return (developed if (building == 255).all() else building), developed


def sun_position(lat: float, day: str) -> tuple[float, float]:
    """Elevation and azimuth of the sun when Sentinel-2 passes, for images that do not say it themselves. The hour is a curve fitted to about 5,500 images:
    from 9:50 solar time in the far south to 11:20 in the north. Usually right within 1 degree of elevation and 2 degrees of azimuth."""
    year = 2 * np.pi / 365.25 * dt.date.fromisoformat(day).timetuple().tm_yday
    tilt = np.radians(-23.44) * np.cos(year + 0.172)
    hour, p = np.radians(np.polyval([8.2e-4, 0.1792, -23.71], lat)), np.radians(lat)
    height = np.arcsin(np.sin(p) * np.sin(tilt) + np.cos(p) * np.cos(tilt) * np.cos(hour))
    side = np.arctan2(-np.sin(hour) * np.cos(tilt), np.sin(tilt) * np.cos(p) - np.cos(tilt) * np.sin(p) * np.cos(hour))
    return float(np.degrees(height)), float(np.degrees(side) % 360)


def sun(d, side: str, k: int) -> tuple[float, float]:
    """The same for image k "before" or "after" of a place, as stored with the images or else calculated."""
    return d["sun_" + side][k] if "sun_" + side in d.files else sun_position(float(d["lat"]), str(d["dates_" + side][k]))


def seen(d) -> list[np.ndarray]:
    """For every image pair of a place the pixels that both images show."""
    return [~np.isnan(a).any(0) & ~np.isnan(b).any(0) for a, b in zip(d["before"], d["after"])]


def combined_layers(d, evidence):
    """Everything the combined model looks at, for one image pair of a place after the other. evidence: its entry in load_evidence(), None = nothing."""
    moved, night, centre = evidence or (None, None, None)
    lat, before, after = float(d["lat"]), d["before"].astype(np.float32), d["after"].astype(np.float32)
    nights, changes = c.night(night, centre, lat, before.shape[2:]), c.change(moved, before.shape[2:])
    for k in range(min(len(before), len(after))):
        yield c.layers(before[k], after[k], c.light(sun(d, "before", k), sun(d, "after", k), str(d["dates_before"][k]), str(d["dates_after"][k]), lat), nights, changes)


def network_maps(d, evidence, running: bool = False) -> list[np.ndarray]:
    """What the worldwide network of the app says at a place: a new building, newly developed land. evidence and running as for the trees."""
    moved, night, centre = evidence or (None, None, None)
    before, after = d["before"].astype(np.float32), d["after"].astype(np.float32)
    shape, n = before.shape[2:], min(len(before), len(after))
    lights = [construction_network.light(sun(d, "before", k), sun(d, "after", k), str(d["dates_before"][k]), str(d["dates_after"][k])) for k in range(n)]
    return c.network(zip(before, after, lights), seen(d), c.night(night, centre, float(d["lat"]), shape), c.change(moved, shape), running)


def summary(z) -> dict:
    """z: (places, 9), see counts(). Pixels of new buildings are only given where nobody knows the newly developed land."""
    areas, found, false, tp, fp, fn, tp_b, fp_b, fn_b = z.sum(0)
    if tp + fn == 0:
        tp, fp, fn = tp_b, fp_b, fn_b
    return {"areas_found": round(found / max(areas, 1), 3), "false_areas_per_place": round(false / len(z), 2), "precision": round(tp / max(tp + fp, 1), 3), "recall": round(tp / max(tp + fn, 1), 3),
            "f1": round(2 * tp / max(2 * tp + fp + fn, 1), 3), "places": len(z)}


def choose(z) -> int:
    """Number of the threshold. z: (places, thresholds, 9)"""
    _, _, _, tp, fp, fn, *_ = np.moveaxis(z.sum(0), -1, 0)
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    return int(np.flatnonzero(f1 >= f1.max() - CLOSE).max())


def fair(z, seeds: int = 20) -> list[np.ndarray]:
    """z: (places, thresholds, 9) -> for each of the 20 random splits (places, 9), every place with a threshold that was chosen without it."""
    runs = []
    for seed in range(seeds):
        fold = np.random.default_rng(seed).permutation(len(z)) % 5
        pick = np.zeros(len(z), int)
        for k in range(5):
            pick[fold == k] = choose(z[fold != k])
        runs.append(z[np.arange(len(z)), pick])
    return runs


def average(runs: list[np.ndarray], group=slice(None)) -> dict:
    """Mean summary of all splits for some of the places."""
    each = [summary(r[group]) for r in runs]
    return {k: round(float(np.mean([e[k] for e in each])), 3) for k in each[0]}


def difference(a: list[np.ndarray], b: list[np.ndarray], group=slice(None), draws: int = 1000) -> dict:
    """a minus b with a 95 % range: which places are in the test is left to chance again and again. If the range contains 0, the difference may be chance."""
    a, b = (np.stack([r[group] for r in v]) for v in (a, b))
    z, out = np.random.default_rng(0), []
    for _ in range(draws):
        places, seed = z.integers(0, a.shape[1], a.shape[1]), z.integers(0, len(a))
        x, y = summary(a[seed][places]), summary(b[seed][places])
        out.append([x[k] - y[k] for k in ("areas_found", "false_areas_per_place", "f1")])
    low, high = np.quantile(out, [0.025, 0.975], 0)
    middle = [np.mean([summary(x)[k] - summary(y)[k] for x, y in zip(a, b)]) for k in ("areas_found", "false_areas_per_place", "f1")]
    return {k: [round(float(v), 3) for v in w] for k, *w in zip(("areas_found", "false_areas_per_place", "f1"), middle, low, high)}
