"""Examine any point on Earth: compare two periods and store the result as a map image.

Each period consists of up to three images. The model judges each one separately, then the results are averaged.
That way a single cloud, a dry month or a low sun does not decide on its own.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from atom import pipeline, model
from atom.analysis import indices, short_term, change_map
from atom.sources import satellite

IMAGES = Path(__file__).resolve().parent.parent / "static" / "geo"
MAX_IMAGES = 60
MIN_DIFFERENCE = 0.45  # how much the probability of a class must change to count as a change
SINGLE = {"forest": "Forest", "grass": "Grass and shrub", "cropland": "Cropland", "built": "Built-up", "bare": "Bare soil", "water": "Water"}


def years(place: dict, since: int, until: int, sensor: str = "landsat") -> tuple[list[dict], list[dict]] | None:
    """Images around `since` (since to since+2) and around `until` (until-2 to until), without overlap."""
    center = (since + until) / 2
    group_a = [j for j in range(since, since + 3) if j < center]
    group_b = [j for j in range(until - 2, until + 1) if j > center]
    b = change_map.load_years(place, group_a + group_b, sensor, place["radius_km"])
    alt, new = ([b[j] for j in g if j in b and b[j]["meta"]["valid_share"] > 0.5] for g in (group_a, group_b))
    return (alt, new) if alt and new else None


def last_year(place: dict) -> tuple[list[dict], list[dict]] | None:
    """The last up to 3 usable months, each with the same month of the previous year (Sentinel-2, 10 m)."""
    alt, new = [], []
    for month in reversed(short_term.months(6, dt.date.today())):
        b = short_term.month_image(place, month)
        if b is None or b["meta"]["valid_share"] < 0.6:
            continue
        a = short_term.month_image(place, f"{int(month[:4]) - 1}{month[4:]}")
        if a is not None and a["meta"]["valid_share"] >= 0.6:
            alt.append(a)
            new.append(b)
        if len(new) == 3:
            break
    return (alt[::-1], new[::-1]) if new else None


def combine(images: list[dict], ground: str) -> dict:
    """One verdict from several images: average the probabilities, each pixel only over cloud-free images."""
    sensor = images[0]["meta"]["sensor"]
    if model.available(sensor) and all("swir2" in b["bands"] for b in images):
        ok = np.stack([~np.isnan(model.stacked(b)).any(0) for b in images])
        p = np.stack([model.probability(b) for b in images])
        n = ok.sum(0)
        m = (p * ok[:, None]).sum(0) / np.maximum(n, 1)
        best = m.argmax(0)
        k = {name: (n > 0) & (best == i) for i, name in enumerate(model.NAMES)}
        return {"valid": n > 0, **k, "vegetation": k["forest"] | k["grass"] | k["cropland"], "model": True, "p": m}
    return {**model.classes(images[-1], ground), "model": False}


def _store(image: np.ndarray, ident: str) -> str:
    IMAGES.mkdir(parents=True, exist_ok=True)
    name = f"image_{hashlib.md5(ident.encode()).hexdigest()[:16]}.png"
    Image.fromarray(image).save(IMAGES / name)
    for alt in sorted(IMAGES.glob("image_*.png"), key=lambda p: p.stat().st_mtime, reverse=True)[MAX_IMAGES:]:
        alt.unlink(missing_ok=True)
    return f"geo/{name}"


def _pairs(alt: list[dict], new: list[dict]) -> list[tuple[dict, dict]]:
    """Image pairs in order of time. If one side has fewer images, its last one is used again, and the newest image always takes part."""
    n = max(len(alt), len(new))
    return [(alt[min(i, len(alt) - 1)], new[min(i, len(new) - 1)]) for i in range(n)]


def _new_construction(alt: list[dict], new: list[dict]) -> tuple[np.ndarray, float] | None:
    """Apply the new construction model to every image pair and average. Sentinel-2 only."""
    g = model.accuracy().get("new_construction")
    if alt[0]["meta"]["sensor"] != "sentinel2" or not g or not (model.FOLDER / "new_construction_sentinel2.pt").exists():
        return None
    if not all("swir2" in b["bands"] for b in alt + new):
        return None
    p = np.stack([model.new_construction(a, b) for a, b in _pairs(alt, new)])
    present = ~np.isnan(p)
    return np.where(present, p, 0).sum(0) / np.maximum(present.sum(0), 1), g["threshold"]


TRIAL, TRIAL_COLOR = "New roofs (trial)", (255, 0, 200)


def _trial_new_buildings(place: dict, alt: list[dict], new: list[dict], both: np.ndarray) -> np.ndarray | None:
    """Second opinion outside Europe and the US: single new roofs from the training 4 model, first image against last."""
    if alt[0]["meta"]["sensor"] != "sentinel2" or not model.new_buildings_available(place["lat"], place["lon"]):
        return None
    if not all("swir2" in b["bands"] for b in (alt[0], new[-1])):
        return None
    threshold = json.loads((model.FOLDER / f"{model.NEW_BUILDINGS}.json").read_text())["threshold"]
    p = model.new_buildings(alt[0], new[-1])
    return change_map.clean_up(both & (np.nan_to_num(p) > threshold), 3)


def evaluate(place: dict, pair: tuple[list[dict], list[dict]]) -> dict:
    """Areas in km² plus map images: change, land cover, before, after."""
    alt, new = pair
    ka, kb = combine(alt, place["ground"]), combine(new, place["ground"])
    both = ka["valid"] & kb["valid"]
    masks = change_map.from_classes(ka, kb, both)
    if ka["model"] and kb["model"]:
        # Only count where the model judges clearly differently before and after. This removes fuzzy edges.
        def p(k, group):
            return k["p"][[model.NAMES.index(n) for n in group]].sum(0)
        groups = {"newly_built": (["built"], 1), "vegetation_gained": (["forest", "grass", "cropland"], 1), "vegetation_lost": (["forest", "grass", "cropland"], -1), "water_gained": (["water"], 1), "water_lost": (["water"], -1)}
        for name, (group, direction) in groups.items():
            masks[name] &= direction * (p(kb, group) - p(ka, group)) > MIN_DIFFERENCE
    nb = _new_construction(alt, new)
    if nb is not None:
        masks["newly_built"] = both & (nb[0] > nb[1])
        for k in masks:
            if k != "newly_built":
                masks[k] &= ~masks["newly_built"]
    masks = {k: change_map.clean_up(m) for k, m in masks.items()}
    area = pipeline.area(place)
    n = max(int(both.sum()), 1)

    def colored(parts):
        image = np.zeros((*both.shape, 4), dtype=np.uint8)
        for mask, color in parts:
            image[mask] = (*color, 255)
        return image

    def actual(image):
        rgb = indices.true_color(image["bands"])
        return np.dstack([rgb, np.where(np.isnan(image["bands"]["red"]), 0, 255).astype(np.uint8)])

    as_of = "-".join(str(int(f.stat().st_mtime)) for f in sorted([*model.FOLDER.glob("*.pt"), *model.FOLDER.glob("*.ts")]))  # new model, new image
    ident = "_".join([as_of] + [str(place[k]) for k in ("lat", "lon", "radius_km", "ground")] + [b["meta"]["id"] for b in alt + new])
    images = {"Change": _store(colored([(m, change_map.COLORS[k]) for k, m in masks.items()]), ident + "v")}
    if kb["model"]:
        images["Land cover"] = _store(colored([(kb[k], change_map.LAND_COLORS[k]) for k in SINGLE]), ident + "l")
    trial = _trial_new_buildings(place, alt, new, both)
    if trial is not None:
        images[TRIAL] = _store(colored([(trial, TRIAL_COLOR)]), ident + "t")
    images |= {"Image before": _store(actual(alt[0]), ident + "a"), "Image after": _store(actual(new[-1]), ident + "b")}
    names = SINGLE if kb["model"] else {"built": "Built-up or bare soil", "vegetation": "Vegetation", "water": "Water"}
    return {
        "since": [b["meta"]["date"] for b in alt], "until": [b["meta"]["date"] for b in new], "resolution": new[0]["meta"]["resolution_m"], "sensor": new[0]["meta"]["sensor"],
        "visible": float(both.mean()) * 100, "model": kb["model"], "new_construction_model": nb is not None,
        "areas": {t: {"before": float((ka[k] & both).sum()) / n * area, "after": float((kb[k] & both).sum()) / n * area} for k, t in names.items()},
        "changed": {k: float(m.sum()) / n * area for k, m in masks.items()},
        "trial_new_buildings_km2": float(trial.sum()) / n * area if trial is not None else None,
        "corners": satellite.corners(place["lat"], place["lon"], place["radius_km"]), "images": images,
    }
