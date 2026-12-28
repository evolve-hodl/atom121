"""Examine any point on Earth: compare two periods and store the result as a map image.

Each period consists of up to three images. The model judges each one separately, then the results are averaged.
That way a single cloud, a dry month or a low sun does not decide on its own.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from atom import combined, known, pipeline, model, progress, second_opinion, sharp, single_buildings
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
    b = change_map.load_years(place, group_a + group_b, sensor, place["radius_km"], lambda done, total, _: progress.say(f"Loading satellite images, {done} of {total}"))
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


def _combined(place: dict, period: tuple[int, int] | None, shape: tuple[int, int], single: bool = False) -> dict | None:
    """Several kinds of data at once (atom/combined.py). None for single months, before 2017, and if the model or clear images are missing."""
    try:
        found = combined.new_construction(place, *period, keep=sharp.possible(place) or single and single_buildings.possible(place)) if period else None
    except Exception as e:
        print(f"[point] combined model: {e!r}", flush=True)
        return None
    return found if found and found["p"].shape == shape else None


def _second_opinion(place: dict, alt: list[dict], new: list[dict]) -> dict | None:
    """Did the place change in a second source as well (atom/second_opinion.py)? None if it has nothing for these years or cannot be reached."""
    since, until = int(alt[0]["meta"]["date"][:4]), int(new[-1]["meta"]["date"][:4])
    try:
        progress.say("Comparing with a yearly summary of all images")
        covered = second_opinion.covered_years(since, until)
        change = second_opinion.change(place["lat"], place["lon"], place["radius_km"], *covered[:2]) if covered else None
    except Exception as e:
        print(f"[point] second opinion: {e!r}", flush=True)
        return None
    return None if change is None else {"since": covered[0], "until": covered[1], "complete": covered[2], "change": change}


def _finished_maps(place: dict, shape: tuple[int, int]) -> dict | None:
    """Solar parks and forest loss from finished maps (atom/known.py). An extra, so the measurement goes on without it if it fails."""
    try:
        return known.load(place, shape)
    except Exception as e:
        print(f"[point] finished maps: {e!r}", flush=True)
        return None


LOSS = "Forest loss"
LOSS_COLORS = [(122, 62, 92), change_map.COLORS["forest_lost"], (255, 214, 232)]  # before, in and after the period that is measured
OWN_COLOR = (255, 176, 120)  # seen by our own trees after the last year of the map


def _loss_by_time(year: np.ndarray, since: int, until: int, area: float, lost: np.ndarray) -> tuple[list, list]:
    """Forest loss of all years of the map on one image: [(pixels, colour)] and its legend. lost: everything that is gone, also what only our own trees saw."""
    parts, legend, first, last = [], [], known.forest.FIRST, known.forest.LAST
    for (a, b), color in zip(((first, since), (since + 1, until), (until + 1, last)), LOSS_COLORS):
        a, b = max(a, first), min(b, last)
        m = (year >= a) & (year <= b)
        if m.any():
            parts.append((m, color))
            legend.append({"color": "rgb({},{},{})".format(*color), "label": f"{a} to {b}" if a < b else str(a), "km2": float(m.mean()) * area})
    own = lost & (year == 0)
    if own.any():
        parts.append((own, OWN_COLOR))
        legend.append({"color": "rgb({},{},{})".format(*OWN_COLOR), "label": f"After {last}, seen in the images", "km2": float(own.mean()) * area})
    return parts, legend


def _named(facts: dict, period: tuple[int, int], masks: dict, unsure: np.ndarray, metres: float, area: float, best: dict | None) -> tuple[dict, np.ndarray, dict, dict | None]:
    """Takes solar parks out of the newly developed land and adds the forest that was lost. best: the verdict of the combined model, None if an older one judged.
    Returns all masks, those not confirmed, and what is known about both."""
    own = best and best.get("kinds") or {}  # what our own trees say (atom/kinds.py)
    parks, solar = known.solar(facts, *period, masks["newly_built"] | unsure, metres, area, best is not None, own.get("solar"), own.get("images"))
    lost, woods = known.woods(facts, *period, area, own.get("lost"))
    if solar["parks"]:
        masks = {k: m & ~parks for k, m in masks.items()} | {"new_solar": parks}
    if woods and lost.any():
        trees = ("vegetation_lost", "vegetation_gained")  # the forest map knows better what happened to them
        masks = {"forest_lost": lost} | {k: m & ~lost if k in trees else m for k, m in masks.items()}  # first, so that what was built there afterwards lies on top
    return masks, unsure & ~parks, solar, woods


TRIAL, TRIAL_COLOR = "New roofs (trial)", (255, 0, 200)


SHARP = "New buildings (2 m)"


def _sharp_new_buildings(place: dict, period: tuple[int, int] | None, best: dict | None) -> dict | None:
    """South America: new buildings with the help of a CBERS-4A image. An extra, so nothing else waits for it if it fails."""
    if not best or "layers" not in best:
        return None
    try:
        progress.say("Looking for new buildings in a sharp image")
        found = sharp.new_buildings(place, period[1], best)
    except Exception as e:
        print(f"[point] sharp image: {e!r}", flush=True)
        return None
    return found and {**found, "new": change_map.clean_up(found["new"], sharp.SMALLEST)}


SINGLE_BUILDINGS = "New buildings (map)"


def _single_new_buildings(place: dict, best: dict | None) -> dict | None:
    """Anywhere: single new buildings with the help of today's building map. An extra, so nothing else waits for it if it fails."""
    if not best or "layers" not in best:
        return None
    try:
        found = single_buildings.new_buildings(place, best)
    except Exception as e:
        print(f"[point] single buildings: {e!r}", flush=True)
        return None
    return found and {**found, "new": change_map.clean_up(found["new"], single_buildings.SMALLEST)}


def _trial_new_buildings(place: dict, alt: list[dict], new: list[dict], both: np.ndarray) -> np.ndarray | None:
    """Second opinion outside Europe and the US: single new roofs from the training 4 model, first image against last."""
    if alt[0]["meta"]["sensor"] != "sentinel2" or not model.new_buildings_available(place["lat"], place["lon"]):
        return None
    if not all("swir2" in b["bands"] for b in (alt[0], new[-1])):
        return None
    threshold = json.loads((model.FOLDER / f"{model.NEW_BUILDINGS}.json").read_text())["threshold"]
    p = model.new_buildings(alt[0], new[-1])
    return change_map.clean_up(both & (np.nan_to_num(p) > threshold), 3)


def evaluate(place: dict, pair: tuple[list[dict], list[dict]], period: tuple[int, int] | None = None, single: bool = False) -> dict:
    """Areas in km² plus map images: change, land cover, before, after. period: the two years that are compared, None if the pair shows single months.
    single: also look for single new buildings, which takes longer.
    New construction comes from the combined model where it can work, otherwise from the older one, which looks at the images only. For two years, finished
    maps and trees of our own add which of it is a solar park, and where forest was lost."""
    alt, new = pair
    background = ThreadPoolExecutor(1)
    facts = background.submit(_finished_maps, place, alt[0]["bands"]["red"].shape) if period else None  # they come from other servers than the images
    background.shutdown(wait=False)
    progress.say("Working out the land cover")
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
    best = _combined(place, period, both.shape, single) if new[0]["meta"]["sensor"] == "sentinel2" else None
    nb = (best["p"], best["threshold"]) if best else _new_construction(alt, new)
    seen = np.isfinite(best["p"]) if best else both  # it has images of its own, so clouds in the others must not hide what it found
    if nb is not None:
        masks["newly_built"] = seen & (nb[0] > nb[1])
        for k in masks:
            if k != "newly_built":
                masks[k] &= ~masks["newly_built"]
    masks = {k: change_map.clean_up(m) for k, m in masks.items()}
    opinion = _second_opinion(place, alt, new) if nb is not None and not best else None  # the combined model knows that source already
    unsure = np.zeros_like(both)
    if opinion:
        masks["newly_built"], unsure = second_opinion.split(masks["newly_built"], opinion["change"])
    area = pipeline.area(place)
    n = max(int(both.sum()), 1)
    if facts:
        progress.say("Looking up solar parks and forest loss")
        facts = facts.result()
    solar = woods = None
    if facts:
        masks, unsure, solar, woods = _named(facts, period, masks, unsure, new[0]["meta"]["resolution_m"], area, best)
    whole = [k for k in ("new_solar", "forest_lost") if k in masks]  # no cloud hides anything there

    def colored(parts):
        image = np.zeros((*both.shape, 4), dtype=np.uint8)
        for mask, color in parts:
            image[mask] = (*color, 255)
        return image

    def actual(image):
        rgb = indices.true_color(image["bands"])
        return np.dstack([rgb, np.where(np.isnan(image["bands"]["red"]), 0, 255).astype(np.uint8)])

    as_of = "-".join(str(int(f.stat().st_mtime)) for f in sorted(f for kind in ("*.pt", "*.ts", "*.npz") for f in model.FOLDER.glob(kind)))  # new model, new image
    ident = "_".join([as_of] + [str(place[k]) for k in ("lat", "lon", "radius_km", "ground")] + [b["meta"]["id"] for b in alt + new])
    images = {"Change": _store(colored([(m, change_map.COLORS[k]) for k, m in masks.items()] + [(unsure, change_map.UNSURE_COLOR)]), ident + "v" + (f"3{period}{best['change']}{best['network']}" if best else "2" if opinion else "") + "".join(f"{k}{int(masks[k].sum())}" for k in whole))}
    if kb["model"]:
        images["Land cover"] = _store(colored([(kb[k], change_map.LAND_COLORS[k]) for k in SINGLE]), ident + "l")
    if woods and sum(woods["by_year"]) + (woods["own"] or 0) >= 0.01:
        parts, legend = _loss_by_time(facts["forest"][0], *period, area, masks.get("forest_lost", np.zeros_like(both)))
        images[LOSS], woods["legend"] = _store(colored(parts), ident + f"f{period}{known.forest.VERSION}{woods['own']}"), legend
    fine = _sharp_new_buildings(place, period, best)
    if fine:
        images[SHARP] = _store(colored([(fine["new"], TRIAL_COLOR)]), ident + f"s{period}{best['change']}{fine['date']}")
    houses = _single_new_buildings(place, best) if single else None
    if houses:
        images[SINGLE_BUILDINGS] = _store(colored([(houses["new"], TRIAL_COLOR)]), ident + f"h{period}{best['change']}{houses['map']}")
    trial = None if fine or houses else _trial_new_buildings(place, alt, new, both)  # it answers the same question less well
    if trial is not None:
        images[TRIAL] = _store(colored([(trial, TRIAL_COLOR)]), ident + "t")
    images |= {"Image before": _store(actual(alt[0]), ident + "a"), "Image after": _store(actual(new[-1]), ident + "b")}
    names = SINGLE if kb["model"] else {"built": "Built-up or bare soil", "vegetation": "Vegetation", "water": "Water"}
    return {
        "since": [b["meta"]["date"] for b in alt], "until": [b["meta"]["date"] for b in new], "resolution": new[0]["meta"]["resolution_m"], "sensor": new[0]["meta"]["sensor"],
        "visible": float(both.mean()) * 100, "model": kb["model"], "new_construction_model": nb is not None,
        "combined": {k: best[k] for k in ("before", "after", "change", "night", "unread", "network")} if best else None,
        "areas": {t: {"before": float((ka[k] & both).sum()) / n * area, "after": float((kb[k] & both).sum()) / n * area} for k, t in names.items()},
        "changed": {k: float(m.sum()) / (m.size if k in whole else max(int(seen.sum()), 1) if k == "newly_built" else n) * area for k, m in masks.items()},
        "known": {"solar": solar, "forest": woods, "unread": facts["unread"]} if facts else None,
        "second_opinion": {**{k: opinion[k] for k in ("since", "until", "complete")}, "not_confirmed_km2": float(unsure.sum()) / n * area} if opinion else None,
        "trial_new_buildings_km2": float(trial.sum()) / n * area if trial is not None else None,
        "sharp_new_buildings": {"km2": float(fine["new"].sum()) / max(int(seen.sum()), 1) * area, "date": fine["date"]} if fine else None,
        "single_new_buildings": {"km2": float(houses["new"].sum()) / max(int(seen.sum()), 1) * area, "images": houses["images"], "map": houses["map"]} if houses else None,
        "corners": satellite.corners(place["lat"], place["lon"], place["radius_km"]), "images": images,
    }
