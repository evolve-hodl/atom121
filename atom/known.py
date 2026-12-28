"""What finished maps know about a place: solar parks with their names, and forest loss by year with its cause.

The models of the app say where something new was built, not what it is, and they do not look for lost forest. Two published sources fill that gap:
  solar parks  three registers laid over each other (atom/sources/solar_parks.py)
  forest       a map of the year in which trees disappeared, and one of the causes (atom/sources/forest.py)

When a park is new. The registers often disagree by a year, so a single one is not enough:
  - at least two of them date it to the period and none says that it is older: its whole outline counts as newly developed, also where the models saw nothing
  - at least two of them say that it is older: it stays out of it
  - anything else is open: what the models marked inside it is called a solar park, if that is at least a third of the outline. Nothing is added
The outlines end in mid-2024, the reports in February 2026. A report gives a point and the power of a park. If the models marked new land there, and if its size
fits the power, it gets the name of the park (_at). This was only tested with what the combined model marks, so the older ones do not take part.
How often this is right was checked by eye and against the official register of the USA: models/known_maps.json.

All of these maps end some time. If trees of our own recognised solar parks or lost forest in the images as well (atom/kinds.py), that is added: new land next to
a park that is part of it, parks that were built after the outlines end, and forest lost after the last year of the map.

When our trees alone may name a park. Up to 2024 never, because the registers miss few parks, and more than half of what they do not know is something else.
After that there are no outlines of new parks, so it needs a sign that does not come from a register. A field gets the name if
  - the images alone, without the yearly descriptions, show at least 3 hectares of it
  - or if a park lies within 2 km: one of the registers, or a field like the one above
This was chosen at 1,990 places of the training, as if the registers had ended before the period, each judged by trees that had not seen it: 90% of the new parks
that our trees see got a name, and 117 of the 127 areas with a name that could be checked were new parks. Of the others about half were one, 12 of 24. They are
only mentioned.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from rasterio.warp import transform, transform_bounds

from atom import kinds
from atom.sources import forest, satellite, solar_parks

MARKED = 1 / 3  # share of an outline that the models have to mark
FRINGE = 50  # metres around a park in which marked land belongs to it: fences, roads, the edge of a pixel
NEAR = 200  # metres between the point of a report and the park it means, more for large parks
HECTARES = 0.2, 2, 8  # of land for every megawatt: the least that has to be marked, the usual need, the most
LEAST_PARK = 1  # hectare that has to be marked where only a report knows of a park
OWN = 0.5  # hectares, the smallest solar park that our own trees may add. Smaller ones were not tested
APART = 300  # metres between two fields of a park. In the registers, neighbours are mostly one park up to this gap (59% from 200 to 300 metres), then two
SURE = 3  # hectares. If the images alone show that much of a field, it needs no neighbour
NEIGHBOUR = 2000  # metres. If there is a park that close, what our own trees add is mostly right
SMALLEST = 6  # pixels, like everything else on the change map
PATIENCE = 90  # seconds to wait for a map. They are loaded while the images are judged, so this is hardly ever needed
LEAST = 0.02  # share of the area that has to have been forest in 2000, otherwise there is nothing to say about it


def load(place: dict, shape: tuple[int, int]) -> dict:
    """Everything that does not depend on the years, on the pixels of the images of a place. The two maps of the forest come from the internet: None where one
    could not be read, and its name in "unread"."""
    where = place["lat"], place["lon"], place["radius_km"], shape
    out, pool = {"forest": None, "cause": None, "unread": []}, ThreadPoolExecutor(2)
    jobs = {"forest": pool.submit(forest.loss, *where), "cause": pool.submit(forest.cause, *where)}
    pool.shutdown(wait=False)  # what comes too late still lands in the cache
    for name, job in jobs.items():
        try:
            out[name] = job.result(timeout=PATIENCE)
        except Exception as e:
            print(f"[known] {name}: {e!r}", flush=True)
            out["unread"].append(name)
    bbox = satellite.bbox_around_point(*where[:3])
    return out | {"outlines": [o | {"mask": m} for o in solar_parks.outlines(bbox) if (m := _draw(o["rings"], place, shape)).sum() >= SMALLEST],
                  "listed": [p | {"at": _pixels([p["lon"]], [p["lat"]], place, shape)[0]} for p in solar_parks.without_outline(bbox)], "close": _close(place, shape)}


def _pixels(lon, lat, place: dict, shape: tuple[int, int]) -> np.ndarray:
    """Column and row of points on the images. A pixel is where its centre is."""
    grid = satellite._grid(place["lat"], place["lon"])
    x0, y0, x1, y1 = transform_bounds("EPSG:4326", grid, *satellite.bbox_around_point(place["lat"], place["lon"], place["radius_km"]), densify_pts=21)
    x, y = (np.array(v) for v in transform("EPSG:4326", grid, lon, lat))
    return np.stack([(x - x0) / (x1 - x0) * shape[1], (y1 - y) / (y1 - y0) * shape[0]], 1) - 0.5


def _draw(rings: list[np.ndarray], place: dict, shape: tuple[int, int], edge: int = 0) -> np.ndarray:
    """An outline as pixels of the images. Rings inside others are holes. edge: pixels to add on every side."""
    mask = np.zeros((shape[0] + 2 * edge, shape[1] + 2 * edge), np.uint8)
    cv2.fillPoly(mask, [np.round((_pixels(*r.T, place, shape) + edge) * 16).astype(np.int32) for r in rings], 1, shift=4)  # sixteenths of a pixel
    return mask.astype(bool)


def _reach(parks: np.ndarray, metres: float) -> np.ndarray:
    """Pixels that are at most NEIGHBOUR metres away from the marked ones."""
    return cv2.distanceTransform((~parks).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * metres <= NEIGHBOUR if parks.any() else np.zeros(parks.shape, bool)


def _close(place: dict, shape: tuple[int, int]) -> np.ndarray:
    """Where a park of the registers, old or new, is at most NEIGHBOUR metres away. It can also lie outside the images."""
    metres = 2000 * place["radius_km"] / max(shape)
    edge = int(np.ceil(NEIGHBOUR / metres))
    around = satellite.bbox_around_point(place["lat"], place["lon"], place["radius_km"] + NEIGHBOUR / 1000)
    parks = np.zeros((shape[0] + 2 * edge, shape[1] + 2 * edge), bool)
    for o in solar_parks.outlines(around):
        parks |= _draw(o["rings"], place, shape, edge)
    for p in solar_parks.without_outline(around):
        x, y = np.clip(np.round(_pixels([p["lon"]], [p["lat"]], place, shape)[0]).astype(int) + edge, 0, (parks.shape[1] - 1, parks.shape[0] - 1))
        parks[y, x] = True
    return _reach(parks, metres)[edge:edge + shape[0], edge:edge + shape[1]]


def is_new(years: list[int], since: int, until: int) -> bool | None:
    """Was a park built after `since` and until `until`? None if the registers leave it open. years: one for each register that has one."""
    if since < solar_parks.FIRST:  # "2017 or before" says nothing about a period that starts earlier
        years = [y for y in years if y != solar_parks.FIRST]
    fits, older = sum(since < y <= until for y in years), sum(y < since for y in years)
    return True if fits >= 2 and not older else False if older >= 2 else None


def _built(years: list[int]) -> list[int]:
    """The middle one of the years, or two of them if there is none."""
    n = len(years)
    return sorted({years[(n - 1) // 2], years[n // 2]}) if n else []


def _at(point: np.ndarray, mw: float | None, patches: np.ndarray, metres: float) -> int:
    """Number of the patch of marked land that a report means with a point, 0 if there is none. The point can lie anywhere in the park, or a little next to it,
    so the closest patch counts that is not farther away than a park of this power is wide and has a size that fits."""
    count = np.bincount(patches.ravel()) * metres ** 2 / 1e4  # hectares
    fits = (count >= max(LEAST_PARK, HECTARES[0] * (mw or 0))) & (count <= HECTARES[2] * mw if mw else True)
    fits[0] = False
    r, c = np.nonzero(fits[patches])
    away = np.hypot(c - point[0], r - point[1]) * metres
    return int(patches[r[away.argmin()], c[away.argmin()]]) if len(r) and away.min() <= max(NEAR, np.sqrt(HECTARES[1] * (mw or 0) * 1e4 / np.pi)) else 0


def _join(parks: dict, alone: list[np.ndarray], metres: float) -> None:
    """Fields of one park can lie apart, but no outline shows yet which ones belong together. Those that only our own trees know (alone, their pixels) are added to
    the closest park that a report names, as long as no gap on the way is wider than APART and the size fits the power. Others that lie together are one park
    without a name."""
    if not alone:
        return
    told, size = [p for p in parks.values() if p["by"] == "report"], 2 * round(APART / 2 / metres) + 1
    fields = np.logical_or.reduce(alone + [p["pixels"] for p in told])
    group = cv2.connectedComponents(cv2.dilate(fields.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))), connectivity=8)[1]
    away = [cv2.distanceTransform((~p["pixels"]).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) for p in told]
    for m in sorted(alone, key=lambda m: -m.sum()):
        k = group[m][0]
        its = [(d[m].min(), i) for i, (p, d) in enumerate(zip(told, away)) if group[p["pixels"]][0] == k and (not p["mw"] or (p["pixels"] | m).sum() * metres ** 2 / 1e4 <= HECTARES[2] * p["mw"])]
        p = told[min(its)[1]] if its else parks.setdefault(("model", k), {"name": None, "mw": None, "years": [], "building": False, "by": "model", "pixels": np.zeros(m.shape, bool)})
        p["pixels"] |= m


def solar(facts: dict, since: int, until: int, marked: np.ndarray, metres: float, area: float, by_report: bool = True, seen: np.ndarray | None = None,
          shown: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """New solar parks. marked: what the models call newly developed, metres: size of a pixel, area: km² of the whole image, by_report: whether marked land may
    get its name from a report alone, seen: what our own trees take for new solar parks, shown: the part of it that the images alone show. None if they did not
    judge.
    Returns their pixels and what is known about them, the largest first:
      parks     name, mw (None = unknown), years, km2 inside the image, building = still being built when the report was written,
                by = "registers" (they agree that it is new), "outline" (only the models say that it is new), "report" (the models marked something new at
                a point that a report names, see _join() for its other fields) or "model" (only our own trees say that it is a solar park)
      standing  number of parks that were there before, or whose year is open and where the models marked nothing
      listed    named parks without an outline that started in the period or are being built, and that could not be measured
      reports   month in which the reports were written
      alone     km² of the parks above that only our own trees take for one
      maybe     km² that they also take for a park, but that are more often something else: the outlines cover the whole period, or the images alone show too
                little of it and no park is nearby. They stay what they were on the map
      beside    km² of other marked land that touches the parks. Outlines are not always complete, so it may belong to them. In a check by eye it did in
                about half of the cases, too few to count it"""
    size = 2 * round(FRINGE / metres) + 1
    pixel, new, parks, others = area / marked.size, np.zeros(marked.shape, bool), {}, set()
    seen = np.zeros(marked.shape, bool) if seen is None else seen & ~np.logical_or.reduce([np.zeros(marked.shape, bool)] + [o["mask"] for o in facts["outlines"] if is_new(o["years"], since, until) is False])
    shown = np.zeros(marked.shape, bool) if shown is None else shown
    marked = marked | seen
    for o in facts["outlines"]:
        sure = is_new(o["years"], since, until)
        if not sure and (sure is False or marked[o["mask"]].mean() < MARKED):
            others.add(o["park"])
            continue
        around = cv2.dilate(o["mask"].astype(np.uint8), np.ones((size, size), np.uint8)).astype(bool)
        found = (o["mask"] if sure else np.zeros(marked.shape, bool)) | (marked & around)
        p = parks.setdefault(o["park"], {"name": None, "mw": None, "years": [], "building": False, "by": "outline", "pixels": np.zeros(marked.shape, bool), "most": 0})
        p["pixels"] |= found & ~new
        p["by"] = "registers" if sure else p["by"]
        if o["plant"] and o["mask"].sum() > p["most"]:
            p |= {"name": o["plant"]["name"], "mw": o["plant"]["mw"], "most": o["mask"].sum()}
        p["years"] += o["years"]
        new |= found
    fields = cv2.connectedComponents((seen | new).astype(np.uint8), connectivity=8)[1]  # outlines are not always complete: what touches a park and looks like one belongs to it
    for p in sorted(parks.values(), key=lambda p: -p["pixels"].sum()):
        more = np.isin(fields, np.unique(fields[p["pixels"]])) & seen & ~new
        p["pixels"] |= more
        new |= more
    left = marked & ~new  # fields of one park often lie apart, with roads in between
    patches = cv2.connectedComponents(cv2.morphologyEx(left.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((size, size), np.uint8)))[1] * left
    listed = []
    r, c = np.nonzero(new)
    for p in sorted(facts["listed"], key=lambda p: -(p["mw"] or 0)):
        same = len(r) and np.hypot(c - p["at"][0], r - p["at"][1]).min() * metres <= NEAR  # another entry for a park that is named already
        if not same and (p["building"] or p["year"] and since < p["year"] <= until):
            k = _at(p["at"], p["mw"], patches, metres) if by_report else 0
            if k:
                parks["report", k] = {"name": p["name"], "mw": p["mw"], "years": [p["year"]] if p["year"] else [], "building": p["building"], "by": "report", "pixels": patches == k}
                new |= patches == k
                patches[patches == k] = 0
            else:
                listed.append({k: p[k] for k in ("name", "mw", "year", "building")})
    left, alone, maybe = seen & ~new, [], 0
    patches = cv2.connectedComponents(cv2.morphologyEx(left.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((size, size), np.uint8)))[1] * left
    large = np.flatnonzero(np.bincount(patches.ravel())[1:] * metres ** 2 >= 1e4 * OWN) + 1
    if len(large):  # neighbours that the registers do not know, or only as a point
        sure = np.bincount(patches[left & shown], minlength=patches.max() + 1) * metres ** 2 >= 1e4 * SURE
        close = facts["close"] | _reach(np.logical_or.reduce([sure[patches]] + [p["pixels"] for p in parks.values() if p["by"] == "report"]), metres)
    for k in large:
        if until > solar_parks.OUTLINES and close[patches == k].any():
            alone.append(patches == k)
            new |= patches == k
        else:
            maybe += float((patches == k).sum()) * pixel
    _join(parks, alone, metres)
    touching = cv2.connectedComponents((marked & ~new).astype(np.uint8), connectivity=8)[1]
    beside = np.isin(touching, np.setdiff1d(touching[cv2.dilate(new.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0], [0]))
    known = [{"years": _built(sorted(p["years"])), "km2": float(p["pixels"].sum()) * pixel} | {k: p[k] for k in ("name", "mw", "building", "by")} for p in parks.values()]
    return new, {"parks": sorted(known, key=lambda p: -p["km2"]), "beside": float(beside.sum()) * pixel, "standing": len(others - set(parks)), "listed": listed, "reports": solar_parks.REPORTS,
                 "alone": float(sum(m.sum() for m in alone)) * pixel, "maybe": maybe}


def woods(facts: dict, since: int, until: int, area: float, seen: kinds.Lost | None = None) -> tuple[np.ndarray | None, dict | None]:
    """Forest that was lost after `since` and until `until`. seen: what our own trees say about the images of `until`, None if they did not judge. They only count
    for the time after the last year of the map, and where it still saw trees. Returns the pixels and
      first, last  the years of the map that lie in the period, None if there are none
      km2, share   what was lost in them, also as a share of the forest of 2000 (percent)
      by_year      km² for every year of the map
      forest       percent of the area that was forest in 2000
      causes       [cause, percent of the lost area], the most frequent first. Empty if it is unknown
      own          km² that our own trees add to what the map says, not part of km2 and share. None if they did not judge
      hidden       percent of the forest that clouds hid from them
    None if the map could not be read or if there was hardly any forest."""
    if facts["forest"] is None or facts["forest"][1].mean() < LEAST:
        return None, None
    (year, trees), pixel = facts["forest"], area / facts["forest"][0].size
    first, last = max(since + 1, forest.FIRST), min(until, forest.LAST)
    lost = (year >= first) & (year <= last)
    own = seen.within(trees & (year == 0)) if seen is not None and until > forest.LAST else None
    causes = []
    if facts["cause"] is not None and lost.any():
        n = np.bincount(facts["cause"][lost], minlength=max(forest.CAUSES) + 1)[1:]
        causes = [[forest.CAUSES[k + 1], 100 * n[k] / max(n.sum(), 1)] for k in np.argsort(-n) if n[k]]
    return lost if own is None else lost | own, {"first": first if first <= last else None, "last": last if first <= last else None, "km2": float(lost.sum()) * pixel, "share": 100 * lost.sum() / max(trees.sum(), 1),
                  "by_year": [float(v) * pixel for v in np.bincount(year[year > 0] - forest.FIRST, minlength=forest.LAST - forest.FIRST + 1)], "from": forest.FIRST,
                  "forest": 100 * float(trees.mean()), "causes": causes, "own": None if own is None else float(own.sum()) * pixel,
                  "hidden": None if own is None else seen.hidden(trees & (year == 0))}
