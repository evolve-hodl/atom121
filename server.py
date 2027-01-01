"""atom121: local web server for the interface in web/.

  .venv/bin/python server.py        http://localhost:8522

The browser gets finished findings (atom/findings.py) as JSON. Stored findings are served at once and rebuilt in the
background when they are older than a few hours. Slow work (measuring a new location) runs as a job the browser polls.
Listens on this computer only.
"""
from __future__ import annotations

import contextlib
import datetime as dt
import io
import json
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
import uvicorn
from PIL import Image
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from atom import all_buildings, buildings, cache, combined, construction_network, development, discover, findings, kinds, mining_monitor, model, point, progress, sharp, single_buildings, watchlist, world_view
from atom.analysis import change_map
from atom.sources import cbers, crypto, forest, geodata, satellite, wayback

ROOT = Path(__file__).resolve().parent
PORT = 8522
HOSTS = {f"localhost:{PORT}", f"127.0.0.1:{PORT}"}
MAX_AGE_HOURS = {"campuses": 6, "places": 24, "shipping": 12, "crops": 24, "own": 0}
GROWTH_COLORS = [(250, 190, 216), (238, 96, 158), (201, 24, 107)]  # oldest to newest, pale to strong

refreshing: set[str] = set()
jobs: dict[str, dict] = {}
worker = ThreadPoolExecutor(1)   # one measurement at a time: the models need the memory
lock = threading.Lock()


class Problem(Exception):
    """An error with a sentence for the person in front of the screen."""


# ---------------------------------------------------------------- findings

def refresh(force: bool = False) -> None:
    """Rebuild themes that are too old, one after the other, without blocking anyone."""
    if not lock.acquire(blocking=False):
        return
    try:
        old = {t for t in findings.THEMES if force or findings.age_hours(t) > MAX_AGE_HOURS[t]}
        due = [t for t in findings.THEMES if t in old or t == "shipping" and geodata.state().get("failed")]
        refreshing.update(due)
        for theme in due:
            try:
                if theme == "shipping":
                    before = geodata.state().get("days")
                    if geodata.build_all()["days"] == before and theme not in old:
                        continue  # the source refused again, nothing new to show
                findings.build(theme)
            except Exception:
                traceback.print_exc()
            finally:
                refreshing.discard(theme)
    finally:
        refreshing.clear()
        lock.release()


def everything() -> list[dict]:
    return [f for t in findings.THEMES for f in findings.load(t)]


HEAVY = ("charts", "measurements", "limits", "checks", "milestones", "activity")


async def api_findings(request: Request) -> JSONResponse:
    def collect():
        entries = sorted(everything(), key=lambda f: -f["score"])
        return {"themes": findings.THEMES, "refreshing": sorted(refreshing), "ages": {t: findings.age_hours(t) if findings.age_hours(t) < 1e6 else None for t in findings.THEMES},
                "findings": [{k: v for k, v in f.items() if k not in HEAVY} for f in entries]}
    return JSONResponse(await run_in_threadpool(collect))


async def api_finding(request: Request) -> JSONResponse:
    f = next((f for f in await run_in_threadpool(everything) if f["id"] == request.path_params["id"]), None)
    if not f:
        raise Problem("This location is no longer in the list.")
    return JSONResponse(f)


async def api_world(request: Request) -> JSONResponse:
    return JSONResponse(await run_in_threadpool(world_view.overview) or {})


async def api_area(request: Request) -> JSONResponse:
    a = await run_in_threadpool(world_view.area, request.path_params["kind"], request.path_params["id"])
    if not a:
        raise Problem("There are no numbers for this area.")
    return JSONResponse(a)


async def api_discoveries(request: Request) -> JSONResponse:
    """All finds of the worldwide scan, or only those of one country, region or kind for other pages."""
    q = request.query_params
    if any(q.get(k) for k in ("country", "region", "kind", "limit")):
        limit = int(q["limit"]) if q.get("limit", "").isdigit() else 5
        return JSONResponse(await run_in_threadpool(discover.finds, q.get("country", ""), q.get("region", ""), q.get("kind", ""), limit))
    return JSONResponse(await run_in_threadpool(discover.overview))


async def api_discovery(request: Request) -> Response:
    if request.path_params["id"].endswith(".png"):
        png = await run_in_threadpool(discover.mark, request.path_params["id"][:-4])
        return Response(png, media_type="image/png", headers={"Cache-Control": "no-cache"}) if png else Response(status_code=404)
    f = await run_in_threadpool(discover.one, request.path_params["id"])
    if not f:
        raise Problem("This find is no longer in the list.")
    return JSONResponse(f)


async def api_refresh(request: Request) -> JSONResponse:
    threading.Thread(target=refresh, args=(True,), daemon=True).start()
    return JSONResponse({"ok": True})


async def api_compare(request: Request) -> JSONResponse:
    def collect():
        countries = [c for c in geodata.read("countries").values() if c.get("import") is not None and (c.get("import_t") or 0) >= 300_000]
        return {"campuses": findings.load("campuses"), "places": [{k: v for k, v in f.items() if k != "charts"} for f in findings.load("places")],
                "shipping": [{k: v for k, v in f.items() if k != "charts"} for f in findings.load("shipping")], "crops": [{k: v for k, v in f.items() if k != "charts"} for f in findings.load("crops")],
                "countries": sorted(countries, key=lambda c: -c["import_t"])[:16], "unsure": geodata.UNSURE, "silent_countries": findings.SILENT_COUNTRIES}
    return JSONResponse(await run_in_threadpool(collect))


async def api_network(request: Request) -> JSONResponse:
    """Bitcoin network as context for the campuses."""
    def collect():
        s = crypto.hashrate("3y")["hashrate_ehs"].rolling(7).mean().dropna()
        n = crypto.next_adjustment()
        year = s[s.index <= s.index[-1] - np.timedelta64(365, "D")]
        return findings._plain({"points": findings.points(s.iloc[::-1].iloc[::7].iloc[::-1], 0), "now": s.iloc[-1], "year": 100 * (s.iloc[-1] / year.iloc[-1] - 1), "next": n["estimated_change_percent"], "next_date": str(n["date"].date())})
    try:
        return JSONResponse(await run_in_threadpool(collect))
    except Exception as e:
        print(f"[server] network: {e!r}", flush=True)
        raise Problem("mempool.space is not responding right now.")


async def api_reliability(request: Request) -> JSONResponse:
    a = model.accuracy()
    w = world_view.read("world.json") or {}
    return JSONResponse(findings._plain({"finds": discover.reliability(), "world": {**w["check"], "area": w["world"]["built"], "able": sum(c["built"]["ok"] for c in w["countries"]), "clear": sum(c["built"]["sig"] for c in w["countries"])} if w.get("check") else None,
                                         "maps": a.get("known_maps"), "kinds": (kinds.info() or {}).get("test"), "land_cover": a.get("land_cover", {}), "new_construction": {k: v for k, v in a.get("new_construction", {}).items() if k != "history"}, "combined": (a.get(construction_network.NAME if combined.second_judge() else combined.NAME) or {}).get("test"), "buildings": buildings.accuracy(),
                                         "rules": (a.get("interpretation") or {}).get("rules", {}), "counties": (a.get("interpretation") or {}).get("counties"), "schedule": mining_monitor.reliability(), "heat": mining_monitor.heat_test()}))


async def api_map(request: Request) -> JSONResponse:
    """Everything the map needs besides the findings: imagery versions and NASA layers."""
    def collect():
        try:
            every = wayback.versions()
        except Exception as e:
            print(f"[server] wayback: {e!r}", flush=True)
            every = []
        per_year = {v["date"][:4]: v for v in every}
        imagery = [{"date": v["date"], "url": v["url"].replace("{level}", "{z}").replace("{row}", "{y}").replace("{col}", "{x}")} for v in per_year.values()]
        info = geodata.TARGET / "info.json"
        d = json.loads(info.read_text()) if info.exists() else {}
        return {"imagery": imagery, "nasa": d.get("nasa", {}), "version": d.get("version", 0), "until": d.get("until", ""), "silent_areas": findings.SILENT_AREAS, "silent_countries": findings.SILENT_COUNTRIES, "metrics": geodata.METRICS,
                "layers": [p.stem for p in geodata.TARGET.glob("*.geojson")], "first_year": 1985, "last_year": satellite.available_years("landsat", 1985)[-1],
                "categories": {k: v["name"] for k, v in watchlist.load_rules().items()}, "naip_buildings": buildings.available(),
                "single_buildings": {"first_year": combined.FIRST_YEAR, "largest_km": single_buildings.LARGEST_KM} if single_buildings.available() and combined.available() else None}
    return JSONResponse(await run_in_threadpool(collect))


# ---------------------------------------------------------------- where exactly did it grow?

def growth(place: dict) -> dict | None:
    """Pixels that turned from not built-up to built-up and stayed that way, coloured by period."""
    maps = {y: m[0] for y in range(development.FIRST_YEAR, dt.date.today().year + 1) if (m := development.class_map(place, y, read_only=True)) is not None and (m[0] != development.EMPTY).mean() >= development.MIN_VISIBLE}
    if len(maps) < 6:
        return None
    years = list(maps)
    stacked = np.stack(list(maps.values()))
    built, seen = stacked == model.NAMES.index("built"), (stacked != development.EMPTY).all(0)
    before = built[:3].mean(0) > 0.34           # built-up in more than one of the first three years: not new
    after = built[-3:].mean(0) > 0.6            # at least two of the last three years
    new = change_map.clean_up(seen & ~before & after, 8)
    first = np.full(new.shape, len(years) - 1)  # first year from which on it is built-up nearly all the time
    for i in range(len(years) - 1, 0, -1):
        first[built[i] & (built[i:].mean(0) >= 0.75)] = i
    groups = np.array_split(np.arange(1, len(years)), 3)
    image, legend = np.zeros((*new.shape, 4), np.uint8), []
    km2 = (2 * place["half_width_km"]) ** 2 / new.size
    for g, color in zip(groups, GROWTH_COLORS):
        mask = new & np.isin(first, g)
        image[mask] = (*color, 235)
        legend.append({"label": f"{years[g[0]]} to {years[g[-1]]}", "color": "rgb({},{},{})".format(*color), "km2": round(float(mask.sum() * km2), 1)})
    out = io.BytesIO()
    Image.fromarray(image).save(out, "PNG")
    return {"png": out.getvalue(), "legend": legend, "corners": satellite.corners(place["lat"], place["lon"], place["half_width_km"])}


growth_cache: dict[str, dict] = {}


async def api_growth(request: Request) -> Response:
    ident = request.path_params["id"]

    def find():
        if ident not in growth_cache:
            place = next((p for p in development.test_locations() if findings.ident("places", p["name"]) == ident), None)
            result = growth(place) if place else None
            if not result:
                raise Problem("There are not enough clear images for this location.")
            growth_cache[ident] = result
        return growth_cache[ident]
    g = await run_in_threadpool(find)
    if request.url.path.endswith(".png"):
        return Response(g["png"], media_type="image/png")
    return JSONResponse({"url": f"/api/growth/{ident}.png", "legend": g["legend"], "corners": g["corners"]})


# ---------------------------------------------------------------- measuring any location

def coordinates(d: dict) -> tuple[float, float]:
    try:
        lat, lon = round(float(d["lat"]), 5), round(float(d["lon"]), 5)
    except (KeyError, TypeError, ValueError):
        raise Problem("The coordinates are missing.")
    if not (-80 <= lat <= 80 and -180 <= lon <= 180):
        raise Problem("Satellite images are only available between 80° south and 80° north.")
    return lat, lon


def start_job(work) -> JSONResponse:
    if sum(j["state"] in ("waiting", "running") for j in jobs.values()) >= 4:
        raise Problem("Four measurements are already waiting. Please let them finish first.")
    ident = uuid.uuid4().hex[:12]
    jobs[ident] = {"state": "waiting"}

    def run():
        jobs[ident] = {"state": "running"}
        progress.listener.set(lambda text: jobs[ident].update(step=text))
        try:
            jobs[ident] = {"state": "done", "result": findings._plain(work())}
        except Problem as e:
            jobs[ident] = {"state": "failed", "message": str(e)}
        except Exception:
            traceback.print_exc()
            jobs[ident] = {"state": "failed", "message": "The satellite images could not be loaded. Check the internet connection and try again."}
    worker.submit(run)
    for old in list(jobs)[:-30]:
        if jobs[old]["state"] in ("done", "failed"):
            jobs.pop(old, None)
    return JSONResponse({"job": ident})


async def api_job(request: Request) -> JSONResponse:
    j = jobs.get(request.path_params["id"])
    if not j:
        raise Problem("This measurement is no longer available. Please start it again.")
    return JSONResponse(j)


async def api_measure(request: Request) -> JSONResponse:
    d = await request.json()
    lat, lon = coordinates(d)
    radius = float(d.get("radius_km", 2))
    if not 0.5 <= radius <= 6:
        raise Problem("The area must be between 1 and 12 km wide.")
    place = {"lat": lat, "lon": lon, "radius_km": radius, "ground": "desert" if d.get("ground") == "desert" else "normal", "name": "point"}
    last_year = d.get("period") == "year"
    since, until = int(d.get("since", 2018)), int(d.get("until", dt.date.today().year))
    if not last_year and not 1985 <= since < until <= dt.date.today().year:
        raise Problem("The first year must be before the second.")

    def work():
        # From 2017 there is Sentinel-2: three times as sharp, and the new construction model only works with it
        pair = point.last_year(place) if last_year else point.years(place, since, until, "sentinel2" if since >= 2017 else "landsat")
        if not pair:
            raise Problem("There is no usable image pair for this period, mostly because of clouds. Try other years.")
        e = point.evaluate(place, pair, None if last_year else (since, until), bool(d.get("single")))
        names = {k: n for k, n in change_map.COLOR_NAMES.items() if k in e["changed"]}
        if e["combined"]:
            names["newly_built"] = "Newly developed"
        if "new_solar" in names:
            names["newly_built"] = "Other new development"
        if "forest_lost" in names:
            names["vegetation_lost"] = "Other vegetation lost"
        e["colors"] = {"Change": [{"color": "rgb({},{},{})".format(*change_map.COLORS[k]), "label": n, "km2": e["changed"][k]} for k, n in names.items()],
                       "Land cover": [{"color": "rgb({},{},{})".format(*change_map.LAND_COLORS[k]), "label": n} for k, n in point.SINGLE.items()]}
        if point.LOSS in e["images"]:
            e["colors"][point.LOSS] = e["known"]["forest"].pop("legend")
        if e["second_opinion"]:
            e["colors"]["Change"].insert(1, {"color": "rgb({},{},{})".format(*change_map.UNSURE_COLOR), "label": change_map.UNSURE_NAME, "km2": e["second_opinion"]["not_confirmed_km2"]})
        if e.get("trial_new_buildings_km2") is not None:
            e["colors"][point.TRIAL] = [{"color": "rgb({},{},{})".format(*point.TRIAL_COLOR), "label": "New roof (trial model)", "km2": e["trial_new_buildings_km2"]}]
        if e["sharp_new_buildings"]:
            e["colors"][point.SHARP] = [{"color": "rgb({},{},{})".format(*point.TRIAL_COLOR), "label": "New building", "km2": e["sharp_new_buildings"]["km2"]}]
        if e["single_new_buildings"]:
            e["colors"][point.SINGLE_BUILDINGS] = [{"color": "rgb({},{},{})".format(*point.TRIAL_COLOR), "label": "New building", "km2": e["single_new_buildings"]["km2"]}]
        g = model.accuracy()
        lc, nc = g.get("land_cover", {}).get(e["sensor"]), g.get("new_construction", {}).get("test")
        e["accuracy"] = (f"New construction: {nc['precision'] * 100:.0f}% of what the model marks is really new, and it finds {nc['recall'] * 100:.0f}% of it (tested in cities it had never seen)." if e["new_construction_model"] and nc else
                         f"Built-up land: {lc['built_precision'] * 100:.0f}% of what the model marks is correct (tested at places it had never seen)." if lc and e["model"] else "An older colour rule was used here. It often confuses bare ground with buildings.")
        if e["combined"]:
            last = e["combined"]["change"]  # last year of the yearly summary
            two = e["combined"]["network"]
            v = g[construction_network.NAME if two else combined.NAME]["test"]["checked by eye"]["all places"]["without change" if not last else "all data" if last == until else "running year"]
            e["accuracy"] = (f"New construction: {v['precision'] * 100:.0f}% of the marked land is really new, and {v['recall'] * 100:.0f}% of it is found"
                             f" ({v['places']:.0f} places worldwide the model{'s' if two else ''} had never seen, checked by eye). Single houses are mostly too small to be found."
                             f"{' Non-commercial use only.' if two else ''}")
        maps, own = g.get("known_maps", {}), g.get(kinds.NAME, {}).get("test")
        if maps and "new_solar" in e["changed"]:
            v, w = maps["by eye"]["new solar parks"], maps["by eye"]["parks named by a report"]
            by = {p["by"] for p in e["known"]["solar"]["parks"]}
            if by - {"report", "model"}:
                e["accuracy"] += f" Solar parks from registers: {v['right']} of {v['judged']} that count as new were really new between 2018 and 2023 (images compared by an AI model)."
            if "report" in by:
                e["accuracy"] += f" Newly developed land named by a report: {w['right']} of {w['judged']} patches were solar parks (images compared by an AI model)."
            if own and e["known"]["solar"]["alone"]:
                v = own["solar parks"]["no register knows it"]["2023 to 2026"]["named"]
                e["accuracy"] += f" Solar parks that only the images show: {v['right']} of {v['judged']} such areas at places worldwide were new solar parks between 2023 and 2026 (images compared by an AI model)."
        if maps and "forest_lost" in e["changed"] and e["known"]["forest"]["km2"]:
            v = maps["by eye"]["forest loss"]
            e["accuracy"] += (f" Forest loss from a published map: {v['right']} of {v['judged']} marked areas were really lost between 2018 and 2023 (images compared by an AI model). Its causes were right at {maps['causes']['right'] * 100:.0f}%"
                              f" of {maps['causes']['points']:,} points judged by people.")
        if own and "forest_lost" in e["changed"] and e["known"]["forest"]["own"]:
            v = own["lost forest"]["running year"]["with the rule about the time of the year"]
            e["accuracy"] += (f" Forest loss after {forest.LAST} is recognised in the images: at places worldwide {v['last year']['share'] * 100:.0f}% of the areas lost in the last year were found,"
                              f" and a later map confirmed {v['confirmed_by_the_later_map'] * 100:.0f}% of what was marked.")
        t = g.get(model.NEW_BUILDINGS, {}).get("test", {}).get("without_radar")
        if e.get("trial_new_buildings_km2") is not None and t:
            e["accuracy"] += (f" Trial layer “{point.TRIAL}”: a second model that marks single new roofs. In countries it had never seen, {t['precision'] * 100:.0f}% of what it marked was new"
                              f" and it found {t['recall'] * 100:.0f}% of the new roofs. It misses large bright halls, so it does not replace the main result. Non-commercial use only.")
        s = g.get(sharp.NAME, {}).get("test", {}).get("with CBERS")
        if e["sharp_new_buildings"] and s:
            small = s["areas_found"]
            e["accuracy"] += (f" Layer “{point.SHARP}”: looks for single new buildings with the help of a CBERS-4A image of {e['sharp_new_buildings']['date']}. In cities it had never seen it found"
                              f" {small['500 to 2,000 m2']['found'] * 100:.0f}% of new areas of 500 to 2,000 m² and {small['under 500 m2']['found'] * 100:.0f}% of smaller ones, and about half of the land it marked was new"
                              " according to Google's building map. It does not change the main result.")
        s, h = g.get(single_buildings.NAME, {}).get("test", {}).get("reserved countries"), e["single_new_buildings"]
        if h and s:
            e["accuracy"] += (f" Layer “{point.SINGLE_BUILDINGS}”: looks for single new buildings with the average of {h['images'][0]} and {h['images'][1]} clear images from half a year each and today's building map"
                              f" (Overture Maps, © OpenStreetMap contributors, release {h['map']}). In countries it had never seen it found {s['500 to 2,000 m2']['found'] * 100:.0f}% of new areas of 500 to 2,000 m² and {s['under 500 m2']['found'] * 100:.0f}%"
                              f" of smaller ones, and {s['right'] * 100:.0f}% of the land it marked was new according to Google's building map. Buildings of the last year or two are often missing in the map and are found less often."
                              " It does not change the main result.")
        elif d.get("single") and not h:
            e["accuracy"] += " The search for single new buildings did not work this time, because images or the building map could not be loaded. Measure again to try once more."
        return e
    return start_job(work)


async def api_naip_years(request: Request) -> JSONResponse:
    lat, lon = coordinates(dict(request.query_params))
    if not buildings.available():
        return JSONResponse([])
    try:
        return JSONResponse([y for y in await run_in_threadpool(buildings.years, lat, lon) if y >= 2012])  # older images are hazier
    except Exception as e:
        print(f"[server] naip years: {e!r}", flush=True)
        return JSONResponse([])


async def api_cbers(request: Request) -> JSONResponse:
    """Images of South America at 2 m, one per year. Empty where the satellite has none."""
    lat, lon = coordinates(dict(request.query_params))
    try:
        return JSONResponse([{"date": i["date"], "id": i["id"]} for i in await run_in_threadpool(cbers.images, lat, lon)])
    except Exception as e:
        print(f"[server] cbers: {e!r}", flush=True)
        return JSONResponse([])


async def api_cbers_tile(request: Request) -> Response:
    p = request.path_params
    try:
        jpeg = await run_in_threadpool(cbers.tile, p["id"], p["z"], p["x"], p["y"], 512 if p["size"] == 2 else 256)
    except Exception as e:  # the map asks again when it is moved
        print(f"[server] cbers tile: {e!r}", flush=True)
        return Response(status_code=503)
    return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "max-age=604800"}) if jpeg else Response(status_code=404)


async def api_buildings(request: Request) -> JSONResponse:
    d = await request.json()
    lat, lon = coordinates(d)
    since, until = int(d["since"]), int(d["until"])
    if not 2010 <= since < until <= dt.date.today().year:
        raise Problem("The first year must be before the second.")

    def work():
        import cv2
        radius = 1.0  # 2 x 2 km at 1 m are 4 million pixels per year, larger areas take too long
        progress.say("Loading two aerial images")
        with ThreadPoolExecutor(2) as pool:
            (a, days_a), (b, days_b) = pool.map(lambda y: buildings.load(lat, lon, radius, y), (since, until))
        progress.say("Looking for roofs, metre by metre")
        ca, cb = buildings.classify(a), buildings.classify(b)
        both = (ca != 255) & (cb != 255)
        ca[~both], cb[~both] = 255, 255
        new = buildings.new_buildings(ca, cb) & both
        name = f"naip2_{lat}_{lon}_{radius}_{since}_{until}_{int((model.FOLDER / (buildings.NAME + '.pt')).stat().st_mtime)}"
        acc = buildings.accuracy()
        return {"since": days_a, "until": days_b, "new_m2": int(new.sum()), "patches": int(cv2.connectedComponents(new.astype(np.uint8), connectivity=8)[0] - 1), "covered": float(both.mean()) * 100,
                "corners": satellite.corners(lat, lon, radius), "images": {"New buildings": point._store(buildings.colored_new(cb, new), name + "n")},
                "colors": {"New buildings": [{"color": "rgb({},{},{})".format(*buildings.NEW_COLOR), "label": "New building"}, {"color": "rgb({},{},{})".format(*buildings.OLD_COLOR), "label": "Already there"}]},
                "accuracy": f"{acc.get('building_precision', 0) * 100:.0f}% of the reported building area was right in a state the model had never seen, and it found {acc.get('building_recall', 0) * 100:.0f}% of all buildings. Non-commercial use only."}
    return start_job(work)


async def api_building_years(request: Request) -> JSONResponse:
    """Which map of all buildings counts at this point, and for which years."""
    lat, lon = coordinates(dict(request.query_params))
    try:
        return JSONResponse(await run_in_threadpool(all_buildings.choices, lat, lon))
    except Exception as e:
        print(f"[server] building years: {e!r}", flush=True)
        return JSONResponse({"source": None, "years": [], "gap": None})


async def api_all_buildings(request: Request) -> JSONResponse:
    d = await request.json()
    lat, lon = coordinates(d)
    radius, until, since = float(d.get("radius_km", 1)), int(d["until"]), int(d["since"]) if d.get("since") else None
    if not 0.5 <= radius <= all_buildings.LARGEST_KM:
        raise Problem(f"The area must be between 1 and {2 * all_buildings.LARGEST_KM} km wide.")
    if since and until - since < all_buildings.GAP:
        raise Problem(f"The two years must be at least {all_buildings.GAP} years apart. Closer together, too much of the difference is scatter.")

    def work():
        try:
            r = all_buildings.find(lat, lon, radius, until, since)
        except ValueError as e:
            print(f"[server] all buildings: {e}", flush=True)
            raise Problem("There is no map of all buildings for this place and year, mostly because of clouds. Try another year.")
        test, google = all_buildings.about()["test"], r["source"] == "google"
        t, hectare = test[r["source"]], 2.5 ** 2 / 1e4
        name = f"all_{r['place']}_{until}_{since}_{r.get('images')}_{r.get('days')}_{int(r['standing'].sum())}"
        text = (f"{t['right'] * 100:.0f}% of the marked area was a building at {t['places']} test places, and {t['found']['50 to 200 m2'] * 100:.0f}% of the buildings of 50 to 200 m² were found,"
                f" {t['found']['over 600 m2'] * 100:.0f}% of those over 600 m².")
        if since:
            text += (" The comparison of two years is less certain: at the same places, for every 100 m² that appeared on the map, 12 to 25 m² disappeared, although buildings rarely do."
                     " At least that much of what is marked as new is scatter.")
        return {"source": r["source"], "until": until, "since": since, "hectares": float(r["standing"].sum()) * hectare, "new_hectares": float(r["new"].sum()) * hectare if since else None,
                "seen": float(r["seen"].mean()) * 100, "images": r.get("images"), "days": r.get("days"), "corners": all_buildings.corners(*r["place"]),
                "image": point._store(all_buildings.colored(r["standing"], r["new"], bool(since)), name),
                "colors": [{"color": "rgb({},{},{})".format(*all_buildings.NEW), "label": f"New since {since}"}, {"color": "rgb({},{},{})".format(*all_buildings.OLD), "label": "Already there"}] if since
                else [{"color": "rgb({},{},{})".format(*all_buildings.NEW), "label": f"Building in {until}"}],
                "accuracy": text + ("" if google else " Non-commercial use only.")}
    return start_job(work)


async def api_search(request: Request) -> JSONResponse:
    text = request.query_params.get("q", "").strip()[:120]
    if len(text) < 2:
        return JSONResponse([])
    try:
        r = await run_in_threadpool(lambda: requests.get("https://nominatim.openstreetmap.org/search", params={"q": text, "format": "json", "limit": 5, "accept-language": "en"}, headers={"User-Agent": "geo-private-tool/0.4"}, timeout=15))
        r.raise_for_status()
        return JSONResponse([{"name": h["display_name"].split(",")[0], "detail": ", ".join(h["display_name"].split(", ")[1:]), "lat": float(h["lat"]), "lon": float(h["lon"])} for h in r.json()])
    except (requests.RequestException, ValueError):
        raise Problem("The place search is not responding. Coordinates such as 51.95, 4.0 still work.")


# ---------------------------------------------------------------- own locations

async def api_save_place(request: Request) -> JSONResponse:
    d = await request.json()
    lat, lon = coordinates(d)
    name, category = str(d.get("name", "")).strip()[:80], d.get("category")

    def save():
        places = watchlist.load_places()
        if not name:
            raise Problem("Please enter a name.")
        if name in [p["name"] for p in places]:
            raise Problem("There is already a location with this name.")
        if category not in watchlist.load_rules():
            raise Problem("Please choose a type.")
        watchlist.save_places(places + [{"name": name, "lat": lat, "lon": lon, "category": category, "radius_km": min(max(float(d.get("radius_km", 2)), 0.5), 6.0), "ticker": [], "note": str(d.get("note", ""))[:300], "ground": "normal"}])
        findings.build("own")
    await run_in_threadpool(save)
    return JSONResponse({"id": findings.ident("own", name)})


async def api_delete_place(request: Request) -> JSONResponse:
    def delete():
        places = watchlist.load_places()
        keep = [p for p in places if findings.ident("own", p["name"]) != request.path_params["id"]]
        if len(keep) == len(places):
            raise Problem("This location is no longer in the list.")
        watchlist.save_places(keep)
        findings.build("own")
    await run_in_threadpool(delete)
    return JSONResponse({"ok": True})


# ---------------------------------------------------------------- application

class LocalOnly:
    """Refuse requests that other websites send to this server through the browser."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            h = {k.decode().lower(): v.decode() for k, v in scope["headers"]}
            origin = h.get("origin")
            if h.get("host") not in HOSTS or (scope["method"] not in ("GET", "HEAD") and origin and origin.split("://")[-1] not in HOSTS):
                return await JSONResponse({"error": "Only available on this computer."}, 403)(scope, receive, send)
        await self.app(scope, receive, send)


async def problem(request: Request, e: Problem) -> JSONResponse:
    return JSONResponse({"error": str(e)}, 400)


async def index(request: Request) -> FileResponse:
    return FileResponse(ROOT / "web" / "index.html", headers={"Cache-Control": "no-cache"})


class Fresh(StaticFiles):
    """The browser asks every time whether a file has changed, so an update shows up without clearing caches."""
    def file_response(self, *args, **kw):
        r = super().file_response(*args, **kw)
        r.headers["Cache-Control"] = "no-cache"
        return r


@contextlib.asynccontextmanager
async def lifespan(app):
    def hourly():
        while True:
            refresh()
            time.sleep(3600)
    threading.Thread(target=hourly, daemon=True).start()
    yield

app = Starlette(routes=[
    Route("/", index),
    Route("/api/findings", api_findings), Route("/api/findings/{id}", api_finding), Route("/api/refresh", api_refresh, methods=["POST"]),
    Route("/api/world", api_world), Route("/api/world/{kind}/{id}", api_area),
    Route("/api/discoveries", api_discoveries), Route("/api/discoveries/{id}", api_discovery),
    Route("/api/compare", api_compare), Route("/api/network", api_network), Route("/api/reliability", api_reliability), Route("/api/map", api_map),
    Route("/api/growth/{id}.png", api_growth), Route("/api/growth/{id}", api_growth),
    Route("/api/measure", api_measure, methods=["POST"]), Route("/api/buildings", api_buildings, methods=["POST"]), Route("/api/naip", api_naip_years),
    Route("/api/all_buildings", api_building_years), Route("/api/all_buildings", api_all_buildings, methods=["POST"]),
    Route("/api/cbers", api_cbers), Route("/api/cbers/{id}/{z:int}/{x:int}/{y:int}@{size:int}x.jpg", api_cbers_tile), Route("/api/jobs/{id}", api_job),
    Route("/api/search", api_search), Route("/api/places", api_save_place, methods=["POST"]), Route("/api/places/{id}", api_delete_place, methods=["DELETE"]),
    Mount("/web", Fresh(directory=ROOT / "web")), Mount("/static", Fresh(directory=ROOT / "static")),
], exception_handlers={Problem: problem}, lifespan=lifespan)

if __name__ == "__main__":
    uvicorn.run(LocalOnly(app), host="127.0.0.1", port=PORT, log_level="warning")
