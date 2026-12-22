"""Prepare map layers: ports, straits, countries, shipping routes, NASA imagery.

The results are GeoJSON files in static/geo/. The map in the browser loads them from there.
The sum of the last 28 days is compared:
  ports and countries   against the same 28 days of the previous year
  straits               against the average of January to October 2023 (before the crises in the Red Sea and Hormuz)
"""
from __future__ import annotations

import datetime as dt
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from atom.sources import portwatch
from atom.sources.portwatch import BASE, HEADERS

TARGET = Path(__file__).resolve().parent.parent.parent / "static" / "geo"
COUNTRIES_URL = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_admin_0_countries.geojson"
GIBS = "https://gibs.earthdata.nasa.gov/wmts/epsg3857/best"
MIN_WARMUP = 60      # fewer ships in 28 days: a percentage would be chance
UNSURE = 35.0        # jumps this large for a country can be gaps in the data
MAX_AGE_HOURS = 12
METRICS = {"import": "Total imports", "export": "Total exports", "import_dry_bulk": "Dry bulk imports",
            "export_tanker": "Oil and gas exports", "import_container": "Container imports"}

# NASA layers: name, tile level, file type
NASA = {
    "night_lights": ("VIIRS_NOAA21_GapFilled_BRDF_Corrected_DayNightBand_Radiance", 8, "png"),
    "no2": ("TROPOMI_L2_Nitrogen_Dioxide_Tropospheric_Column", 6, "png"),
    "sea": ("GHRSST_L4_MUR_Sea_Surface_Temperature_Anomalies", 7, "png"),
    "daily_image": ("VIIRS_NOAA21_CorrectedReflectance_TrueColor", 9, "jpg"),
}


def _ask(service: str, params: dict) -> dict:
    """PortWatch shares one limit between all its users, so a refusal is common and waiting usually helps."""
    for attempt in range(5):
        try:
            r = requests.get(f"{BASE}/{service}/query", headers=HEADERS, timeout=90, params=params).json()
            if "features" in r:
                return r
            error = RuntimeError(str(r.get("error")))
        except (requests.RequestException, ValueError) as e:
            error = e
        if attempt < 4:
            time.sleep(random.uniform(20, 40) if "429" in str(error) else 2)
    raise error


# Each layer has its own table, and the tables are not always published up to the same day
SHIP_TABLES = {"Ports": "Daily_Ports_Data", "Straits": "Daily_Chokepoints_Data", "Countries": "Daily_Trade_Data_REG"}


def latest_day(table: str) -> dt.date:
    """Last day PortWatch has published in this table. Counting up to a later day would look like a drop in traffic."""
    r = _ask(f"{table}/FeatureServer/0", {"where": "1=1", "f": "json", "outStatistics": json.dumps([{"statisticType": "max", "onStatisticField": "date", "outStatisticFieldName": "last"}])})
    v = r["features"][0]["attributes"]["last"]
    return dt.date.fromisoformat(v[:10]) if isinstance(v, str) else dt.datetime.fromtimestamp(v / 1000, dt.timezone.utc).date()


def _totals(service: str, group: str, fields: list[str], since: dt.date, until: dt.date) -> dict[str, dict]:
    official_stats = json.dumps([{"statisticType": "sum", "onStatisticField": f, "outStatisticFieldName": f"s_{f}"} for f in fields])
    rows: list[dict] = []
    while True:
        r = _ask(f"{service}/FeatureServer/0", {
            "where": f"date >= DATE '{since}' AND date <= DATE '{until}'", "outStatistics": official_stats, "f": "json",
            "groupByFieldsForStatistics": group, "orderByFields": group, "resultOffset": len(rows)})
        rows += [f["attributes"] for f in r["features"]]
        if not r.get("exceededTransferLimit") or not r["features"]:
            return {z[group]: {f: z[f"s_{f}"] or 0 for f in fields} for z in rows}


def _geojson(service: str, layer: int = 0, fields: str = "*") -> list[dict]:
    data: list[dict] = []
    while True:
        r = _ask(f"{service}/FeatureServer/{layer}", {"where": "1=1", "outFields": fields, "outSR": 4326, "f": "geojson", "resultOffset": len(data)})
        data += r["features"]
        if not (r.get("exceededTransferLimit") or r.get("properties", {}).get("exceededTransferLimit")) or not r["features"]:
            return data


def _write(name: str, objects: list[dict]) -> None:
    TARGET.mkdir(parents=True, exist_ok=True)
    (TARGET / f"{name}.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": objects}, ensure_ascii=False, separators=(",", ":")))


def _point(lon: float, lat: float, properties_of: dict) -> dict:
    return {"type": "Feature", "geometry": {"type": "Point", "coordinates": [round(lon, 4), round(lat, 4)]}, "properties": properties_of}


def _percent(new: float, alt: float) -> float | None:
    return round((new / alt - 1) * 100, 1) if alt else None


def _ports(until: dt.date) -> None:
    f = ["portcalls", "portcalls_container", "portcalls_tanker", "portcalls_dry_bulk"]
    new = _totals("Daily_Ports_Data", "portid", f, until - dt.timedelta(27), until)
    alt = _totals("Daily_Ports_Data", "portid", f, until - dt.timedelta(27 + 364), until - dt.timedelta(364))
    output = []
    for h in _geojson("PortWatch_ports_database", fields="portid,portname,country,lat,lon"):
        p = h["properties"]
        a, b = new.get(p["portid"], {}).get("portcalls", 0), alt.get(p["portid"], {}).get("portcalls", 0)
        if max(a, b) < MIN_WARMUP:
            continue
        output.append(_point(p["lon"], p["lat"], {"id": p["portid"], "name": p["portname"], "country": p["country"], "current": a, "before": b,
                                              "change": _percent(a, b) if b >= MIN_WARMUP else None}))
    _write("ports", output)


def _straits(until: dt.date) -> None:
    new = _totals("Daily_Chokepoints_Data", "portid", ["n_total", "n_tanker"], until - dt.timedelta(27), until)
    normal = _totals("Daily_Chokepoints_Data", "portid", ["n_total", "n_tanker"], dt.date(2023, 1, 1), dt.date(2023, 10, 31))
    output = []
    for m in _geojson("PortWatch_chokepoints_database", fields="portid,portname,lat,lon"):
        p = m["properties"]
        a, b = new.get(p["portid"], {}).get("n_total", 0) / 28, normal.get(p["portid"], {}).get("n_total", 0) / 304
        output.append(_point(p["lon"], p["lat"], {"id": p["portid"], "name": portwatch.STRAITS.get(p["portid"], p["portname"]),
                                              "main": p["portid"] in portwatch.STRAITS, "current": round(a, 1), "before": round(b, 1),
                                              "change": _percent(a, b)}))
    _write("straits", output)


def _countries(until: dt.date) -> None:
    f = list(METRICS)
    new = _totals("Daily_Trade_Data_REG", "ISO3", f, until - dt.timedelta(27), until)
    alt = _totals("Daily_Trade_Data_REG", "ISO3", f, until - dt.timedelta(27 + 364), until - dt.timedelta(364))
    output = []
    for l in requests.get(COUNTRIES_URL, headers=HEADERS, timeout=90).json()["features"]:
        iso = l["properties"]["ISO_A3_EH"]
        p = {"id": iso, "name": l["properties"].get("NAME_EN") or l["properties"]["NAME"]}
        if iso in new and iso in alt:
            for m in f:
                # At least 10,000 tonnes per day, otherwise a single ship moves the percentage
                w = _percent(new[iso][m], alt[iso][m]) if alt[iso][m] >= 28 * 10_000 else None
                p[m] = w
                p[f"{m}_t"] = round(new[iso][m] / 28)
        output.append({"type": "Feature", "geometry": l["geometry"], "properties": p})
    _write("countries", output)


def _cropland() -> None:
    from atom import crop_pipeline  # only here, because the crop pipeline uses this module itself
    crop_pipeline.build_region_map()


def _routes() -> None:
    output = []
    for r in _geojson("Global_Shipping_Routes", 15):
        g = r["geometry"]
        lines = g["coordinates"] if g["type"] == "MultiLineString" else [g["coordinates"]]
        output.append({"type": "Feature", "properties": {}, "geometry": {"type": "MultiLineString", "coordinates": [
            [[round(x, 2), round(y, 2)] for x, y in l] for l in lines]}})
    _write("routes", output)


def _nasa_url(name: str, day: dt.date, satellite: str = "NOAA21") -> str:
    layer, tile_level, kind_of = NASA[name]
    layer = layer.replace("NOAA21", satellite)
    return f"{GIBS}/{layer}/default/{day}/GoogleMapsCompatible_Level{tile_level}/{{z}}/{{y}}/{{x}}.{kind_of}"


def _nasa_day(name: str, start: dt.date) -> dict | None:
    """Last day up to `start` for which NASA provides tiles. If a satellite is missing, its identical twin is tried."""
    for i in range(12):
        day = start - dt.timedelta(i)
        for satellite in ("NOAA21", "NOAA20", "SNPP") if "NOAA21" in NASA[name][0] else ("",):
            url = _nasa_url(name, day, satellite)
            try:
                # Check two tiles far apart, so that no half-finished day is chosen
                if all(requests.get(url.format(z=3, y=y, x=x), headers=HEADERS, timeout=20).status_code == 200 for y, x in ((3, 1), (3, 6))):
                    return {"day": str(day), "url": url}
            except requests.RequestException:
                pass
    return None


def _nasa() -> dict:
    today = dt.date.today()
    output = {}
    for name in NASA:
        new = _nasa_day(name, today - dt.timedelta(2))
        alt = _nasa_day(name, dt.date.fromisoformat(new["day"]) - dt.timedelta(365)) if new else None
        output[name] = {"max": NASA[name][1], "days": [t for t in (alt, new) if t]}
    return output


def state() -> dict:
    info_file = TARGET / "info.json"
    return json.loads(info_file.read_text()) if info_file.exists() else {}


def build_all(until: dt.date | None = None, force: bool = False) -> dict:
    """Refresh all layers if older than 12 hours. Returns information for the map.

    If a source fails, the last file stays in place and the name ends up in `failed`.
    `days` holds the last day of each shipping layer, `until` the oldest of those the findings use.
    """
    info_file = TARGET / "info.json"
    old = state()
    if old and not force and not old["failed"] and time.time() - info_file.stat().st_mtime < MAX_AGE_HOURS * 3600:
        return old
    info = {"version": int(time.time()), "failed": [], "nasa": {}}
    days = old.get("days") or {n: old.get("until", "") for n in ("Ports", "Straits", "Countries")}

    def attempt(name, f):
        try:
            return f()
        except Exception as e:
            print(f"[geodata] {name}: {e!r}", flush=True)
            info["failed"].append(name)
            return None

    shipping = {"Ports": _ports, "Straits": _straits, "Countries": _countries}

    def ships(name):
        day = until or latest_day(SHIP_TABLES[name])
        if days.get(name) != str(day) or force:
            shipping[name](day)
            days[name] = str(day)

    with ThreadPoolExecutor(max_workers=5) as pool:
        # One after the other: together they would use up the limit by themselves
        jobs = [pool.submit(lambda: [attempt(n, lambda n=n: ships(n)) for n in ("Straits", "Ports", "Countries")])]
        jobs.append(pool.submit(attempt, "Growing regions", _cropland))
        if not (TARGET / "routes.geojson").exists():
            jobs.append(pool.submit(attempt, "Shipping routes", _routes))
        nasa = pool.submit(attempt, "NASA imagery", _nasa)
        for j in jobs:
            j.result()
        info["nasa"] = nasa.result() or old.get("nasa", {})
    info["days"], info["until"] = days, min(days["Ports"], days["Straits"])
    info["layers"] = [p.stem for p in TARGET.glob("*.geojson")]
    TARGET.mkdir(parents=True, exist_ok=True)
    info_file.write_text(json.dumps(info))
    return info


def read(layer: str) -> dict[str, dict]:
    """Properties of a layer by id, plus the coordinate for points."""
    path = TARGET / f"{layer}.geojson"
    if not path.exists():
        return {}
    output = {}
    for f in json.loads(path.read_text())["features"]:
        p = dict(f["properties"])
        if f["geometry"]["type"] == "Point":
            p["lon"], p["lat"] = f["geometry"]["coordinates"]
        output[p.get("id")] = p
    return output
