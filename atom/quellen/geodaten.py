"""Kartenebenen vorbereiten: Häfen, Meerengen, Länder, Schiffsrouten, NASA-Bilddaten.

Das Ergebnis sind GeoJSON-Dateien in static/geo/. Die Karte im Browser lädt sie von dort.
Verglichen wird jeweils die Summe der letzten 28 Tage:
  Häfen und Länder   gegen dieselben 28 Tage im Vorjahr
  Meerengen          gegen den Schnitt Januar bis Oktober 2023 (vor den Krisen am Roten Meer und in Hormus)
"""
from __future__ import annotations

import datetime as dt
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from atom.quellen import portwatch
from atom.quellen.portwatch import BASIS, KOPF

ZIEL = Path(__file__).resolve().parent.parent.parent / "static" / "geo"
LAENDER_URL = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_admin_0_countries.geojson"
GIBS = "https://gibs.earthdata.nasa.gov/wmts/epsg3857/best"
MIN_ANLAEUFE = 60      # weniger Schiffe in 28 Tagen: Prozentwert wäre Zufall
UNSICHER = 35.0        # so große Sprünge eines Landes können Messlücken sein
MAX_ALTER_STUNDEN = 12
METRIKEN = {"import": "Importe gesamt", "export": "Exporte gesamt", "import_dry_bulk": "Importe Massengut",
            "export_tanker": "Exporte Öl und Gas", "import_container": "Importe Container"}

# NASA-Ebenen: Name, Kachelstufe, Dateityp
NASA = {
    "nachtlicht": ("VIIRS_NOAA21_GapFilled_BRDF_Corrected_DayNightBand_Radiance", 8, "png"),
    "no2": ("TROPOMI_L2_Nitrogen_Dioxide_Tropospheric_Column", 6, "png"),
    "meer": ("GHRSST_L4_MUR_Sea_Surface_Temperature_Anomalies", 7, "png"),
    "tagesbild": ("VIIRS_NOAA21_CorrectedReflectance_TrueColor", 9, "jpg"),
}


def _summen(dienst: str, gruppe: str, felder: list[str], von: dt.date, bis: dt.date) -> dict[str, dict]:
    statistik = json.dumps([{"statisticType": "sum", "onStatisticField": f, "outStatisticFieldName": f"s_{f}"} for f in felder])
    zeilen: list[dict] = []
    while True:
        for versuch in range(3):
            try:
                r = requests.get(f"{BASIS}/{dienst}/FeatureServer/0/query", headers=KOPF, timeout=90, params={
                    "where": f"date >= DATE '{von}' AND date <= DATE '{bis}'", "outStatistics": statistik, "f": "json",
                    "groupByFieldsForStatistics": gruppe, "orderByFields": gruppe, "resultOffset": len(zeilen)}).json()
                if "features" not in r:
                    raise RuntimeError(str(r.get("error")))
                break
            except (requests.RequestException, ValueError, RuntimeError):
                if versuch == 2:
                    raise
                time.sleep(2)
        zeilen += [f["attributes"] for f in r["features"]]
        if not r.get("exceededTransferLimit") or not r["features"]:
            return {z[gruppe]: {f: z[f"s_{f}"] or 0 for f in felder} for z in zeilen}


def _geojson(dienst: str, ebene: int = 0, felder: str = "*") -> list[dict]:
    daten: list[dict] = []
    while True:
        r = requests.get(f"{BASIS}/{dienst}/FeatureServer/{ebene}/query", headers=KOPF, timeout=90, params={
            "where": "1=1", "outFields": felder, "outSR": 4326, "f": "geojson", "resultOffset": len(daten)}).json()
        daten += r["features"]
        if not (r.get("exceededTransferLimit") or r.get("properties", {}).get("exceededTransferLimit")) or not r["features"]:
            return daten


def _schreiben(name: str, objekte: list[dict]) -> None:
    ZIEL.mkdir(parents=True, exist_ok=True)
    (ZIEL / f"{name}.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": objekte}, ensure_ascii=False, separators=(",", ":")))


def _punkt(lon: float, lat: float, eigenschaften: dict) -> dict:
    return {"type": "Feature", "geometry": {"type": "Point", "coordinates": [round(lon, 4), round(lat, 4)]}, "properties": eigenschaften}


def _prozent(neu: float, alt: float) -> float | None:
    return round((neu / alt - 1) * 100, 1) if alt else None


def _haefen(bis: dt.date) -> None:
    f = ["portcalls", "portcalls_container", "portcalls_tanker", "portcalls_dry_bulk"]
    neu = _summen("Daily_Ports_Data", "portid", f, bis - dt.timedelta(27), bis)
    alt = _summen("Daily_Ports_Data", "portid", f, bis - dt.timedelta(27 + 364), bis - dt.timedelta(364))
    aus = []
    for h in _geojson("PortWatch_ports_database", felder="portid,portname,country,lat,lon"):
        p = h["properties"]
        a, b = neu.get(p["portid"], {}).get("portcalls", 0), alt.get(p["portid"], {}).get("portcalls", 0)
        if max(a, b) < MIN_ANLAEUFE:
            continue
        aus.append(_punkt(p["lon"], p["lat"], {"id": p["portid"], "name": p["portname"], "land": p["country"], "jetzt": a, "vorher": b,
                                              "aenderung": _prozent(a, b) if b >= MIN_ANLAEUFE else None}))
    _schreiben("haefen", aus)


def _meerengen(bis: dt.date) -> None:
    neu = _summen("Daily_Chokepoints_Data", "portid", ["n_total", "n_tanker"], bis - dt.timedelta(27), bis)
    normal = _summen("Daily_Chokepoints_Data", "portid", ["n_total", "n_tanker"], dt.date(2023, 1, 1), dt.date(2023, 10, 31))
    aus = []
    for m in _geojson("PortWatch_chokepoints_database", felder="portid,portname,lat,lon"):
        p = m["properties"]
        a, b = neu.get(p["portid"], {}).get("n_total", 0) / 28, normal.get(p["portid"], {}).get("n_total", 0) / 304
        aus.append(_punkt(p["lon"], p["lat"], {"id": p["portid"], "name": portwatch.MEERENGEN.get(p["portid"], p["portname"]),
                                              "haupt": p["portid"] in portwatch.MEERENGEN, "jetzt": round(a, 1), "vorher": round(b, 1),
                                              "aenderung": _prozent(a, b)}))
    _schreiben("meerengen", aus)


def _laender(bis: dt.date) -> None:
    f = list(METRIKEN)
    neu = _summen("Daily_Trade_Data_REG", "ISO3", f, bis - dt.timedelta(27), bis)
    alt = _summen("Daily_Trade_Data_REG", "ISO3", f, bis - dt.timedelta(27 + 364), bis - dt.timedelta(364))
    aus = []
    for l in requests.get(LAENDER_URL, headers=KOPF, timeout=90).json()["features"]:
        iso = l["properties"]["ISO_A3_EH"]
        p = {"id": iso, "name": l["properties"].get("NAME_DE") or l["properties"]["NAME"]}
        if iso in neu and iso in alt:
            for m in f:
                # Mindestens 10.000 Tonnen am Tag, sonst springt der Prozentwert schon bei einem einzigen Schiff
                w = _prozent(neu[iso][m], alt[iso][m]) if alt[iso][m] >= 28 * 10_000 else None
                p[m] = w
                p[f"{m}_t"] = round(neu[iso][m] / 28)
        aus.append({"type": "Feature", "geometry": l["geometry"], "properties": p})
    _schreiben("laender", aus)


def _acker() -> None:
    from atom import ackerlauf  # erst hier, weil ackerlauf dieses Modul selbst nutzt
    ackerlauf.karte_bauen()


def _routen() -> None:
    aus = []
    for r in _geojson("Global_Shipping_Routes", 15):
        g = r["geometry"]
        linien = g["coordinates"] if g["type"] == "MultiLineString" else [g["coordinates"]]
        aus.append({"type": "Feature", "properties": {}, "geometry": {"type": "MultiLineString", "coordinates": [
            [[round(x, 2), round(y, 2)] for x, y in l] for l in linien]}})
    _schreiben("routen", aus)


def _nasa_url(name: str, tag: dt.date, satellit: str = "NOAA21") -> str:
    ebene, stufe, typ = NASA[name]
    ebene = ebene.replace("NOAA21", satellit)
    return f"{GIBS}/{ebene}/default/{tag}/GoogleMapsCompatible_Level{stufe}/{{z}}/{{y}}/{{x}}.{typ}"


def _nasa_tag(name: str, start: dt.date) -> dict | None:
    """Letzter Tag bis `start`, für den die NASA Kacheln liefert. Fehlt ein Satellit, wird der baugleiche Zwilling versucht."""
    for i in range(12):
        tag = start - dt.timedelta(i)
        for satellit in ("NOAA21", "NOAA20", "SNPP") if "NOAA21" in NASA[name][0] else ("",):
            url = _nasa_url(name, tag, satellit)
            try:
                # Zwei weit entfernte Kacheln prüfen, damit kein halb fertiger Tag gewählt wird
                if all(requests.get(url.format(z=3, y=y, x=x), headers=KOPF, timeout=20).status_code == 200 for y, x in ((3, 1), (3, 6))):
                    return {"tag": str(tag), "url": url}
            except requests.RequestException:
                pass
    return None


def _nasa() -> dict:
    heute = dt.date.today()
    aus = {}
    for name in NASA:
        neu = _nasa_tag(name, heute - dt.timedelta(2))
        alt = _nasa_tag(name, dt.date.fromisoformat(neu["tag"]) - dt.timedelta(365)) if neu else None
        aus[name] = {"max": NASA[name][1], "tage": [t for t in (alt, neu) if t]}
    return aus


def aufbauen(bis: dt.date, erzwingen: bool = False) -> dict:
    """Alle Ebenen erneuern, falls älter als 12 Stunden. Gibt Infos für die Karte zurück.

    Fällt eine Quelle aus, bleibt die letzte Datei stehen und der Name landet in `fehler`.
    """
    info_datei = ZIEL / "info.json"
    if info_datei.exists() and not erzwingen and time.time() - info_datei.stat().st_mtime < MAX_ALTER_STUNDEN * 3600:
        info = json.loads(info_datei.read_text())
        if not info["fehler"] and info["bis"] == str(bis):
            return info
    info = {"bis": str(bis), "version": int(time.time()), "fehler": [], "nasa": {}}

    def versuch(name, f):
        try:
            return f()
        except Exception as e:
            print(f"[geodaten] {name}: {e!r}")
            info["fehler"].append(name)
            return None

    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs = [pool.submit(versuch, "Häfen", lambda: _haefen(bis)), pool.submit(versuch, "Meerengen", lambda: _meerengen(bis)),
                pool.submit(versuch, "Länder", lambda: _laender(bis))]
        jobs.append(pool.submit(versuch, "Anbauregionen", _acker))
        if not (ZIEL / "routen.geojson").exists():
            jobs.append(pool.submit(versuch, "Schiffsrouten", _routen))
        nasa = pool.submit(versuch, "NASA-Bilder", _nasa)
        for j in jobs:
            j.result()
        info["nasa"] = nasa.result() or {}
    info["ebenen"] = [p.stem for p in ZIEL.glob("*.geojson")]
    ZIEL.mkdir(parents=True, exist_ok=True)
    info_datei.write_text(json.dumps(info))
    return info


def lesen(ebene: str) -> dict[str, dict]:
    """Eigenschaften einer Ebene nach id, plus Koordinate bei Punkten."""
    pfad = ZIEL / f"{ebene}.geojson"
    if not pfad.exists():
        return {}
    aus = {}
    for f in json.loads(pfad.read_text())["features"]:
        p = dict(f["properties"])
        if f["geometry"]["type"] == "Point":
            p["lon"], p["lat"] = f["geometry"]["coordinates"]
        aus[p.get("id")] = p
    return aus
