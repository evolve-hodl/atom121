"""Satellitenbilder von Landsat (ab 1984) und Sentinel-2 (ab 2017) laden.

Quelle: Microsoft Planetary Computer (kostenlos, kein Konto nötig).
Es wird nur ein kleiner Ausschnitt um den Ort gelesen, nicht die ganze Szene.

Ergebnis von `lade_bild`: ein Dict mit Bändern als Reflexion (0..1, NaN = ungültig)
und Metadaten (Datum, Satellit, Wolkenanteil).
"""
from __future__ import annotations

import math
from datetime import date

import numpy as np
import planetary_computer
import pystac_client
import rasterio
import rasterio.windows
from rasterio.enums import Resampling
from rasterio.crs import CRS
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform, transform_bounds
from rasterio.windows import from_bounds

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"

# Welche Datei (Asset) in der Szene welchem Band entspricht.
SENSOREN = {
    "landsat": {
        "name": "Landsat 5/7/8/9 (30 m, ab 1984)",
        "collection": "landsat-c2-l2",
        "erstes_jahr": 1984,
        "aufloesung_m": 30,
        "baender": {"blau": "blue", "gruen": "green", "rot": "red", "nir": "nir08", "swir": "swir16", "swir2": "swir22"},
        "maske": "qa_pixel",
    },
    "sentinel2": {
        "name": "Sentinel-2 (10 m, ab 2017)",
        "collection": "sentinel-2-l2a",
        "erstes_jahr": 2017,
        "aufloesung_m": 10,
        "baender": {"blau": "B02", "gruen": "B03", "rot": "B04", "nir": "B08", "swir": "B11", "swir2": "B12"},
        "maske": "SCL",
    },
}

GDAL_ENV = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "GDAL_HTTP_MULTIPLEX": "YES",
    "GDAL_HTTP_TIMEOUT": "40",
    "GDAL_HTTP_CONNECTTIMEOUT": "10",
    "GDAL_HTTP_MAX_RETRY": "3",
    "GDAL_HTTP_RETRY_DELAY": "1",
    "VSI_CACHE": "TRUE",
}

_katalog = None


def katalog():
    global _katalog
    if _katalog is None:
        _katalog = pystac_client.Client.open(STAC_URL, modifier=planetary_computer.sign_inplace, timeout=40)
    return _katalog


def bbox_um_punkt(lat: float, lon: float, radius_km: float) -> tuple[float, float, float, float]:
    """Quadrat mit Kantenlänge 2*radius um den Punkt, in Grad (lon_min, lat_min, lon_max, lat_max)."""
    dlat = radius_km / 111.32
    dlon = radius_km / (111.32 * max(math.cos(math.radians(lat)), 0.01))
    return (lon - dlon, lat - dlat, lon + dlon, lat + dlat)


def _zeitfenster(lat: float, jahr: int) -> str:
    """Bevorzugt Sommer/Trockenzeit, damit die Jahre vergleichbar sind.

    VEREINFACHUNG: Nordhalbkugel Mai bis September, Südhalbkugel November bis März,
    Tropen ganzes Jahr. Für Landwirtschaft o. ä. kann ein anderes Fenster besser sein.
    """
    if lat >= 15:
        return f"{jahr}-05-01/{jahr}-09-30"
    if lat <= -15:
        return f"{jahr - 1}-11-01/{jahr}-03-31"
    return f"{jahr}-01-01/{jahr}-12-31"


def _rangfolge(item, sensor: str) -> tuple:
    """Sortierschlüssel: kleiner = besser."""
    wolken = item.properties.get("eo:cloud_cover", 100)
    strafe = 0
    if sensor == "landsat":
        plattform = item.properties.get("platform", "")
        jahr = item.datetime.year if item.datetime else 0
        # Landsat 7 hat seit Mai 2003 Streifenlücken (SLC-off). Nur nehmen, wenn nichts anderes da ist.
        if plattform == "landsat-7" and jahr >= 2003:
            strafe = 1
    return (strafe, wolken)


def finde_szenen(lat: float, lon: float, jahr: int | None, sensor: str = "landsat", max_wolken: int = 30,
                 limit: int = 30, zeit: str | None = None):
    """Sucht Szenen über dem Punkt, beste zuerst.

    Entweder `jahr` (dann bevorzugt Sommer, sonst ganzes Jahr) oder ein fester
    Zeitraum `zeit` wie "2026-10-01/2026-10-31" (für kurzfristige Auswertungen).
    """
    s = SENSOREN[sensor]
    punkt = {"type": "Point", "coordinates": [lon, lat]}
    if zeit:
        versuche = ((zeit, max_wolken),)
    else:
        versuche = ((_zeitfenster(lat, jahr), max_wolken), (f"{jahr}-01-01/{jahr}-12-31", 60))
    for zeit, wolken in versuche:
        suche = katalog().search(
            collections=[s["collection"]],
            intersects=punkt,
            datetime=zeit,
            query={"eo:cloud_cover": {"lt": wolken}},
            max_items=limit,
        )
        items = list(suche.items())
        if items:
            return sorted(items, key=lambda i: _rangfolge(i, sensor))
    return []


def _maske_ungueltig(maske: np.ndarray, sensor: str) -> np.ndarray:
    if sensor == "landsat":
        # qa_pixel Bits: 0 Füllwert, 1 erweiterte Wolke, 3 Wolke, 4 Wolkenschatten
        bits = (1 << 0) | (1 << 1) | (1 << 3) | (1 << 4)
        return (maske.astype(np.uint16) & bits) != 0
    # Sentinel-2 Szenenklassen: 0 keine Daten, 1 defekt, 3 Schatten, 8/9 Wolken, 10 Zirren
    return np.isin(maske, [0, 1, 3, 8, 9, 10])


def _skalierung(item, sensor: str) -> tuple[float, float]:
    """Rohwerte -> Reflexion: wert * faktor + offset."""
    if sensor == "landsat":
        return 0.0000275, -0.2
    baseline = item.properties.get("s2:processing_baseline", "0")
    try:
        offset = -0.1 if float(baseline) >= 4.0 else 0.0
    except ValueError:
        offset = 0.0
    return 0.0001, offset


def utm_zone(lon: float) -> int:
    return min(int((lon + 180) // 6) + 1, 60)


def _gitter(lat: float, lon: float) -> CRS:
    """Das Kartengitter des Ortes. Alle Bilder eines Ortes liegen darin, sonst passen die Pixel nicht aufeinander."""
    return CRS.from_epsg((32600 if lat >= 0 else 32700) + utm_zone(lon))


def ecken(lat: float, lon: float, radius_km: float) -> list[list[float]]:
    """Ecken des Bildausschnitts als [lon, lat]: oben links, oben rechts, unten rechts, unten links."""
    gitter = _gitter(lat, lon)
    x0, y0, x1, y1 = transform_bounds("EPSG:4326", gitter, *bbox_um_punkt(lat, lon, radius_km), densify_pts=21)
    lons, lats = transform(gitter, "EPSG:4326", [x0, x1, x1, x0], [y1, y1, y0, y0])
    return [[round(a, 6), round(b, 6)] for a, b in zip(lons, lats)]


def _lies_ausschnitt(href: str, bbox, form: tuple[int, int], methode: Resampling) -> np.ndarray:
    with rasterio.Env(**GDAL_ENV), rasterio.open(href) as src:
        gitter = _gitter((bbox[1] + bbox[3]) / 2, (bbox[0] + bbox[2]) / 2)

        def lesen(quelle):
            b = transform_bounds("EPSG:4326", quelle.crs, *bbox, densify_pts=21)
            return from_bounds(*b, transform=quelle.transform)
        # Landsat nutzt auch auf der Südhalbkugel Nord-Zonen. Das ist dasselbe Gitter, nur verschoben.
        if src.crs.to_epsg() and src.crs.to_epsg() % 100 == gitter.to_epsg() % 100:
            return src.read(1, window=lesen(src), out_shape=form, resampling=methode, boundless=True, fill_value=0)
        with WarpedVRT(src, crs=gitter, resampling=methode, nodata=0) as vrt:
            # Das umgerechnete Bild kann kleiner sein als das Fenster: fehlende Ränder mit 0 (ungültig) füllen
            f = lesen(vrt)
            ganz = rasterio.windows.Window(0, 0, vrt.width, vrt.height)
            if not rasterio.windows.intersect(f, ganz):
                return np.zeros(form, dtype=src.dtypes[0])
            teil = f.intersection(ganz)
            ziel = np.zeros(form, dtype=src.dtypes[0])
            sy, sx = form[0] / f.height, form[1] / f.width
            z0, s0 = round((teil.row_off - f.row_off) * sy), round((teil.col_off - f.col_off) * sx)
            h, w = min(max(round(teil.height * sy), 1), form[0] - z0), min(max(round(teil.width * sx), 1), form[1] - s0)
            if h > 0 and w > 0:
                ziel[z0:z0 + h, s0:s0 + w] = vrt.read(1, window=teil, out_shape=(h, w), resampling=methode)
            return ziel


def lade_szene(item, lat: float, lon: float, radius_km: float, sensor: str) -> dict:
    s = SENSOREN[sensor]
    bbox = bbox_um_punkt(lat, lon, radius_km)
    seite = max(16, round(2 * radius_km * 1000 / s["aufloesung_m"]))
    form = (seite, seite)

    maske_roh = _lies_ausschnitt(item.assets[s["maske"]].href, bbox, form, Resampling.nearest)
    ungueltig = _maske_ungueltig(maske_roh, sensor)

    faktor, offset = _skalierung(item, sensor)
    baender = {}
    for name, asset in s["baender"].items():
        roh = _lies_ausschnitt(item.assets[asset].href, bbox, form, Resampling.bilinear).astype(np.float32)
        wert = roh * faktor + offset
        wert[(roh == 0) | ungueltig] = np.nan
        baender[name] = np.clip(wert, -0.05, 1.5)

    gueltig = float(np.mean(~np.isnan(baender["rot"])))
    return {
        "baender": baender,
        "meta": {
            "id": item.id,
            "datum": item.datetime.date().isoformat() if item.datetime else "",
            "plattform": item.properties.get("platform", sensor),
            "wolken_szene": round(float(item.properties.get("eo:cloud_cover", -1)), 1),
            "gueltig_anteil": round(gueltig, 3),
            "radius_km": radius_km,
            "sensor": sensor,
            "aufloesung_m": s["aufloesung_m"],
        },
    }


def ergaenzen(bild: dict, lat: float, lon: float) -> bool:
    """Älter gespeicherten Bildern fehlt das zweite kurzwellige Band, das die Modelle brauchen. Nur dieses nachladen."""
    if "swir2" in bild["baender"]:
        return False
    sensor = bild["meta"]["sensor"]
    s = SENSOREN[sensor]
    item = next(katalog().search(collections=[s["collection"]], ids=[bild["meta"]["id"]]).items())
    roh = _lies_ausschnitt(item.assets[s["baender"]["swir2"]].href, bbox_um_punkt(lat, lon, bild["meta"]["radius_km"]),
                           bild["baender"]["rot"].shape, Resampling.bilinear).astype(np.float32)
    faktor, offset = _skalierung(item, sensor)
    wert = np.clip(roh * faktor + offset, -0.05, 1.5)
    wert[(roh == 0) | np.isnan(bild["baender"]["rot"])] = np.nan
    bild["baender"]["swir2"] = wert
    return True


def lade_bild(lat: float, lon: float, jahr: int | None, radius_km: float = 2.0, sensor: str = "landsat",
              versuche: int = 3, min_gueltig: float = 0.7, zeit: str | None = None,
              max_wolken: int = 30) -> dict | None:
    """Bestes Bild eines Jahres (oder Zeitraums). Probiert bis zu `versuche` Szenen, falls der Ausschnitt bewölkt ist."""
    bestes = None
    for item in finde_szenen(lat, lon, jahr, sensor, max_wolken=max_wolken, zeit=zeit)[:versuche]:
        try:
            bild = lade_szene(item, lat, lon, radius_km, sensor)
        except Exception as fehler:  # einzelne kaputte Szene soll nicht alles stoppen
            print(f"[satellit] {item.id}: {fehler}")
            continue
        if bestes is None or bild["meta"]["gueltig_anteil"] > bestes["meta"]["gueltig_anteil"]:
            bestes = bild
        if bild["meta"]["gueltig_anteil"] >= min_gueltig:
            break
    return bestes


def verfuegbare_jahre(sensor: str, ab: int = 2000) -> list[int]:
    return list(range(max(ab, SENSOREN[sensor]["erstes_jahr"]), date.today().year + 1))
