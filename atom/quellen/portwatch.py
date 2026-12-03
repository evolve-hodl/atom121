"""Welthandel auf See: IMF PortWatch (AIS-Schiffssignale, täglich seit 2019, ohne Konto).

Mengen sind Schätzungen in Tonnen aus Schiffsgröße und Tiefgang, keine Zollstatistik.
Die Daten erscheinen wöchentlich, die letzten Tage können später noch revidiert werden.
Quelle: https://portwatch.imf.org
"""
from __future__ import annotations

import time

import pandas as pd
import requests

from atom import cache

BASIS = "https://services9.arcgis.com/weJ1QsnbMYJlCHdG/arcgis/rest/services"
KOPF = {"User-Agent": "geo-private-tool/0.3"}
MAX_ALTER_STUNDEN = 12

MEERENGEN = {
    "chokepoint1": "Suezkanal", "chokepoint2": "Panamakanal", "chokepoint4": "Bab al-Mandab",
    "chokepoint5": "Straße von Malakka", "chokepoint6": "Straße von Hormus",
    "chokepoint7": "Kap der Guten Hoffnung", "chokepoint3": "Bosporus", "chokepoint11": "Taiwanstraße",
}
LAENDER = {
    "WLD": "Welt", "CHN": "China", "USA": "USA", "163": "Euroraum", "IND": "Indien", "JPN": "Japan",
    "KOR": "Südkorea", "510": "ASEAN-5", "AUS": "Australien", "BRA": "Brasilien", "SAU": "Saudi-Arabien",
    "400": "Nahost und Zentralasien", "205": "Lateinamerika", "603": "Subsahara-Afrika",
}
LAND_SPALTEN = ["export", "import", "export_container", "import_container", "export_dry_bulk",
                "import_dry_bulk", "export_tanker", "import_tanker"]
ENGE_SPALTEN = ["n_total", "n_container", "n_dry_bulk", "n_tanker", "capacity", "capacity_tanker"]


def _abfrage(dienst: str, where: str, spalten: list[str]) -> pd.DataFrame:
    """Alle Zeilen holen. Der Server liefert seitenweise, deshalb die Schleife."""
    zeilen: list[dict] = []
    while True:
        for versuch in range(3):
            try:
                antwort = requests.get(f"{BASIS}/{dienst}/FeatureServer/0/query", headers=KOPF, timeout=90, params={
                    "where": where, "outFields": ",".join(["date"] + spalten), "orderByFields": "date,ObjectId",
                    "resultOffset": len(zeilen), "returnGeometry": "false", "f": "json"})
                antwort.raise_for_status()
                daten = antwort.json()
                if "features" not in daten:
                    raise RuntimeError(f"PortWatch: {daten.get('error')}")
                break
            except (requests.RequestException, RuntimeError, ValueError):
                if versuch == 2:
                    raise
                time.sleep(2 * (versuch + 1))
        zeilen += [f["attributes"] for f in daten["features"]]
        if not daten.get("exceededTransferLimit") or not daten["features"]:
            break
    df = pd.DataFrame(zeilen)
    df["date"] = pd.to_datetime(df["date"])
    return df.drop_duplicates("date").set_index("date").sort_index().astype(float)


def _mit_cache(name: str, laden) -> pd.DataFrame:
    pfad = cache.CACHE_ORDNER / "portwatch" / f"{name}.parquet"
    pfad.parent.mkdir(parents=True, exist_ok=True)
    if pfad.exists() and time.time() - pfad.stat().st_mtime < MAX_ALTER_STUNDEN * 3600:
        return pd.read_parquet(pfad)
    try:
        df = laden()
    except Exception as fehler:
        if pfad.exists():  # lieber ältere Daten als keine. Das Datum der Daten zeigt die App immer an.
            print(f"[portwatch] {name}: {fehler}, nutze gespeicherten Stand")
            return pd.read_parquet(pfad)
        raise
    df.to_parquet(pfad)
    return df


def land(iso: str) -> pd.DataFrame:
    return _mit_cache(f"land_{iso}", lambda: _abfrage("Daily_Trade_Data_REG", f"ISO3='{iso}'", LAND_SPALTEN))


def meerenge(portid: str) -> pd.DataFrame:
    return _mit_cache(portid, lambda: _abfrage("Daily_Chokepoints_Data", f"portid='{portid}'", ENGE_SPALTEN))
