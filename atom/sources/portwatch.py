"""World trade at sea: IMF PortWatch (AIS ship signals, daily since 2019, no account).

Quantities are estimates in tonnes from ship size and draught, not customs statistics.
Data appear weekly, and the last days can still be revised.
Source: https://portwatch.imf.org
"""
from __future__ import annotations

import time

import pandas as pd
import requests

from atom import cache

BASE = "https://services9.arcgis.com/weJ1QsnbMYJlCHdG/arcgis/rest/services"
HEADERS = {"User-Agent": "geo-private-tool/0.3"}
MAX_AGE_HOURS = 12

STRAITS = {
    "chokepoint1": "Suez Canal", "chokepoint2": "Panama Canal", "chokepoint4": "Bab el-Mandeb",
    "chokepoint5": "Strait of Malacca", "chokepoint6": "Strait of Hormuz",
    "chokepoint7": "Cape of Good Hope", "chokepoint3": "Bosporus", "chokepoint11": "Taiwan Strait",
}
COUNTRIES = {
    "WLD": "World", "CHN": "China", "USA": "USA", "163": "Euro area", "IND": "India", "JPN": "Japan",
    "KOR": "South Korea", "510": "ASEAN-5", "AUS": "Australia", "BRA": "Brazil", "SAU": "Saudi Arabia",
    "400": "Middle East and Central Asia", "205": "Latin America", "603": "Sub-Saharan Africa",
}
COUNTRY_COLUMNS = ["export", "import", "export_container", "import_container", "export_dry_bulk",
                "import_dry_bulk", "export_tanker", "import_tanker"]
STRAIT_COLUMNS = ["n_total", "n_container", "n_dry_bulk", "n_tanker", "capacity", "capacity_tanker"]


def _query(service: str, where: str, columns: list[str]) -> pd.DataFrame:
    """Fetch all rows. The server delivers page by page, hence the loop."""
    rows: list[dict] = []
    while True:
        for attempt in range(3):
            try:
                response = requests.get(f"{BASE}/{service}/FeatureServer/0/query", headers=HEADERS, timeout=90, params={
                    "where": where, "outFields": ",".join(["date"] + columns), "orderByFields": "date,ObjectId",
                    "resultOffset": len(rows), "returnGeometry": "false", "f": "json"})
                response.raise_for_status()
                data = response.json()
                if not data.get("features") and not rows:
                    raise RuntimeError(f"PortWatch: {data.get('error') or 'no rows'}")
                break
            except (requests.RequestException, RuntimeError, ValueError):
                if attempt == 2:
                    raise
                time.sleep(2 * (attempt + 1))
        rows += [f["attributes"] for f in data.get("features", [])]
        if not data.get("exceededTransferLimit") or not data.get("features"):
            break
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    return df.drop_duplicates("date").set_index("date").sort_index().astype(float)


def _cached(name: str, load) -> pd.DataFrame:
    path = cache.CACHE_FOLDER / "portwatch" / f"{name}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and time.time() - path.stat().st_mtime < MAX_AGE_HOURS * 3600:
        return pd.read_parquet(path)
    try:
        df = load()
    except Exception as failed:
        if path.exists():  # older data is better than none. The app always shows the date of the data
            print(f"[portwatch] {name}: {failed}, using the stored version")
            return pd.read_parquet(path)
        raise
    df.to_parquet(path)
    return df


def country(iso: str) -> pd.DataFrame:
    return _cached(f"country_{iso}", lambda: _query("Daily_Trade_Data_REG", f"ISO3='{iso}'", COUNTRY_COLUMNS))


def strait(portid: str) -> pd.DataFrame:
    return _cached(portid, lambda: _query("Daily_Chokepoints_Data", f"portid='{portid}'", STRAIT_COLUMNS))
