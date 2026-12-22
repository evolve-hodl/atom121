"""Data for the crop analysis. Everything without an account.

plants()   NOAA Vegetation Health: plant condition per province, week and crop mask, since 1981
weather()     NASA POWER: rain, maximum temperature, soil moisture per point and day, since 1984
usda()       USDA Crop Production, August reports since 1995: previous year's yield and the forecast at the time per US state
ibge()       IBGE: soybean yields per Brazilian state
Results are stored in data/cache/cropland/ and only refreshed when needed.
"""
from __future__ import annotations

import datetime as dt
import re
import time
from io import StringIO

import numpy as np
import pandas as pd
import requests

from atom import cache

HEADERS = {"User-Agent": "geo-private-tool/0.5"}
NOAA = "https://www.star.nesdis.noaa.gov/smcd/emb/vci/VH/get_TS_admin.php"
POWER = "https://power.larc.nasa.gov/api/temporal/daily/point"
ESMIS = "https://esmis.nal.usda.gov"
FOLDER = cache.CACHE_FOLDER / "cropland"
START = 1984


def _fetch(url: str, attempts: int = 4, **params) -> requests.Response:
    for i in range(attempts):
        try:
            r = requests.get(url, params=params or None, headers=HEADERS, timeout=120)
            if r.status_code == 200:
                return r
            failed = f"HTTP {r.status_code}"
        except requests.RequestException as e:
            failed = repr(e)
        time.sleep(3 * (i + 1))
    raise RuntimeError(f"{url}: {failed}")


def _fresh(path, days: float) -> bool:
    return path.exists() and time.time() - path.stat().st_mtime < days * 86400


def _path(name: str):
    FOLDER.mkdir(parents=True, exist_ok=True)
    return FOLDER / f"{cache.slug(name)}.parquet"


def province_number(country: str, search: str) -> int:
    """Find the NOAA number of a province by name (numbers are assigned alphabetically but not documented)."""
    stored = cache.load_json("cropland", cache.slug("provinces", country)) or {}
    if not stored:
        for n in range(1, 100):
            text = _fetch(NOAA, country=country, provinceID=n, year1=2025, year2=2025, type="Mean").text
            m = re.search(r"Province=\s*\d+:\s*([^,<]*),", text)
            if not m or not m[1].strip() or "2025, 1" not in text.replace("2025,  1", "2025, 1"):
                break
            stored[m[1].strip()] = n
        cache.save_json("cropland", cache.slug("provinces", country), stored)
    hits = [n for name, n in stored.items() if search.lower() in name.lower()]
    if not hits:
        raise KeyError(f"{search} not in {country}: {list(stored)}")
    return hits[0]


def _plants_text(country: str, province: int, crop: str, since: int, until: int) -> tuple[str, pd.DataFrame]:
    text = _fetch(NOAA, country=country, provinceID=province, year1=since, year2=until, type="Mean", TagCropland=crop).text
    name = re.search(r"Province=\s*\d+:\s*([^,<]*),", text)
    rows = re.findall(r"^(?:.*<pre>)?\s*(\d{4}),\s*(\d+),\s*([-\d.]+),\s*([-\d.]+),\s*([-\d.]+),\s*([-\d.]+),\s*([-\d.]+)", text, flags=re.M)
    df = pd.DataFrame(rows, columns=["year", "week", "ndvi", "temp", "vci", "tci", "vhi"]).astype(float)
    df[["year", "week"]] = df[["year", "week"]].astype(int)
    return (name[1].strip() if name else ""), df.where(df >= 0)


def plants(country: str, province: int, crop: str) -> pd.DataFrame:
    """Weekly values: vci = greenness against the range of earlier years, tci = heat, vhi = mean of both (0 bad, 100 good)."""
    path, year = _path(f"plants_{country}_{province}_{crop}"), dt.date.today().year
    alt = pd.read_parquet(path) if path.exists() else None
    if alt is not None and _fresh(path, 3):
        return alt
    try:
        name, new = _plants_text(country, province, crop, START if alt is None else year - 1, year)
    except RuntimeError:
        if alt is None:
            raise
        return alt
    if new["vhi"].notna().sum() == 0:  # an empty answer must not replace the last two years
        if alt is None:
            raise RuntimeError(f"NOAA: no values for {country} {province} {crop}")
        return alt
    df = new if alt is None else pd.concat([alt[alt["year"] < year - 1], new], ignore_index=True)
    df.attrs["name"] = name
    df.to_parquet(path)
    return df


def weather(lat: float, lon: float) -> pd.DataFrame:
    """Daily values: rain (mm), tmax (°C), ground (moisture in the root zone, 0 to 1)."""
    path, today = _path(f"weather_{lat}_{lon}"), dt.date.today()
    alt = pd.read_parquet(path) if path.exists() else None
    if alt is not None and _fresh(path, 3):
        return alt
    since = f"{START}0101" if alt is None else f"{today.year - 1}0101"
    try:
        d = _fetch(POWER, parameters="T2M_MAX,PRECTOTCORR,GWETROOT", community="AG", latitude=lat, longitude=lon,
                   start=since, end=f"{today:%Y%m%d}", format="JSON").json()["properties"]["parameter"]
    except (RuntimeError, KeyError, ValueError):
        if alt is None:
            raise
        return alt
    new = pd.DataFrame({"rain": d["PRECTOTCORR"], "tmax": d["T2M_MAX"], "ground": d["GWETROOT"]})
    new.index = pd.to_datetime(new.index, format="%Y%m%d")
    new = new.where(new > -900)
    df = new if alt is None else pd.concat([alt[alt.index < new.index[0]], new])
    df.to_parquet(path)
    return df


# ------------------------------------------------------------------ USDA
STATES = {"IA": "Iowa", "IL": "Illinois", "IN": "Indiana", "OH": "Ohio", "NE": "Nebraska", "KS": "Kansas", "MN": "Minnesota", "WI": "Wisconsin",
           "SD": "South Dakota", "ND": "North Dakota", "MO": "Missouri", "MI": "Michigan", "KY": "Kentucky", "TN": "Tennessee", "AR": "Arkansas",
           "MS": "Mississippi", "NC": "North Carolina", "US": "United States"}
TABLES = {"corn": r"Corn for Grain:?\s+Area Harvested,\s+Yield,?\s+and\s+Production", "soy": r"Soybeans for Beans:?\s+Area Harvested,\s+Yield,?\s+and\s+Production"}


def parse_report(text: str, crop: str) -> pd.DataFrame:
    """Table from a report: area and yield per state, previous and current year (bushels per acre)."""
    for m in re.finditer(TABLES[crop], text, flags=re.I):
        part = text[m.start():m.start() + 9000]
        # The table of contents has the same title but no numbers
        if "...." in part[:260] or not re.search(r"Area harvested\s*:", part[:900], flags=re.I):
            continue
        rows = {}
        for z in part.splitlines():
            for k, n in STATES.items():
                if re.match(rf"\s*({k}|{n})\b[^:]*:", z) and k not in rows:
                    numbers = re.findall(r"(?<![\d/])\d[\d,]*\.?\d*", z.split(":", 1)[1])
                    if len(numbers) >= 4:
                        rows[k] = [float(x.replace(",", "")) for x in numbers[:4]]
            if "US" in rows:
                break
        if "US" in rows and "IA" in rows:
            return pd.DataFrame.from_dict(rows, orient="index", columns=["area_prev_year", "area", "yield_prev_year", "crop_yield"])
    raise ValueError(f"Table {crop} not found")


def _report_list() -> list[str]:
    """Addresses of all text reports in the USDA archive. Old pages do not change, new ones come first."""
    alt = cache.load_json("cropland", "usda_list") or []
    path = FOLDER / "usda_list.json"
    if alt and _fresh(path, 3):
        return alt
    new: list[str] = []
    for side in range(60):
        finding = [f for f in re.findall(r'href="([^"]+\.txt)"', _fetch(f"{ESMIS}/publication/crop-production", page=side).text)]
        if not finding and side > 40 or (alt and set(finding) & set(alt)):
            new += [f for f in finding if f not in alt]
            break
        new += finding
    entries = list(dict.fromkeys(new + alt))
    cache.save_json("cropland", "usda_list", entries)
    return entries


def _report(entries: list[str], year: int, month: int) -> str | None:
    muster = rf"(crop{month:02d}{year % 100:02d}(_\d)?|CropProd-{month:02d}-\d\d-{year}(_revision)?)\.txt$"
    addresses = [u for u in entries if re.search(muster, u)]
    if not addresses:
        return None
    u = sorted(addresses, key=lambda x: "revision" in x)[-1]  # prefer the corrected version
    file = FOLDER / "usda" / u.split("/")[-1]
    if not file.exists():
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(_fetch(ESMIS + u).content)
    return file.read_text(encoding="latin1")


def usda(crop: str) -> pd.DataFrame:
    """Columns: state, year, crop_yield (final), area (final), forecast_august, area_august, forecast_latest.

    The final yield of a year comes from the August report of the following year.
    """
    entries, today = _report_list(), dt.date.today()
    rows: dict[tuple, dict] = {}
    for year in range(1995, today.year + 1):
        text = _report(entries, year, 8)
        if text is None:
            continue
        for state, z in parse_report(text, crop).iterrows():
            rows.setdefault((state, year - 1), {}).update(crop_yield=z["yield_prev_year"], area=z["area_prev_year"])
            rows.setdefault((state, year), {}).update(forecast_august=z["crop_yield"], area_august=z["area"])
    for month in (11, 10, 9):  # latest forecast for the current year
        text = _report(entries, today.year, month)
        if text:
            for state, z in parse_report(text, crop).iterrows():
                rows.setdefault((state, today.year), {}).update(forecast_latest=z["crop_yield"], forecast_month=month)
            break
    df = pd.DataFrame([{"state": s, "year": j, **w} for (s, j), w in rows.items()])
    return df.sort_values(["state", "year"], ignore_index=True)


# ------------------------------------------------------------------ Brazil
BRAZIL = {"51": "MT", "41": "PR", "43": "RS", "52": "GO", "50": "MS", "31": "MG", "29": "BA", "35": "SP", "42": "SC", "17": "TO", "21": "MA"}


def ibge() -> pd.DataFrame:
    """Soybeans per state: crop_yield (kg/ha) and area (ha). Year = harvest year (harvest mostly January to April)."""
    path = _path("ibge_soy")
    if not _fresh(path, 30):
        d = _fetch("https://apisidra.ibge.gov.br/values/t/1612/n3/all/v/112,216/p/all/c81/2713").json()[1:]
        df = pd.DataFrame([{"state": BRAZIL.get(z["D1C"]), "year": int(z["D3C"]), "what": {"112": "crop_yield", "216": "area"}[z["D2C"]],
                            "value": pd.to_numeric(z["V"], errors="coerce")} for z in d]).dropna()
        df.pivot_table(index=["state", "year"], columns="what", values="value").reset_index().to_parquet(path)
    return pd.read_parquet(path)


def is_missing(x) -> bool:
    return x is None or (isinstance(x, float) and np.isnan(x))
