"""Official figures for a location: country, US county or EU NUTS 3 region. Everything without an account.

  World Bank  country: economy, share of industry, population (CC BY 4.0)
  OECD        country: rents and house prices as an index (CC BY 4.0)
  Eurostat    region: population, large value added of industry (reuse permitted, attribution)
  BLS         US county: employment in total and in manufacturing, from 2014 (public domain)
  FHFA        US county: house price index (public domain)
  US Census   US county: median rent, 5-year average, from 2021 (public domain)

config/test_locations.yaml states which region belongs to a location: country "DEU", region "eu:DE40C" or "us:48453".
A region is much larger than the image area. Together they only show whether the direction matches.
"""
from __future__ import annotations

import io
import time

import pandas as pd
import requests

from atom import cache

HEADERS = {"User-Agent": "Mozilla/5.0"}
FRESH = 30 * 24 * 3600  # seconds, then reload


def _fetch(url: str, **kw) -> requests.Response:
    for attempt in range(3):
        try:
            r = requests.get(url, headers=HEADERS, timeout=90, **kw)
            if r.status_code < 500:
                r.raise_for_status()
                return r
        except (requests.ConnectionError, requests.Timeout):
            if attempt == 2:
                raise
        time.sleep(2 + 3 * attempt)
    r.raise_for_status()
    return r


def _remembered(key: str, load) -> dict[int, float]:
    """Yearly series from the cache or fresh. If loading fails, the old version is used."""
    key = cache.slug(key)
    alt = cache.load_json("official_stats", key)
    if alt and time.time() - alt["as_of"] < FRESH:
        return alt["values"]
    try:
        values = {str(j): float(w) for j, w in load().items() if w is not None and pd.notna(w)}
    except Exception as e:
        print(f"[official stats] {key}: {e!r}")
        return alt["values"] if alt else {}
    cache.save_json("official_stats", key, {"as_of": time.time(), "values": values})
    return values


def _series(key: str, load) -> pd.Series:
    return pd.Series({int(j): w for j, w in _remembered(key, load).items()}, dtype=float).sort_index()


def world_bank(country: str, ident: str) -> pd.Series:
    def load():
        d = _fetch(f"https://api.worldbank.org/v2/country/{country}/indicator/{ident}", params={"format": "json", "per_page": 100}).json()
        return {z["date"]: z["value"] for z in d[1] or []}
    return _series(f"wb_{country}_{ident}", load)


def oecd(country: str, mass: str) -> pd.Series:
    """mass: RPI = rents, HPI = house prices, 2015 = 100. Also contains OECD forecasts, so the current year is left out."""
    def load():
        r = _fetch(f"https://sdmx.oecd.org/public/rest/data/OECD.ECO.MPD,DSD_AN_HOUSE_PRICES@DF_HOUSE_PRICES,1.0/{country}.A.{mass}.?startPeriod=2000&format=csvfile")
        d = pd.read_csv(io.StringIO(r.text))
        d = d[d["TIME_PERIOD"].astype(int) < pd.Timestamp.now().year]
        return dict(zip(d["TIME_PERIOD"], d["OBS_VALUE"]))
    return _series(f"oecd_{country}_{mass}", load)


def eurostat(table: str, region: str, **filter_) -> pd.Series:
    def load():
        d = _fetch(f"https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/{table}", params={"format": "JSON", "geo": region, **filter_}).json()
        return {j: d["value"].get(str(i)) for j, i in d["dimension"]["time"]["category"]["index"].items()}
    return _series("_".join(["es", table, region, *map(str, filter_.values())]), load)


def bls(county: str, sector: str) -> pd.Series:
    """Employment in private companies. sector: "10" = all, "31-33" = manufacturing. Some small counties are suppressed."""
    def load():
        values = {}
        for year in range(2014, pd.Timestamp.now().year):
            r = requests.get(f"https://data.bls.gov/cew/data/api/{year}/a/area/{county}.csv", headers=HEADERS, timeout=60)
            if r.status_code != 200:
                continue
            d = pd.read_csv(io.StringIO(r.text), dtype={"industry_code": str})
            z = d[(d["own_code"] == 5) & (d["industry_code"] == sector) & (d["disclosure_code"] != "N")]
            if len(z):
                values[year] = z["annual_avg_emplvl"].iloc[0]
        return values
    return _series(f"bls_{county}_{sector}", load)


def fhfa_all() -> pd.DataFrame:
    """House price index of all US counties: rows = years, columns = county number."""
    path = cache.CACHE_FOLDER / "official_stats" / "fhfa_counties.csv"
    if not path.exists() or time.time() - path.stat().st_mtime > FRESH:
        d = pd.read_excel(io.BytesIO(_fetch("https://www.fhfa.gov/hpi/download/annual/hpi_at_county.csv").content), header=None)
        d = d[pd.to_numeric(d[3], errors="coerce").notna()]
        d = pd.DataFrame({"county": d[2].astype(str).str.zfill(5), "year": d[3].astype(int), "index": pd.to_numeric(d[5], errors="coerce")}).dropna()
        path.parent.mkdir(parents=True, exist_ok=True)
        d.to_csv(path, index=False)
    d = pd.read_csv(path, dtype={"county": str})
    return d.pivot_table(index="year", columns="county", values="index")


def census_rents() -> pd.DataFrame:
    """Median monthly rent (USD) of all US counties, each the average of the five years up to the stated year."""
    path = cache.CACHE_FOLDER / "official_stats" / "census_rents.csv"
    if not path.exists() or time.time() - path.stat().st_mtime > 6 * FRESH:
        parts = {}
        for year in range(2021, pd.Timestamp.now().year):
            r = requests.get(f"https://www2.census.gov/programs-surveys/acs/summary_file/{year}/table-based-SF/data/5YRData/acsdt5y{year}-b25064.dat", headers=HEADERS, timeout=180)
            if r.status_code == 200:
                d = pd.read_csv(io.StringIO(r.text), sep="|")
                d = d[d["GEO_ID"].str.startswith("0500000US")]
                w = pd.to_numeric(d["B25064_E001"], errors="coerce")
                parts[year] = pd.Series(w.where(w > 0).values, index=d["GEO_ID"].str[-5:])
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(parts).T.rename_axis("year").to_csv(path)
    return pd.read_csv(path, index_col="year")


def for_place(place: dict) -> dict[str, dict]:
    """All available official series: {key: {name, series, unit, scope, source}}. Missing ones are left out."""
    country, (kind, _, code) = place.get("country"), (place.get("region") or "").partition(":")
    output = {}

    def add_item(slug, name, series, unit, scope, source):
        if len(series) >= 3:
            output[slug] = {"name": name, "series": series, "unit": unit, "scope": scope, "source": source}

    if kind == "eu":
        add_item("population_region", "Population", eurostat("demo_r_pjanaggr3", code, sex="T", age="TOTAL"), "", "Region", "Eurostat")
        add_item("industry_region", "Gross value added of industry, not adjusted for inflation", eurostat("nama_10r_3gva", code, nace_r2="B-E", unit="CP_MEUR"), " m €", "Region", "Eurostat")
    if kind == "us":
        add_item("jobs_region", "Employment", bls(code, "10"), "", "county", "US Bureau of Labor Statistics (BLS)")
        add_item("industry_region", "Manufacturing employment", bls(code, "31-33"), "", "county", "US Bureau of Labor Statistics (BLS)")
        for slug, name, fetch, unit, source in (("house_prices_region", "House prices", fhfa_all, "", "FHFA"), ("rents_region", "Median monthly rent", census_rents, " $", "US Census Bureau")):
            try:
                d = fetch()
                add_item(slug, name, d[code].dropna() if code in d else pd.Series(dtype=float), unit, "county", source)
            except Exception as e:
                print(f"[official stats] {source} {code}: {e!r}")
    if country:
        add_item("economy_country", "Economic output, inflation-adjusted", world_bank(country, "NY.GDP.MKTP.KD"), " $", "country", "World Bank")
        add_item("industry_share_country", "Industry as a share of the economy", world_bank(country, "NV.IND.TOTL.ZS"), "%", "country", "World Bank")
        add_item("population_country", "Population", world_bank(country, "SP.POP.TOTL"), "", "country", "World Bank")
        add_item("rents_country", "Rents (2015 = 100)", oecd(country, "RPI"), "", "country", "OECD")
        add_item("house_prices_country", "House prices (2015 = 100)", oecd(country, "HPI"), "", "country", "OECD")
    return output
