"""Amtliche Zahlen zu einem Ort: Land, Landkreis (USA) oder NUTS-3-Region (EU). Alles ohne Konto.

  Weltbank   Land: Wirtschaft, Industrieanteil, Einwohner (CC BY 4.0)
  OECD       Land: Mieten und Hauspreise als Index (CC BY 4.0)
  Eurostat   Region: Einwohner, Wertschöpfung der Industrie (Weiterverwendung erlaubt, Quellenangabe)
  BLS        US-Landkreis: Beschäftigte gesamt und in der Industrie, ab 2014 (gemeinfrei)
  FHFA       US-Landkreis: Hauspreisindex (gemeinfrei)
  US-Zensus  US-Landkreis: mittlere Miete, 5-Jahres-Schnitt, ab 2021 (gemeinfrei)

Welche Region zu einem Ort gehört, steht in config/testorte.yaml: land "DEU", region "eu:DE40C" oder "us:48453".
Eine Region ist viel größer als der Bildausschnitt. Beides zusammen zeigt nur, ob die Richtung passt.
"""
from __future__ import annotations

import io
import time

import pandas as pd
import requests

from atom import cache

KOPF = {"User-Agent": "Mozilla/5.0"}
FRISCH = 30 * 24 * 3600  # Sekunden, danach neu laden


def _holen(url: str, **kw) -> requests.Response:
    for versuch in range(3):
        try:
            r = requests.get(url, headers=KOPF, timeout=90, **kw)
            if r.status_code < 500:
                r.raise_for_status()
                return r
        except (requests.ConnectionError, requests.Timeout):
            if versuch == 2:
                raise
        time.sleep(2 + 3 * versuch)
    r.raise_for_status()
    return r


def _gemerkt(key: str, laden) -> dict[int, float]:
    """Jahresreihe aus dem Zwischenspeicher oder neu. Schlägt das Laden fehl, gilt der alte Stand."""
    key = cache.schluessel(key)
    alt = cache.json_laden("statistik", key)
    if alt and time.time() - alt["stand"] < FRISCH:
        return alt["werte"]
    try:
        werte = {str(j): float(w) for j, w in laden().items() if w is not None and pd.notna(w)}
    except Exception as e:
        print(f"[statistik] {key}: {e!r}")
        return alt["werte"] if alt else {}
    cache.json_speichern("statistik", key, {"stand": time.time(), "werte": werte})
    return werte


def _reihe(key: str, laden) -> pd.Series:
    return pd.Series({int(j): w for j, w in _gemerkt(key, laden).items()}, dtype=float).sort_index()


def weltbank(land: str, kennung: str) -> pd.Series:
    def laden():
        d = _holen(f"https://api.worldbank.org/v2/country/{land}/indicator/{kennung}", params={"format": "json", "per_page": 100}).json()
        return {z["date"]: z["value"] for z in d[1] or []}
    return _reihe(f"wb_{land}_{kennung}", laden)


def oecd(land: str, mass: str) -> pd.Series:
    """mass: RPI = Mieten, HPI = Hauspreise, 2015 = 100. Enthält auch OECD-Vorhersagen, deshalb ohne laufendes Jahr."""
    def laden():
        r = _holen(f"https://sdmx.oecd.org/public/rest/data/OECD.ECO.MPD,DSD_AN_HOUSE_PRICES@DF_HOUSE_PRICES,1.0/{land}.A.{mass}.?startPeriod=2000&format=csvfile")
        d = pd.read_csv(io.StringIO(r.text))
        d = d[d["TIME_PERIOD"].astype(int) < pd.Timestamp.now().year]
        return dict(zip(d["TIME_PERIOD"], d["OBS_VALUE"]))
    return _reihe(f"oecd_{land}_{mass}", laden)


def eurostat(tabelle: str, region: str, **filter_) -> pd.Series:
    def laden():
        d = _holen(f"https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/{tabelle}", params={"format": "JSON", "geo": region, **filter_}).json()
        return {j: d["value"].get(str(i)) for j, i in d["dimension"]["time"]["category"]["index"].items()}
    return _reihe("_".join(["es", tabelle, region, *map(str, filter_.values())]), laden)


def bls(kreis: str, branche: str) -> pd.Series:
    """Beschäftigte in Privatfirmen. branche: "10" = alle, "31-33" = Industrie. Manche kleinen Kreise sind gesperrt."""
    def laden():
        werte = {}
        for jahr in range(2014, pd.Timestamp.now().year):
            r = requests.get(f"https://data.bls.gov/cew/data/api/{jahr}/a/area/{kreis}.csv", headers=KOPF, timeout=60)
            if r.status_code != 200:
                continue
            d = pd.read_csv(io.StringIO(r.text), dtype={"industry_code": str})
            z = d[(d["own_code"] == 5) & (d["industry_code"] == branche) & (d["disclosure_code"] != "N")]
            if len(z):
                werte[jahr] = z["annual_avg_emplvl"].iloc[0]
        return werte
    return _reihe(f"bls_{kreis}_{branche}", laden)


def fhfa_alle() -> pd.DataFrame:
    """Hauspreisindex aller US-Landkreise: Zeilen = Jahre, Spalten = Kreisnummer."""
    pfad = cache.CACHE_ORDNER / "statistik" / "fhfa_kreise.csv"
    if not pfad.exists() or time.time() - pfad.stat().st_mtime > FRISCH:
        d = pd.read_excel(io.BytesIO(_holen("https://www.fhfa.gov/hpi/download/annual/hpi_at_county.csv").content), header=None)
        d = d[pd.to_numeric(d[3], errors="coerce").notna()]
        d = pd.DataFrame({"kreis": d[2].astype(str).str.zfill(5), "jahr": d[3].astype(int), "index": pd.to_numeric(d[5], errors="coerce")}).dropna()
        pfad.parent.mkdir(parents=True, exist_ok=True)
        d.to_csv(pfad, index=False)
    d = pd.read_csv(pfad, dtype={"kreis": str})
    return d.pivot_table(index="jahr", columns="kreis", values="index")


def zensus_mieten() -> pd.DataFrame:
    """Mittlere Monatsmiete (USD) aller US-Landkreise, jeweils Schnitt der fünf Jahre bis zum genannten Jahr."""
    pfad = cache.CACHE_ORDNER / "statistik" / "zensus_mieten.csv"
    if not pfad.exists() or time.time() - pfad.stat().st_mtime > 6 * FRISCH:
        teile = {}
        for jahr in range(2021, pd.Timestamp.now().year):
            r = requests.get(f"https://www2.census.gov/programs-surveys/acs/summary_file/{jahr}/table-based-SF/data/5YRData/acsdt5y{jahr}-b25064.dat", headers=KOPF, timeout=180)
            if r.status_code == 200:
                d = pd.read_csv(io.StringIO(r.text), sep="|")
                d = d[d["GEO_ID"].str.startswith("0500000US")]
                w = pd.to_numeric(d["B25064_E001"], errors="coerce")
                teile[jahr] = pd.Series(w.where(w > 0).values, index=d["GEO_ID"].str[-5:])
        pfad.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(teile).T.rename_axis("jahr").to_csv(pfad)
    return pd.read_csv(pfad, index_col="jahr")


def fuer_ort(ort: dict) -> dict[str, dict]:
    """Alle verfügbaren amtlichen Reihen: {Schlüssel: {name, reihe, einheit, gebiet, quelle}}. Fehlendes wird ausgelassen."""
    land, (art, _, code) = ort.get("land"), (ort.get("region") or "").partition(":")
    aus = {}

    def dazu(schluessel, name, reihe, einheit, gebiet, quelle):
        if len(reihe) >= 3:
            aus[schluessel] = {"name": name, "reihe": reihe, "einheit": einheit, "gebiet": gebiet, "quelle": quelle}

    if art == "eu":
        dazu("einwohner_region", "Einwohner", eurostat("demo_r_pjanaggr3", code, sex="T", age="TOTAL"), "", "Region", "Eurostat")
        dazu("industrie_region", "Wertschöpfung der Industrie", eurostat("nama_10r_3gva", code, nace_r2="B-E", unit="CP_MEUR"), " Mio. €", "Region", "Eurostat")
    if art == "us":
        dazu("jobs_region", "Beschäftigte", bls(code, "10"), "", "Landkreis", "US-Arbeitsministerium (BLS)")
        dazu("industrie_region", "Beschäftigte in der Industrie", bls(code, "31-33"), "", "Landkreis", "US-Arbeitsministerium (BLS)")
        for schluessel, name, holen, einheit, quelle in (("hauspreise_region", "Hauspreise", fhfa_alle, "", "FHFA"), ("mieten_region", "Mittlere Monatsmiete", zensus_mieten, " $", "US-Zensus")):
            try:
                d = holen()
                dazu(schluessel, name, d[code].dropna() if code in d else pd.Series(dtype=float), einheit, "Landkreis", quelle)
            except Exception as e:
                print(f"[statistik] {quelle} {code}: {e!r}")
    if land:
        dazu("wirtschaft_land", "Wirtschaftsleistung, preisbereinigt", weltbank(land, "NY.GDP.MKTP.KD"), " $", "Land", "Weltbank")
        dazu("industrieanteil_land", "Industrie an der Wirtschaft", weltbank(land, "NV.IND.TOTL.ZS"), " %", "Land", "Weltbank")
        dazu("einwohner_land", "Einwohner", weltbank(land, "SP.POP.TOTL"), "", "Land", "Weltbank")
        dazu("mieten_land", "Mieten (2015 = 100)", oecd(land, "RPI"), "", "Land", "OECD")
        dazu("hauspreise_land", "Hauspreise (2015 = 100)", oecd(land, "HPI"), "", "Land", "OECD")
    return aus
