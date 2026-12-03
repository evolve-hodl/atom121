"""Daten für die Ackerbau-Analyse. Alles ohne Konto.

pflanzen()   NOAA Vegetation Health: Zustand der Pflanzen pro Provinz, Woche und Fruchtmaske, seit 1981
wetter()     NASA POWER: Regen, Höchsttemperatur, Bodenfeuchte pro Punkt und Tag, seit 1984
usda()       USDA Crop Production, August-Berichte seit 1995: Vorjahresertrag und damalige Prognose je US-Staat
ibge()       IBGE: Sojaerträge je brasilianischem Bundesstaat
Ergebnisse liegen in daten/cache/acker/ und werden nur bei Bedarf erneuert.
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

KOPF = {"User-Agent": "geo-private-tool/0.5"}
NOAA = "https://www.star.nesdis.noaa.gov/smcd/emb/vci/VH/get_TS_admin.php"
POWER = "https://power.larc.nasa.gov/api/temporal/daily/point"
ESMIS = "https://esmis.nal.usda.gov"
ORDNER = cache.CACHE_ORDNER / "acker"
START = 1984


def _holen(url: str, versuche: int = 4, **params) -> requests.Response:
    for i in range(versuche):
        try:
            r = requests.get(url, params=params or None, headers=KOPF, timeout=120)
            if r.status_code == 200:
                return r
            fehler = f"HTTP {r.status_code}"
        except requests.RequestException as e:
            fehler = repr(e)
        time.sleep(3 * (i + 1))
    raise RuntimeError(f"{url}: {fehler}")


def _frisch(pfad, tage: float) -> bool:
    return pfad.exists() and time.time() - pfad.stat().st_mtime < tage * 86400


def _pfad(name: str):
    ORDNER.mkdir(parents=True, exist_ok=True)
    return ORDNER / f"{cache.schluessel(name)}.parquet"


def provinz_nummer(land: str, suche: str) -> int:
    """NOAA-Nummer einer Provinz nach Name suchen (Nummern sind alphabetisch vergeben, aber nicht dokumentiert)."""
    gespeichert = cache.json_laden("acker", cache.schluessel("provinzen", land)) or {}
    if not gespeichert:
        for n in range(1, 100):
            text = _holen(NOAA, country=land, provinceID=n, year1=2025, year2=2025, type="Mean").text
            m = re.search(r"Province=\s*\d+:\s*([^,<]*),", text)
            if not m or not m[1].strip() or "2025, 1" not in text.replace("2025,  1", "2025, 1"):
                break
            gespeichert[m[1].strip()] = n
        cache.json_speichern("acker", cache.schluessel("provinzen", land), gespeichert)
    treffer = [n for name, n in gespeichert.items() if suche.lower() in name.lower()]
    if not treffer:
        raise KeyError(f"{suche} nicht in {land}: {list(gespeichert)}")
    return treffer[0]


def _pflanzen_text(land: str, provinz: int, frucht: str, von: int, bis: int) -> tuple[str, pd.DataFrame]:
    text = _holen(NOAA, country=land, provinceID=provinz, year1=von, year2=bis, type="Mean", TagCropland=frucht).text
    name = re.search(r"Province=\s*\d+:\s*([^,<]*),", text)
    zeilen = re.findall(r"^(?:.*<pre>)?\s*(\d{4}),\s*(\d+),\s*([-\d.]+),\s*([-\d.]+),\s*([-\d.]+),\s*([-\d.]+),\s*([-\d.]+)", text, flags=re.M)
    df = pd.DataFrame(zeilen, columns=["jahr", "woche", "ndvi", "temp", "vci", "tci", "vhi"]).astype(float)
    df[["jahr", "woche"]] = df[["jahr", "woche"]].astype(int)
    return (name[1].strip() if name else ""), df.where(df >= 0)


def pflanzen(land: str, provinz: int, frucht: str) -> pd.DataFrame:
    """Wochenwerte: vci = Grün gegen die Spanne früherer Jahre, tci = Hitze, vhi = Mittel aus beiden (0 schlecht, 100 gut)."""
    pfad, jahr = _pfad(f"pflanzen_{land}_{provinz}_{frucht}"), dt.date.today().year
    alt = pd.read_parquet(pfad) if pfad.exists() else None
    if alt is not None and _frisch(pfad, 3):
        return alt
    try:
        name, neu = _pflanzen_text(land, provinz, frucht, START if alt is None else jahr - 1, jahr)
    except RuntimeError:
        if alt is None:
            raise
        return alt
    df = neu if alt is None else pd.concat([alt[alt["jahr"] < jahr - 1], neu], ignore_index=True)
    df.attrs["name"] = name
    df.to_parquet(pfad)
    return df


def wetter(lat: float, lon: float) -> pd.DataFrame:
    """Tageswerte: regen (mm), tmax (°C), boden (Feuchte im Wurzelraum, 0 bis 1)."""
    pfad, heute = _pfad(f"wetter_{lat}_{lon}"), dt.date.today()
    alt = pd.read_parquet(pfad) if pfad.exists() else None
    if alt is not None and _frisch(pfad, 3):
        return alt
    von = f"{START}0101" if alt is None else f"{heute.year - 1}0101"
    try:
        d = _holen(POWER, parameters="T2M_MAX,PRECTOTCORR,GWETROOT", community="AG", latitude=lat, longitude=lon,
                   start=von, end=f"{heute:%Y%m%d}", format="JSON").json()["properties"]["parameter"]
    except (RuntimeError, KeyError, ValueError):
        if alt is None:
            raise
        return alt
    neu = pd.DataFrame({"regen": d["PRECTOTCORR"], "tmax": d["T2M_MAX"], "boden": d["GWETROOT"]})
    neu.index = pd.to_datetime(neu.index, format="%Y%m%d")
    neu = neu.where(neu > -900)
    df = neu if alt is None else pd.concat([alt[alt.index < neu.index[0]], neu])
    df.to_parquet(pfad)
    return df


# ------------------------------------------------------------------ USDA
STAATEN = {"IA": "Iowa", "IL": "Illinois", "IN": "Indiana", "OH": "Ohio", "NE": "Nebraska", "KS": "Kansas", "MN": "Minnesota", "WI": "Wisconsin",
           "SD": "South Dakota", "ND": "North Dakota", "MO": "Missouri", "MI": "Michigan", "KY": "Kentucky", "TN": "Tennessee", "AR": "Arkansas",
           "MS": "Mississippi", "NC": "North Carolina", "US": "United States"}
TABELLEN = {"mais": r"Corn for Grain:?\s+Area Harvested,\s+Yield,?\s+and\s+Production", "soja": r"Soybeans for Beans:?\s+Area Harvested,\s+Yield,?\s+and\s+Production"}


def bericht_lesen(text: str, frucht: str) -> pd.DataFrame:
    """Tabelle aus einem Bericht: je Staat Fläche und Ertrag, Vorjahr und laufendes Jahr (bushel pro acre)."""
    for m in re.finditer(TABELLEN[frucht], text, flags=re.I):
        teil = text[m.start():m.start() + 9000]
        # Das Inhaltsverzeichnis nennt denselben Titel, hat aber keine Zahlen
        if "...." in teil[:260] or not re.search(r"Area harvested\s*:", teil[:900], flags=re.I):
            continue
        zeilen = {}
        for z in teil.splitlines():
            for k, n in STAATEN.items():
                if re.match(rf"\s*({k}|{n})\b[^:]*:", z) and k not in zeilen:
                    zahlen = re.findall(r"(?<![\d/])\d[\d,]*\.?\d*", z.split(":", 1)[1])
                    if len(zahlen) >= 4:
                        zeilen[k] = [float(x.replace(",", "")) for x in zahlen[:4]]
            if "US" in zeilen:
                break
        if "US" in zeilen and "IA" in zeilen:
            return pd.DataFrame.from_dict(zeilen, orient="index", columns=["flaeche_vorjahr", "flaeche", "ertrag_vorjahr", "ertrag"])
    raise ValueError(f"Tabelle {frucht} nicht gefunden")


def _berichtsliste() -> list[str]:
    """Adressen aller Textberichte im USDA-Archiv. Alte Seiten ändern sich nicht, neue stehen vorn."""
    alt = cache.json_laden("acker", "usda_liste") or []
    pfad = ORDNER / "usda_liste.json"
    if alt and _frisch(pfad, 3):
        return alt
    neu: list[str] = []
    for seite in range(60):
        fund = [f for f in re.findall(r'href="([^"]+\.txt)"', _holen(f"{ESMIS}/publication/crop-production", page=seite).text)]
        if not fund and seite > 40 or (alt and set(fund) & set(alt)):
            neu += [f for f in fund if f not in alt]
            break
        neu += fund
    liste = list(dict.fromkeys(neu + alt))
    cache.json_speichern("acker", "usda_liste", liste)
    return liste


def _bericht(liste: list[str], jahr: int, monat: int) -> str | None:
    muster = rf"(crop{monat:02d}{jahr % 100:02d}(_\d)?|CropProd-{monat:02d}-\d\d-{jahr}(_revision)?)\.txt$"
    adressen = [u for u in liste if re.search(muster, u)]
    if not adressen:
        return None
    u = sorted(adressen, key=lambda x: "revision" in x)[-1]  # korrigierte Fassung bevorzugen
    datei = ORDNER / "usda" / u.split("/")[-1]
    if not datei.exists():
        datei.parent.mkdir(parents=True, exist_ok=True)
        datei.write_bytes(_holen(ESMIS + u).content)
    return datei.read_text(encoding="latin1")


def usda(frucht: str) -> pd.DataFrame:
    """Spalten: staat, jahr, ertrag (endgültig), flaeche (endgültig), prognose_august, flaeche_august, prognose_aktuell.

    Der endgültige Ertrag eines Jahres stammt aus dem August-Bericht des Folgejahres.
    """
    liste, heute = _berichtsliste(), dt.date.today()
    zeilen: dict[tuple, dict] = {}
    for jahr in range(1995, heute.year + 1):
        text = _bericht(liste, jahr, 8)
        if text is None:
            continue
        for staat, z in bericht_lesen(text, frucht).iterrows():
            zeilen.setdefault((staat, jahr - 1), {}).update(ertrag=z["ertrag_vorjahr"], flaeche=z["flaeche_vorjahr"])
            zeilen.setdefault((staat, jahr), {}).update(prognose_august=z["ertrag"], flaeche_august=z["flaeche"])
    for monat in (11, 10, 9):  # neueste Prognose des laufenden Jahres
        text = _bericht(liste, heute.year, monat)
        if text:
            for staat, z in bericht_lesen(text, frucht).iterrows():
                zeilen.setdefault((staat, heute.year), {}).update(prognose_aktuell=z["ertrag"], prognose_monat=monat)
            break
    df = pd.DataFrame([{"staat": s, "jahr": j, **w} for (s, j), w in zeilen.items()])
    return df.sort_values(["staat", "jahr"], ignore_index=True)


# ------------------------------------------------------------------ Brasilien
BRASILIEN = {"51": "MT", "41": "PR", "43": "RS", "52": "GO", "50": "MS", "31": "MG", "29": "BA", "35": "SP", "42": "SC", "17": "TO", "21": "MA"}


def ibge() -> pd.DataFrame:
    """Soja je Bundesstaat: ertrag (kg/ha) und flaeche (ha). Jahr = Erntejahr (Ernte meist Januar bis April)."""
    pfad = _pfad("ibge_soja")
    if not _frisch(pfad, 30):
        d = _holen("https://apisidra.ibge.gov.br/values/t/1612/n3/all/v/112,216/p/all/c81/2713").json()[1:]
        df = pd.DataFrame([{"staat": BRASILIEN.get(z["D1C"]), "jahr": int(z["D3C"]), "was": {"112": "ertrag", "216": "flaeche"}[z["D2C"]],
                            "wert": pd.to_numeric(z["V"], errors="coerce")} for z in d]).dropna()
        df.pivot_table(index=["staat", "jahr"], columns="was", values="wert").reset_index().to_parquet(pfad)
    return pd.read_parquet(pfad)


def fehlend(x) -> bool:
    return x is None or (isinstance(x, float) and np.isnan(x))
