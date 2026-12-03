"""Ackerbau: Daten für das Ertragsmodell und Messwerte je Anbauregion für die Karte."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from atom.analyse import ertrag
from atom.quellen import acker, geodaten


def _wetter_mittel(s: tuple) -> pd.DataFrame:
    """Mittel aus drei Punkten. Hitze wird erst danach gezählt, das dämpft Ausreißer einzelner Punkte."""
    return pd.concat([acker.wetter(*p) for p in ertrag.punkte(s)]).groupby(level=0).mean()


def markt_daten(k: str) -> tuple[pd.DataFrame, dict, dict]:
    m = ertrag.MAERKTE[k]
    ert = acker.ibge() if m["quelle"] == "ibge" else acker.usda(m["quelle"])
    ert = ert[ert["staat"].isin(m["staaten"]) & (ert["jahr"] >= 1984)].reset_index(drop=True)
    return ert, {st: acker.pflanzen(m["land"], s[0], m["maske"]) for st, s in m["staaten"].items()}, {st: _wetter_mittel(s) for st, s in m["staaten"].items()}


# ------------------------------------------------------------------ Anbauregionen für die Karte
CONFIG = Path(__file__).resolve().parent.parent / "config" / "ackerbau.yaml"
FRUCHT = {"MAIZ": "Mais", "SOYB": "Soja", "WHEA": "Weizen", "RICE": "Reis", "SUGC": "Zuckerrohr", "OILP": "Ölpalme"}
VERGLEICHSJAHRE = 20


def regionen_liste() -> list[dict]:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["regionen"]


def reihen(r: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    nummer = acker.provinz_nummer(r["land"], r["suche"]) if r.get("suche") else r["provinz"]
    return acker.pflanzen(r["land"], nummer, r["frucht"]), acker.wetter(*r["punkt"])


def _rang(wert: float, frueher: pd.Series) -> float | None:
    """Anteil der Vergleichsjahre, die schlechter waren, in Prozent. 50 = mittleres Jahr."""
    f = frueher.dropna()
    return None if pd.isna(wert) or len(f) < 12 else round(100 * float((f < wert).mean() + 0.5 * (f == wert).mean()), 0)


def messwerte(r: dict) -> dict:
    """Aktueller Pflanzenzustand, Regen und Bodenfeuchte gegen dieselbe Jahreszeit der letzten 20 Jahre."""
    p, w = reihen(r)
    letzte = p.dropna(subset=["vhi"]).iloc[-1]
    j, wo = int(letzte["jahr"]), int(letzte["woche"])
    # Mittel über 4 Wochen, damit eine wolkige Woche nicht entscheidet
    vier = p[p["woche"].between(wo - 3, wo)].groupby("jahr")["vhi"].mean()
    tag = w["regen"].dropna().index[-1]

    def fenster(jahr, spalte, art):
        ende = pd.Timestamp(jahr, tag.month, min(tag.day, 28))
        t = w.loc[ende - pd.Timedelta(days=89):ende, spalte]
        return getattr(t, art)() if t.notna().sum() > 75 else np.nan
    jahre = range(tag.year - VERGLEICHSJAHRE, tag.year)
    regen, boden = pd.Series({y: fenster(y, "regen", "sum") for y in jahre}), pd.Series({y: fenster(y, "boden", "mean") for y in jahre})
    regen_jetzt, boden_jetzt = fenster(tag.year, "regen", "sum"), fenster(tag.year, "boden", "mean")
    vergleich = vier[(vier.index >= j - VERGLEICHSJAHRE) & (vier.index < j)]
    monat = pd.Timestamp.fromisocalendar(j, min(wo, 52), 4).month
    return {"vhi": round(float(vier[j]), 0), "vhi_rang": _rang(vier[j], vergleich), "vhi_mittel": round(float(vergleich.mean()), 0), "woche": f"{j}, Woche {wo}",
            "regen": round(float(regen_jetzt), 0), "regen_prozent": round((regen_jetzt / regen.mean() - 1) * 100, 0), "regen_rang": _rang(regen_jetzt, regen),
            "boden_rang": _rang(boden_jetzt, boden), "wetter_bis": str(tag.date()), "saison": monat in r["saison"]}


def karte_bauen() -> list[str]:
    """GeoJSON für die Karte schreiben. Gibt die Namen der Regionen zurück, die gerade nicht gingen."""
    punkte, fehler = [], []
    for r in regionen_liste():
        try:
            m = messwerte(r)
        except Exception as e:
            print(f"[acker] {r['name']}: {e!r}")
            fehler.append(r["name"])
            continue
        la, lo = r["punkt"]
        punkte.append(geodaten._punkt(lo, la, {"id": r["name"], "name": f"{r['name']}, {FRUCHT[r['frucht']]}", "frucht": FRUCHT[r["frucht"]], **m,
                                               # Farbe auf der Karte: Rang um die Mitte zentriert. Außerhalb der Saison grau
                                               "farbe": None if m["vhi_rang"] is None or not m["saison"] else (m["vhi_rang"] - 50) * 0.8}))
    geodaten._schreiben("acker", punkte)
    return fehler


def saison_vergleich(r: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Letzte 12 Monate gegen den Schnitt der 20 Jahre davor: Pflanzenzustand je Woche, Regen aufsummiert."""
    p, w = reihen(r)
    p = p.dropna(subset=["vhi"]).copy()
    p["datum"] = pd.to_datetime(p["jahr"].astype(str) + "-01-01") + pd.to_timedelta((p["woche"] - 1) * 7 + 6, unit="D")
    ende = p["datum"].iloc[-1]
    jetzt = p[p["datum"] > ende - pd.Timedelta(days=364)]
    frueher = p[(p["datum"] <= ende - pd.Timedelta(days=364)) & (p["datum"] > ende - pd.Timedelta(days=364 + 365 * VERGLEICHSJAHRE))]
    mittel = frueher.groupby("woche")["vhi"].mean()
    pf = pd.DataFrame({"jetzt": jetzt["vhi"].to_numpy(), "mittel": mittel.reindex(jetzt["woche"]).to_numpy()}, index=jetzt["datum"])
    regen = w["regen"].dropna()
    tag = regen.index[-1]
    r1 = regen[regen.index > tag - pd.Timedelta(days=365)]
    f = regen[(regen.index <= tag - pd.Timedelta(days=365)) & (regen.index > tag - pd.Timedelta(days=365 * (VERGLEICHSJAHRE + 1)))]
    je_tag = f.groupby([f.index.month, f.index.day]).mean()
    m = pd.Series([je_tag.get((d.month, d.day), np.nan) for d in r1.index], index=r1.index).ffill()
    return pf, pd.DataFrame({"jetzt": r1.cumsum(), "mittel": m.cumsum()})
