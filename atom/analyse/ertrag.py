"""Ertragsmodell: aus Pflanzenzustand, Regen, Hitze und Bodenfeuchte den Hektarertrag schätzen.

Aufbau
  1. Jeder Staat hat einen Ertragstrend (bessere Sorten, Technik). Das Modell schätzt nur die ABWEICHUNG davon in Prozent.
  2. Merkmale sind Abweichungen vom Üblichen desselben Staats: Pflanzenzustand je Abschnitt der Saison, Regen, Hitzetage, Bodenfeuchte.
  3. Zwei einfache Verfahren werden gemittelt: Ridge-Regression und Gradient Boosting. Einstellungen sind vorab festgelegt, nicht am Test gewählt.
Prüfung
  Für jedes Testjahr wird nur mit früheren Jahren gelernt, auch Trend und Durchschnittswerte. Stichtag ist derselbe wie bei der USDA-Prognose.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Staat: (NOAA-Nummer, Breite, Länge des Anbauschwerpunkts). Koordinaten sind Richtwerte von Claude.
MAERKTE = {
    "mais_usa": {
        "name": "Mais USA", "land": "USA", "maske": "MAIZ", "quelle": "mais", "einheit": "bu/acre", "basis": 30.0,
        "staaten": {"IA": (16, 42.0, -93.5), "IL": (14, 40.2, -89.2), "NE": (28, 41.1, -97.9), "MN": (24, 44.4, -95.0), "IN": (15, 40.4, -86.3), "OH": (36, 40.6, -83.6),
                    "SD": (42, 44.2, -97.5), "WI": (50, 43.3, -89.6), "MO": (26, 39.3, -93.0), "KS": (17, 38.9, -97.5), "MI": (23, 42.9, -84.6), "ND": (35, 46.9, -97.8), "KY": (18, 37.4, -87.6)},
        # Name: (erster Monat/Tag, letzter Monat/Tag) bis zum jeweiligen Stichtag
        "abschnitte": {"mai": ((5, 1), (5, 31)), "juni": ((6, 1), (6, 30)), "juli": ((7, 1), (7, 31)), "august": ((8, 1), (8, 31))},
        "stichtage": {"1. August": (8, 1), "1. September": (9, 1)},
    },
    "soja_usa": {
        "name": "Soja USA", "land": "USA", "maske": "SOYB", "quelle": "soja", "einheit": "bu/acre", "basis": 30.0,
        "staaten": {"IL": (14, 40.2, -89.2), "IA": (16, 42.0, -93.5), "MN": (24, 44.4, -95.0), "IN": (15, 40.4, -86.3), "NE": (28, 41.1, -97.9), "OH": (36, 40.6, -83.6),
                    "MO": (26, 39.3, -93.0), "SD": (42, 44.2, -97.5), "ND": (35, 46.9, -97.8), "AR": (4, 35.0, -91.2), "KS": (17, 38.9, -97.5), "MI": (23, 42.9, -84.6), "WI": (50, 43.3, -89.6), "MS": (25, 33.6, -90.6)},
        "abschnitte": {"mai": ((5, 1), (5, 31)), "juni": ((6, 1), (6, 30)), "juli": ((7, 1), (7, 31)), "august": ((8, 1), (8, 31))},
        "stichtage": {"1. August": (8, 1), "1. September": (9, 1)},
    },
    "soja_brasilien": {
        "name": "Soja Brasilien", "land": "BRA", "maske": "SOYB", "quelle": "ibge", "einheit": "kg/ha", "basis": 34.0,
        "staaten": {"MT": (11, -12.8, -55.8), "PR": (16, -24.4, -52.6), "RS": (21, -28.4, -53.4), "GO": (9, -17.6, -51.2), "MS": (12, -22.2, -54.6), "MG": (13, -18.9, -47.6), "BA": (5, -12.3, -45.6),
                    "SP": (25, -22.3, -49.6), "SC": (24, -26.9, -51.8), "TO": (27, -10.6, -48.2), "MA": (10, -8.0, -45.9)},
        # Erntejahr: November und Dezember liegen im Vorjahr
        "abschnitte": {"november": ((-11, 1), (-11, 30)), "dezember": ((-12, 1), (-12, 31)), "januar": ((1, 1), (1, 31)), "februar": ((2, 1), (2, 28))},
        "stichtage": {"1. Februar": (2, 1), "1. März": (3, 1)},
    },
}
MIN_JAHRE = 12      # so viele Jahre braucht das Modell mindestens zum Lernen
TREND_JAHRE = 20    # so weit zurück reicht der Ertragstrend
ERSTES_TESTJAHR = 2006


def punkte(s: tuple) -> list[tuple[float, float]]:
    """Drei Wetterpunkte je Staat statt einem, damit nicht ein einzelnes Gewitter entscheidet."""
    _, la, lo = s
    return [(la, lo), (round(la + 0.6, 2), round(lo + 0.9, 2)), (round(la - 0.6, 2), round(lo - 0.9, 2))]


def _tag(jahr: int, md: tuple[int, int]) -> pd.Timestamp:
    m, t = md
    return pd.Timestamp(jahr - 1, -m, t) if m < 0 else pd.Timestamp(jahr, m, t)


def merkmale(markt: dict, pflanzen: dict[str, pd.DataFrame], wetter: dict[str, pd.DataFrame], jahre: list[int], bis: tuple[int, int]) -> pd.DataFrame:
    """Eine Zeile je Staat und Jahr. Es zählen nur Abschnitte, die am Stichtag `bis` abgeschlossen sind."""
    zeilen = []
    for st in markt["staaten"]:
        p, w = pflanzen[st].copy(), wetter[st]
        p["datum"] = pd.to_datetime(p["jahr"].astype(str) + "-01-01") + pd.to_timedelta((p["woche"] - 1) * 7 + 6, unit="D")
        p = p.set_index("datum")
        for j in jahre:
            z = {"staat": st, "jahr": j}
            for name, (a, b) in markt["abschnitte"].items():
                von, ende = _tag(j, a), _tag(j, b)
                if ende >= _tag(j, bis):
                    continue
                q, r = p[von:ende], w[von:ende]
                z[f"vci_{name}"], z[f"tci_{name}"] = q["vci"].mean(), q["tci"].mean()
                voll = r["tmax"].notna().sum() >= 20
                z[f"regen_{name}"] = r["regen"].sum() if voll else np.nan
                z[f"hitze_{name}"] = (r["tmax"] - markt["basis"]).clip(lower=0).sum() if voll else np.nan
                z[f"boden_{name}"] = r["boden"].mean() if voll else np.nan
            zeilen.append(z)
    return pd.DataFrame(zeilen)


def _trend(jahre: np.ndarray, werte: np.ndarray, ziel: int) -> float:
    """Gerade durch die letzten 20 Jahre. Robust gegen Dürrejahre: ein zweiter Durchgang ohne die stärksten Ausreißer."""
    j, w = jahre[-TREND_JAHRE:].astype(float), werte[-TREND_JAHRE:]
    k = np.polyfit(j, w, 1)
    rest = w - np.polyval(k, j)
    ok = np.abs(rest) <= 2 * np.std(rest) + 1e-9
    return float(np.polyval(np.polyfit(j[ok], w[ok], 1), ziel))


def _modelle():
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    return [Ridge(alpha=60.0), HistGradientBoostingRegressor(max_iter=120, learning_rate=0.04, max_leaf_nodes=6, min_samples_leaf=25, l2_regularization=5.0, random_state=0)]


def schaetzen(ertraege: pd.DataFrame, x: pd.DataFrame, jahr: int) -> pd.DataFrame | None:
    """Schätzung für ein Jahr, gelernt nur aus früheren Jahren. Spalten: staat, trend, modell, einzelne Verfahren."""
    frueher = ertraege[(ertraege["jahr"] < jahr) & ertraege["ertrag"].notna()]
    if frueher["jahr"].nunique() < MIN_JAHRE:
        return None
    spalten = [c for c in x.columns if c not in ("staat", "jahr")]
    teile, ziel = [], []
    for st, g in frueher.groupby("staat"):
        g = g.sort_values("jahr")
        j, w = g["jahr"].to_numpy(), g["ertrag"].to_numpy()
        xs = x[(x["staat"] == st)].set_index("jahr")[spalten]
        if jahr not in xs.index or len(j) < MIN_JAHRE:
            continue
        # Trend je Trainingsjahr aus der Geraden über alle früheren Jahre, für das Zieljahr fortgeschrieben
        k = np.polyfit(j.astype(float), w, 2 if len(j) > 18 else 1)
        mitte, streu = xs.loc[xs.index < jahr].mean(), xs.loc[xs.index < jahr].std().replace(0, 1)
        n = (xs - mitte) / streu
        t = n.reindex(j).assign(y=100 * (w / np.polyval(k, j.astype(float)) - 1), staat=st, jahr=j)
        teile.append(t)
        ziel.append(n.loc[[jahr]].assign(staat=st, trend=_trend(j, w, jahr)))
    if not ziel:
        return None
    t, z = pd.concat(teile).dropna(subset=["y"]), pd.concat(ziel)
    X, y, Z = t[spalten].fillna(0).clip(-3, 3), t["y"].clip(-45, 35), z[spalten].fillna(0).clip(-3, 3)
    v = [m.fit(X, y).predict(Z) for m in _modelle()]
    aus = z[["staat", "trend"]].reset_index(drop=True)
    aus["ridge"], aus["boosting"] = v
    aus["abweichung"] = np.mean(v, 0)
    aus["modell"] = aus["trend"] * (1 + aus["abweichung"] / 100)
    return aus


def land_gesamt(st: pd.DataFrame, flaechen: pd.Series, spalte: str) -> float:
    """Flächengewichteter Schnitt. Gewicht ist die Erntefläche des Vorjahrs, die am Stichtag schon bekannt ist."""
    g = flaechen.reindex(st["staat"]).to_numpy(float)
    ok = ~np.isnan(g)
    return float(np.average(st[spalte].to_numpy()[ok], weights=g[ok]))


def rueckblick(ertraege: pd.DataFrame, x: pd.DataFrame, bis_jahr: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Jedes Jahr so schätzen, als wäre es damals gewesen. Ergebnis: Landeswerte und Werte je Staat."""
    zeilen, je_staat = [], []
    for j in range(ERSTES_TESTJAHR, bis_jahr + 1):
        s = schaetzen(ertraege, x, j)
        if s is None:
            continue
        vorjahr = ertraege[ertraege["jahr"] == j - 1].set_index("staat")["flaeche"]
        echt = ertraege[ertraege["jahr"] == j].set_index("staat")
        s["echt"] = echt["ertrag"].reindex(s["staat"]).to_numpy()
        z = {"jahr": j, **{k: land_gesamt(s, vorjahr, k) for k in ("trend", "modell")}}
        if s["echt"].notna().all():
            z["echt"] = land_gesamt(s, echt["flaeche"], "echt")
        if "prognose_august" in echt and echt["prognose_august"].reindex(s["staat"]).notna().all():
            s["usda"] = echt["prognose_august"].reindex(s["staat"]).to_numpy()
            z["usda"] = land_gesamt(s, echt["flaeche_august"], "usda")
        zeilen.append(z)
        je_staat.append(s.assign(jahr=j))
    return pd.DataFrame(zeilen), pd.concat(je_staat, ignore_index=True)


def fehler(df: pd.DataFrame, spalte: str) -> dict:
    """Mittlerer Fehler in Prozent und wie oft die Richtung (über oder unter Trend) stimmte."""
    d = df.dropna(subset=["echt", spalte])
    r = {"mittlerer_fehler": float((d[spalte] / d["echt"] - 1).abs().mean() * 100), "jahre": len(d)}
    if spalte != "trend":
        r["richtung"] = float((np.sign(d[spalte] - d["trend"]) == np.sign(d["echt"] - d["trend"])).mean() * 100)
    return r
