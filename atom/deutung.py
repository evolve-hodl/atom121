"""Deutung: aus Messwerten Hypothesen ableiten. Feste, nachlesbare Regeln, kein Sprachmodell.

Jede Hypothese nennt ihre Belege mit Zeitraum und Quelle, was dagegen spricht und wie sicher sie ist.
Sicherheit: "niedrig", solange die Regel nicht rückwirkend geprüft ist oder kaum besser als Raten war.
Höchstens "mittel", mehr geben Satellitenbilder für solche Schlüsse nicht her.
Nie Kauf- oder Verkaufshinweise, nie Kursziele. Geprüft wird in training/deutung_pruefen.py, Ergebnis in modelle/deutung.json.
"""
from __future__ import annotations

import pandas as pd

from atom import modell
from atom.entwicklung import trend

SCHNELL = 1.0   # Prozent pro Jahr: ab hier gilt Gebäudefläche als wachsend
KAUM = 0.5      # darunter als kaum verändert
LICHT = 2.0     # Prozent pro Jahr beim Nachtlicht
MITTEL_AB = 0.60  # so oft muss eine Regel im Rückblick gestimmt haben, damit die Sicherheit "mittel" ist


def rate(s: pd.Series, von: int, bis: int) -> float | None:
    """Wachstum in Prozent pro Jahr zwischen zwei Jahren."""
    if s is None or von not in s.index or bis not in s.index or s[von] <= 0 or s[bis] <= 0:
        return None
    return 100 * ((s[bis] / s[von]) ** (1 / (bis - von)) - 1)


def messwerte(b: dict) -> dict[str, dict]:
    """Alle Reihen auf einen Nenner: {Schlüssel: {name, prozent (pro Jahr), zeit, quelle, deutlich}}."""
    aus = {}

    def dazu(k, name, prozent, zeit, quelle, deutlich=True, **mehr):
        if prozent is not None and pd.notna(prozent):
            aus[k] = {"name": name, "prozent": float(prozent), "zeit": zeit, "quelle": quelle, "deutlich": bool(deutlich), **mehr}

    f = b.get("flaechen")
    if f is not None and len(f):
        km2 = (2 * b["ort"]["umkreis_km"]) ** 2
        for k, name in (("bebaut", "Bebaute Fläche"), ("offen", "Offener Boden (Baustelle, Abbau, Lager, Wüste)")):
            t = trend(f[k], mindestens=0.005 * km2)
            if t:
                dazu(k, name, t["pro_jahr_prozent"], f"{t['von_jahr']} bis {t['bis_jahr']}", "eigenes Modell auf Sentinel-2", t["deutlich"], km2=t["aenderung"])
    g = b.get("gebaeude")
    if g is not None and len(g):
        for k, name in (("wohnen_km2", "Wohngebäude"), ("gewerbe_km2", "Gewerbe und Industrie, Gebäude"), ("einwohner", "Einwohner im Ausschnitt")):
            dazu(k.removesuffix("_km2"), name, rate(g[k], 2010, 2020), "2010 bis 2020", "EU (GHSL)", k != "gewerbe_km2" or g[k].iloc[-1] >= 0.1)
    if b.get("nachtlicht") is not None:
        t = trend(b["nachtlicht"])
        if t:
            dazu("licht", "Nachtlicht", t["pro_jahr_prozent"], f"{t['von_jahr']} bis {t['bis_jahr']}", "Satellit VIIRS", t["deutlich"])
    r = b.get("radar")
    if r is not None and len(r):
        t = trend(r["stark_km2"], mindestens=0.002 * (2 * b["ort"]["umkreis_km"]) ** 2)
        if t:
            dazu("radar", "Starke Radar-Rückstreuung (Gebäude, Metall)", t["pro_jahr_prozent"], f"{t['von_jahr']} bis {t['bis_jahr']}", "Satellit Sentinel-1", t["deutlich"])
    for k, a in (b.get("amtlich") or {}).items():
        s = a["reihe"]
        ende = int(s.index.max())
        start = max(int(s.index.min()), ende - 10)
        start = next((j for j in range(start, ende) if j in s.index), None)
        if start:
            # Ein Anteil in Prozent wächst nicht in Prozent pro Jahr, deshalb Punkte pro Jahr
            p = (s[ende] - s[start]) / (ende - start) if a["einheit"] == " %" else rate(s, start, ende)
            dazu(k, f"{a['name']} ({a['gebiet']})", p, f"{start} bis {ende}", a["quelle"], punkte=a["einheit"] == " %")
    return aus


def _geprueft(regel: str) -> dict | None:
    """Trefferquoten aus dem Rückblick: {"preis": {...}, "miete": {...}}"""
    return (modell.guete().get("deutung") or {}).get("regeln", {}).get(regel)


def urteil(r: dict) -> str:
    """Was der Rückblick über eine Trefferquote sagt. Raten ergibt 50 %."""
    if r["faelle"] < 100:
        return "zu wenige Fälle"
    if r["treffer"] - r["unsicherheit"] > 0.5:
        return "etwas besser als Raten" if r["treffer"] < MITTEL_AB else "besser als Raten"
    return "eher falsch" if r["treffer"] + r["unsicherheit"] < 0.5 else "nicht besser als Raten"


def hypothesen(m: dict[str, dict]) -> list[dict]:
    """[{titel, text, belege, dagegen, sicherheit, rueckblick, regel}], stärkste zuerst."""
    p = lambda k: m[k]["prozent"] if k in m else None
    ja = lambda k, grenze: k in m and m[k]["deutlich"] and m[k]["prozent"] >= grenze
    runter = lambda k, grenze=0.0: k in m and m[k]["deutlich"] and m[k]["prozent"] <= grenze
    aus = []

    def dazu(regel, titel, text, belege, dagegen=()):
        r = _geprueft(regel)
        # Entscheidend sind die Hauspreise, so vor der Auswertung festgelegt. Widersprechen die Mieten, bleibt es bei niedrig.
        gut = bool(r and urteil(r["preis"]) == "besser als Raten" and urteil(r["miete"]) != "eher falsch")
        gegen = [k for k in dagegen if k in m]
        aus.append({"regel": regel, "titel": titel, "text": text, "belege": [m[k] for k in belege if k in m], "dagegen": [m[k] for k in gegen],
                    "sicherheit": "mittel" if gut and not gegen else "niedrig", "rueckblick": r})

    miete = [k for k in ("mieten_region", "mieten_land") if k in m][:1]
    if ja("gewerbe", SCHNELL) and p("wohnen") is not None and p("gewerbe") - p("wohnen") >= 0.5:
        zusatz = "kaum neuer Wohnraum dazu" if p("wohnen") < KAUM else "Wohnraum langsamer"
        dazu("gewerbe_vor_wohnen", "Wohnraum könnte knapper werden",
             f"Von 2010 bis 2020 wuchsen Gewerbe und Industrie, {zusatz}. Kommen Arbeitsplätze ohne passenden Wohnraum, könnten Mieten und Hauspreise in der Umgebung stärker steigen als anderswo.",
             ["gewerbe", "wohnen", "bebaut", "radar", "jobs_region", "industrie_region", *miete],
             [k for k in ("jobs_region", "einwohner_region", "einwohner") if runter(k)])
    if p("einwohner") is not None and p("wohnen") is not None and p("einwohner") > 0 and p("einwohner") - p("wohnen") >= 1.0:
        dazu("einwohner_vor_wohnen", "Es wird enger",
             "Von 2010 bis 2020 wuchs die Einwohnerzahl schneller als die Fläche der Wohngebäude. Entweder wird höher gebaut oder pro Person bleibt weniger Platz. Im zweiten Fall könnten Mieten steigen.",
             ["einwohner", "wohnen", *miete], [k for k in ("einwohner_region",) if runter(k)])
    if ja("gewerbe", SCHNELL) and ja("wohnen", SCHNELL) and p("gewerbe") - p("wohnen") < 0.5:
        dazu("beides_waechst", "Wohnen und Gewerbe hielten Schritt", "Von 2010 bis 2020 wuchsen Wohnen und Gewerbe etwa gleich schnell. Ein Engpass bei Wohnraum ist aus den Bildern nicht zu erkennen. Ob das nach 2020 noch gilt, zeigen diese Daten nicht.", ["gewerbe", "wohnen", "einwohner", "bebaut"],
             [k for k in ("einwohner_region", "jobs_region") if runter(k)])
    if ja("bebaut", SCHNELL) and ja("licht", LICHT):
        dazu("ausbau_mit_licht", "Der Ausbau wird genutzt", "Seit 2017 wurde mehr bebaut und der Ort ist nachts heller. Das passt zu neuen Gebäuden, die in Betrieb sind.", ["bebaut", "radar", "licht", "industrie_region"],
             [k for k in ("industrie_region", "jobs_region") if runter(k)])
    if ja("bebaut", 2 * SCHNELL) and "licht" in m and m["licht"]["prozent"] < 0.5:
        dazu("ausbau_ohne_licht", "Gebaut, aber noch wenig Betrieb", "Es wurde deutlich mehr bebaut, ohne dass es nachts heller wurde. Mögliche Gründe: noch im Bau, Leerstand, Lager mit wenig Licht oder Umstellung auf LED.", ["bebaut", "licht"],
             [k for k in ("industrie_region", "jobs_region") if ja(k, 1.0)])
    if ja("offen", 2 * SCHNELL):
        dazu("boden_waechst", "Mehr offene Fläche: Abbau, Lager oder Baustellen", "Offener Boden nimmt zu. Je nach Ort sind das Baustellen, aus denen in den nächsten Jahren Gebäude werden, oder wachsende Abbau- und Lagerflächen. Trockene Jahre sehen ähnlich aus.", ["offen", "bebaut"])
    if runter("einwohner", -0.1) or runter("einwohner_region", -0.1) or runter("jobs_region", -0.2):
        dazu("schrumpft", "Die Nachfrage könnte nachlassen", "Einwohner oder Arbeitsplätze gehen zurück. Hält das an, steigen Mieten und Hauspreise dort eher langsamer als in der Umgebung.", ["einwohner", "einwohner_region", "jobs_region", *miete],
             [k for k in ("bebaut", "licht") if ja(k, LICHT)])
    return sorted(aus, key=lambda h: (h["sicherheit"] != "mittel", h["rueckblick"] is None, len(h["dagegen"])))
