"""Site search, step 3: writes static/locate/ from the layers of step 2.

    python worldwide/locate/3_export.py <folder with the layers>

criteria.json   what every criterion means, its curve from value to points, profiles, countries, towns
squares.bin.gz  one byte per square and criterion (column after column), for all settled squares of 0.1 degree
"""
import csv
import gzip
import json
import sys
from pathlib import Path

import geonamescache
import numpy as np
from scipy.spatial import cKDTree

D, OUT = Path(sys.argv[1]), Path(__file__).resolve().parents[2] / "static" / "locate"
SETTLED = .005  # share of built-up land from which on a square counts as settled
CRITERIA = json.loads((Path(__file__).parent / "criteria.json").read_text())

z = np.load(D / "cells_0.1deg.npz")
keep = (z["built"].mean(1) / np.maximum(z["land"], 1e-6) > SETTLED) & (z["land"] > 10)
row, col, region, area = (z[k][keep] for k in ("row", "col", "region_id", "area_id"))
lat, lon = 90 - (row + .5) / 10, (col + .5) / 10 - 180

# ---------------------------------------------------------------- countries
iso = {r["area_id"]: r["iso3"] for r in csv.DictReader(open(D / "country_year.csv"))}
latest = {}
for key in ("NY.GDP.PCAP.CD", "NY.GDP.PCAP.PP.CD", "GOV_WGI_RL.EST"):
    for r in sorted(json.load(open(D / f"wb_{key}.json"))[1], key=lambda r: r["date"]):
        if r["value"] is not None:
            latest.setdefault(key, {}).setdefault(r["countryiso3code"], {})[r["date"]] = r["value"]
countries = sorted(set(area.tolist()))
own = {"income": [], "price": [], "law": []}
for a in countries:
    c = iso.get(a) or a
    now, ppp, law = (latest[k].get(c, {}) for k in ("NY.GDP.PCAP.CD", "NY.GDP.PCAP.PP.CD", "GOV_WGI_RL.EST"))
    year = max(set(now) & set(ppp), default=None)
    own["price"].append(round(100 * now[year] / ppp[year], 1) if year else None)
    own["income"].append(round(ppp[max(ppp)], -2) if ppp else None)
    own["law"].append(round(law[max(law)], 2) if law else None)

# ---------------------------------------------------------------- towns: the largest within 20 km, otherwise the nearest
towns = [c for c in geonamescache.GeonamesCache(min_city_population=15000).get_cities().values()]
xyz = lambda la, lo: np.stack([np.cos(np.radians(la)) * np.cos(np.radians(lo)), np.cos(np.radians(la)) * np.sin(np.radians(lo)), np.sin(np.radians(la))], -1) * 6371
tree = cKDTree(xyz(np.array([t["latitude"] for t in towns]), np.array([t["longitude"] for t in towns])))
here = xyz(lat, lon)
nearest, size = tree.query(here)[1], np.array([t["population"] for t in towns])
close = tree.query_ball_point(here, 20)
town = np.array([max(c, key=lambda i: size[i]) if c else n for c, n in zip(close, nearest)])
used, town = np.unique(town, return_inverse=True)
assert len(used) < 65536

# ---------------------------------------------------------------- one byte per value
columns = [row.astype("<u2"), col.astype("<u2"), region.astype("<u2"), town.astype("<u2"), np.searchsorted(countries, area).astype("u1")]
assert len(countries) < 256
for c in CRITERIA["criteria"]:
    if c["id"] in own:
        c["countries"] = own[c["id"]]
        continue
    v = np.load(D / f"layer_{c['id']}.npy")[row, col].astype(float)
    known = np.isfinite(v)
    steps = np.unique(np.concatenate([np.quantile(v[known], np.linspace(0, 1, 240)), [x for x in c.get("limits", []) if v[known].min() <= x <= v[known].max()]]))
    # Three significant digits are more than the sources can carry
    steps = np.unique([float(f"{x:.3g}") for x in steps])[:255]
    code = np.full(len(v), 255, "u1")
    code[known] = np.abs(np.searchsorted((steps[1:] + steps[:-1]) / 2, v[known]))
    c["values"], c["known"] = steps.tolist(), round(float(known.mean()), 3)
    columns.append(code)

OUT.mkdir(exist_ok=True)
CRITERIA.update(squares=int(keep.sum()), country_ids=countries,
                towns=[[towns[i]["name"], round(towns[i]["latitude"], 2), round(towns[i]["longitude"], 2)] for i in used])
(OUT / "criteria.json").write_text(json.dumps(CRITERIA, ensure_ascii=False, separators=(",", ":")))
raw = b"".join(c.tobytes() for c in columns)
(OUT / "squares.bin.gz").write_bytes(gzip.compress(raw, 9, mtime=0))
print(keep.sum(), "squares,", len(countries), "countries,", len(raw) >> 10, "kB raw,", (OUT / "squares.bin.gz").stat().st_size >> 10, "kB")
