"""Backtest: were the interpretation rules right in the past? Tested on US counties. No training.

  .venv/bin/python training/interpretation_check.py     writes models/interpretation.json

Measurements only go up to 2015 (building area and population, GHSL). After that, what counts is what happened to house prices from 2018 to 2025 (FHFA).
Hit = prices rose more (or less) than in the median county of the same state. Guessing scores 50%.
The limits are the same as in atom/interpretation.py. They were fixed before the evaluation and not tuned to prices.
The app applies the rules to 2010 to 2020, here it is the ten years up to 2015.
SIMPLIFICATION: the EU separates residential and non-residential using images from 2018 and calculates backwards. The past
is therefore a little too smooth. House prices stand in for rents, for which there is no county series of this length without an account.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(W))
from atom.interpretation import FAST  # noqa: E402
from atom.sources import official_stats  # noqa: E402

SINCE, UNTIL, PRICE_SINCE, PRICE_UNTIL = 2005, 2015, 2018, 2025


def rate(d, column):
    return 100 * ((d[f"{column}_{UNTIL}"] / d[f"{column}_{SINCE}"]) ** (1 / (UNTIL - SINCE)) - 1)


d = pd.read_csv(W / "data/backtest/counties.csv", dtype={"county": str, "state": str})
for j in (SINCE, UNTIL):
    d[f"residential_{j}"] = d[f"buildings_{j}"] - d[f"commercial_{j}"]
d = d[(d[f"population_{SINCE}"] >= 20000) & (d[f"commercial_{SINCE}"] > 0.3) & (d[f"residential_{SINCE}"] > 1)].copy()
d["g"], d["w"], d["e"] = rate(d, "commercial"), rate(d, "residential"), rate(d, "population")
hp = official_stats.fhfa_all()
d["price"] = d["county"].map(np.log(hp.loc[PRICE_UNTIL] / hp.loc[PRICE_SINCE])) * 100
m = official_stats.census_rents()
d["rent"] = d["county"].map(np.log(m.loc[m.index.max()] / m.loc[m.index.min()])) * 100
d = d.dropna(subset=["g", "w", "e", "price"]).replace([np.inf, -np.inf], np.nan).dropna(subset=["g", "w", "e", "price"])
for z in ("price", "rent"):
    d[f"{z}_rel"] = d[z] - d.groupby("state")[z].transform("median")

RULES = {  # name: (condition, expected direction of prices)
    "commercial_outpaces_housing": ((d["g"] >= FAST) & (d["g"] - d["w"] >= 0.5), 1),
    "population_outpaces_housing": ((d["e"] > 0) & (d["e"] - d["w"] >= 1.0), 1),
    "both_grow": ((d["g"] >= FAST) & (d["w"] >= FAST) & (d["g"] - d["w"] < 0.5), 1),
    "shrinks": (d["e"] <= -0.1, -1),
}
output = {"as_of": pd.Timestamp.now().date().isoformat(), "counties": len(d), "measured_period": f"{SINCE} to {UNTIL}", "price_period": f"{PRICE_SINCE} to {PRICE_UNTIL}", "rules": {}}
for name, (mask, direction) in RULES.items():
    r = {}
    for target in ("price", "rent"):
        t = d.loc[mask, f"{target}_rel"].dropna()
        if not len(t):
            r[target] = {"cases": 0, "hits": 0.0, "uncertainty": 1.0, "median_gap_points": 0.0}
            continue
        hits = float((np.sign(t) == direction).mean())
        r[target] = {"cases": len(t), "hits": round(hits, 3), "uncertainty": round(1.96 * np.sqrt(max(hits * (1 - hits), 1e-9) / max(len(t), 1)), 3), "median_gap_points": round(float(t.median()), 2)}
    output["rules"][name] = r
    print(name, r)
(W / "models/interpretation.json").write_text(json.dumps(output, ensure_ascii=False, indent=1))
print(d[["g", "w", "e", "price", "rent"]].describe().round(2), d[["g", "w", "e", "price_rel", "rent_rel"]].corr("spearman").round(2), sep="\n")
