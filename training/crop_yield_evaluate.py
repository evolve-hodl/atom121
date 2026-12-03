"""Backtest the yield model and write the result to models/crop_yield.json.

Comparison for every year from 2006: simple trend, our model, and for the US the USDA August forecast.
USDA surveys thousands of farmers for it. It is the benchmark, not the opponent.
"""
import datetime as dt
import json
import sys
from pathlib import Path

W = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(W))
from atom.analysis import crop_yield  # noqa: E402
from atom import crop_pipeline  # noqa: E402

if __name__ == "__main__":
    output = {}
    for k, m in crop_yield.MARKETS.items():
        ert, pf, we = crop_pipeline.market_data(k)
        last = int(ert.dropna(subset=["crop_yield"])["year"].max())
        output[k] = {"cutoffs": {}}
        for name, until in m["cutoffs"].items():
            x = crop_yield.features_of(m, pf, we, list(range(1984, last + 1)), until)
            country, state = crop_yield.backtest(ert, x, last)
            e = {s: crop_yield.failed(country, s) for s in ("trend", "model", "usda") if s in country and country[s].notna().any()}
            es = {s: crop_yield.failed(state, s) for s in ("trend", "model", "usda") if s in state and state[s].notna().any()}
            output[k]["cutoffs"][name] = {"country": e, "states": es, "years": country.round(2).where(country.notna(), None).to_dict("records")}
            print(m["name"], name, country["year"].min(), "until", country["year"].max())
            for s in e:
                print(f"   {s:7s} country: {e[s]}   states: {es[s]}")
    (W / "models/crop_yield.json").write_text(json.dumps({"as_of": str(dt.date.today()), "markets": output}, ensure_ascii=False, indent=1, default=float))
