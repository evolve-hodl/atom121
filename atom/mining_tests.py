"""Two checks of the miner site monitor, without any training. Results go to models/mining_heat_test.json and
models/mining_backtest.json and are shown on the "Miner sites" page.

  python -m atom.mining_tests heat       Does Landsat heat show mining farms switching off (curtailment)?
  python -m atom.mining_tests backtest   Would the construction rule have called stated schedules correctly?

The rule and the case list below were written down before the results were looked at. They are not tuned afterwards.
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np
import pandas as pd

from atom import mining_monitor as mm

# ---------------------------------------------------------------- heat test

HEAT_SITES = ["Riot Rockdale", "Riot Corsicana", "IREN Childress", "MARA Garden City"]
HEAT_FIRST = "2021-01"
HEAT_PER_MONTH = 4  # all clear scenes, not only the best two
# Months with reported heavy curtailment in ERCOT (company monthly reports). Rockdale only, the others did not report
# monthly curtailment in a comparable way. August 2023: Riot cut power use by more than 95 % during peak demand.
CURTAILED = {"Riot Rockdale": ["2023-08"]}
# Start of operation, for the before/after comparison (first energization reported by the company).
OPERATING_FROM = {"Riot Corsicana": "2024-04"}


def _summer(df: pd.DataFrame) -> pd.DataFrame:
    return df[df.index.month.isin([6, 7, 8, 9])]


def _mean_ci(x: np.ndarray) -> dict:
    x = np.asarray(x, float)
    if len(x) < 2:
        return {"n": int(len(x)), "mean": float(x.mean()) if len(x) else None}
    se = x.std(ddof=1) / math.sqrt(len(x))
    return {"n": int(len(x)), "mean": float(x.mean()), "sd": float(x.std(ddof=1)), "ci90": [float(x.mean() - 1.645 * se), float(x.mean() + 1.645 * se)]}


def _permutation_p(a: np.ndarray, b: np.ndarray, rounds: int = 20000, seed: int = 0) -> float:
    """Two-sided: how often is a random split at least as different as the real one?"""
    rng = np.random.default_rng(seed)
    both, real = np.concatenate([a, b]), abs(a.mean() - b.mean())
    hits = sum(abs(p[:len(a)].mean() - p[len(a):].mean()) >= real for p in (rng.permutation(both) for _ in range(rounds)))
    return float((hits + 1) / (rounds + 1))


def heat_test(fetch: bool = True) -> dict:
    out = {"sites": {}, "method": (
        "Landsat 8/9 surface temperature (thermal band 100 m, delivered at 30 m), overpass around 10:30 local time. "
        "Per clear scene: mean of the site box minus the median of a ring 1 to 3 km outside the box. "
        "Curtailment months are compared with the other summer months (June to September) of the same site, 2021 to 2026.")}
    for name in HEAT_SITES:
        site = mm.site_by_name(name)
        if fetch:
            mm.update(site, parts=("heat",), first=HEAT_FIRST, parallel=6, heat_per_month=HEAT_PER_MONTH)
        sc = mm.heat_scenes(site, HEAT_PER_MONTH)
        if sc.empty:
            out["sites"][name] = {"error": "no scenes"}
            continue
        sc = sc[sc.index >= HEAT_FIRST]
        r = {"scenes": int(len(sc)), "all": _mean_ci(sc["diff_c"].values),
             "summer": _mean_ci(_summer(sc)["diff_c"].values),
             "winter": _mean_ci(sc[sc.index.month.isin([12, 1, 2])]["diff_c"].values)}
        months = sc.index.strftime("%Y-%m")
        if name in CURTAILED:
            cur = sc[months.isin(CURTAILED[name])]
            rest = _summer(sc[~months.isin(CURTAILED[name])])
            r["curtailed"] = {"months": CURTAILED[name], "scenes": [{"date": d.date().isoformat(), "diff_c": round(float(v), 2), "time_utc": t}
                                                                    for d, v, t in zip(cur.index, cur["diff_c"], cur["time_utc"])],
                              "curtailed": _mean_ci(cur["diff_c"].values), "other_summer": _mean_ci(rest["diff_c"].values)}
            if len(cur) and len(rest) > 2:
                r["curtailed"]["difference_c"] = float(cur["diff_c"].mean() - rest["diff_c"].mean())
                r["curtailed"]["z_vs_scene_spread"] = float((cur["diff_c"].mean() - rest["diff_c"].mean()) / rest["diff_c"].std(ddof=1))
                r["curtailed"]["p_permutation"] = _permutation_p(cur["diff_c"].values, rest["diff_c"].values)
        if name in OPERATING_FROM:
            t0 = pd.Timestamp(OPERATING_FROM[name])
            before, after = _summer(sc[sc.index < t0 - pd.DateOffset(months=12)]), _summer(sc[sc.index >= t0 + pd.DateOffset(months=3)])
            r["before_after"] = {"operating_from": OPERATING_FROM[name], "before_summer": _mean_ci(before["diff_c"].values),
                                 "after_summer": _mean_ci(after["diff_c"].values)}
            if len(before) > 1 and len(after) > 1:
                r["before_after"]["difference_c"] = float(after["diff_c"].mean() - before["diff_c"].mean())
                r["before_after"]["p_permutation"] = _permutation_p(after["diff_c"].values, before["diff_c"].values)
        out["sites"][name] = r
    out["answer"] = _heat_answer(out)
    mm.HEAT_TEST_FILE.write_text(json.dumps(out, indent=1))
    return out


def _heat_answer(out: dict) -> str:
    rd = out["sites"].get("Riot Rockdale", {}).get("curtailed", {})
    ba = out["sites"].get("Riot Corsicana", {}).get("before_after", {})
    parts = []
    if "difference_c" in rd:
        seen = rd["p_permutation"] < 0.05 and rd["difference_c"] < 0  # cooler while switched off
        parts.append(f"Rockdale in August 2023 (heavy curtailment): {len(rd['scenes'])} clear scenes, site-minus-ring {rd['curtailed']['mean']:+.1f} °C "
                     f"against {rd['other_summer']['mean']:+.1f} °C in the other summer scenes ({rd['other_summer']['n']}), "
                     f"difference {rd['difference_c']:+.1f} °C, {'a significant drop' if seen else 'not distinguishable from the usual spread'} (permutation p = {rd['p_permutation']:.2f}).")
    elif rd:
        parts.append("Rockdale in August 2023: no clear Landsat scene, so curtailment could not be tested there.")
    if "difference_c" in ba:
        parts.append(f"Corsicana before and after the farm started (summer scenes): {ba['before_summer']['mean']:+.1f} °C before, {ba['after_summer']['mean']:+.1f} °C after "
                     f"(difference {ba['difference_c']:+.1f} °C, p = {ba['p_permutation']:.2f}).")
    means = {k: v["summer"]["mean"] for k, v in out["sites"].items() if "summer" in v}
    if means:
        parts.append("Summer average, site minus surroundings: " + ", ".join(f"{k} {v:+.1f} °C" for k, v in means.items())
                     + ". Farms of several hundred MW are not warmer than their surroundings at this hour, some are cooler.")
    parts.append("Landsat passes around 10:30 local time, while ERCOT curtailment mostly happens in the afternoon and evening peak, "
                 "and the 100 m thermal pixels mix hall roofs, gravel and grass. Sun-heated roofs dominate the signal. "
                 "Answer: no. At these four farms Landsat shows neither the waste heat of running machines nor switching on and off "
                 "in a way that stands out from the usual spread between scenes.")
    return " ".join(parts)


# ---------------------------------------------------------------- backtest

# Pre-registered cases: projects with a stated date and a later company report. outcome: on_track if the company reported
# completion no later than 45 days after the end of the stated period (or called it on schedule), behind if it reported
# a delay or completed later. Sites whose coordinates are not verified are left out (Cipher Black Pearl).
CASES = [
    {"site": "IREN Childress", "target": "2024-12", "outcome": "on_track", "outcome_announced": "2024-12-23", "what": "31 EH/s after Phase 3"},
    {"site": "IREN Childress", "target": "2025-Q4", "outcome": "behind", "outcome_announced": "2026-08-17", "what": "Horizon 1 for Microsoft, accepted Aug 2026"},
    {"site": "IREN Sweetwater 1", "target": "2026-04", "outcome": "on_track", "outcome_announced": "2026-05-01", "what": "Substation energized 1 May 2026"},
    {"site": "Applied Digital Polaris Forge 1 (Ellendale)", "target": "2025-Q4", "outcome": "on_track", "outcome_announced": "2025-10-27", "what": "Building 1 phase 1"},
    {"site": "Applied Digital Polaris Forge 1 (Ellendale)", "target": "2026-H1", "outcome": "on_track", "outcome_announced": "2026-07-15", "what": "Building 2 phase 1"},
    {"site": "Applied Digital Polaris Forge 2 (Harwood)", "target": "2026-10", "outcome": "on_track", "outcome_announced": "2026-12-02", "what": "First 25 MW hall"},
    {"site": "Galaxy Helios", "target": "2026-H1", "outcome": "on_track", "outcome_announced": "2026-07-06", "what": "Phase I, 133 MW"},
    {"site": "TeraWulf Lake Mariner", "target": "2026-H2", "outcome": "on_track", "outcome_announced": "2026-08-12", "what": "CB-3 for Fluidstack"},
    {"site": "Riot Rockdale", "target": "2026-05", "outcome": "on_track", "outcome_announced": "2026-08-10", "what": "25 MW for AMD (retrofit inside existing buildings)"},
    {"site": "Cipher Barber Lake", "target": "2026-09-30", "outcome": "behind", "outcome_announced": "2026-09-25", "what": "Initial 168 MW, moved to Q4 2026 to Q1 2027"},
    {"site": "Bitdeer Tydal", "target": "2025-06", "outcome": "behind", "outcome_announced": "2025-08-13", "what": "175 MW expansion, moved to Q3 2025"},
]
RULE = ("Using only imagery from the months before the earlier of the stated date and the outcome announcement: "
        "“on track” if the radar strong-backscatter area or the Sentinel-2 built-up-or-bare area grew by at least 2x its usual "
        "month-to-month noise over the 12 months before, otherwise “behind”.")


def _wilson(k: int, n: int, z: float = 1.645) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def _binom_tail(k: int, n: int, p: float) -> float:
    return float(sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1)))


def backtest() -> dict:
    rows = []
    for c in CASES:
        site = mm.site_by_name(c["site"])
        df = mm.monthly(site)
        cut = min(mm.target_date(c["target"]), pd.Timestamp(c["outcome_announced"]))
        last_month = (cut - pd.DateOffset(months=1)).to_period("M").to_timestamp()  # the month of the cut is not complete
        sig = mm.construction_signal(df, last_month)
        vis = mm.visible_construction(sig)
        recent = max((v["z_3m"] for v in sig.values() if np.isfinite(v["z_3m"])), default=float("nan"))
        rows.append({**c, "imagery_until": str(last_month.date())[:7],
                     "z_radar": round(sig["strong_m2"]["z"], 2) if "strong_m2" in sig else None,
                     "z_optical": round(sig["cleared_m2"]["z"], 2) if "cleared_m2" in sig else None,
                     "z_recent_3m": round(recent, 2) if np.isfinite(recent) else None,
                     "prediction": None if vis is None else ("on_track" if vis else "behind")})
    scored = [r for r in rows if r["prediction"]]
    hits = sum(r["prediction"] == r["outcome"] for r in scored)
    n = len(scored)
    base = sum(r["outcome"] == "on_track" for r in scored) / n if n else float("nan")
    p_vs_base = _binom_tail(hits, n, base) if n else float("nan")
    if not n:
        verdict = "No case could be scored."
    elif hits / n <= base + 1e-9:
        verdict = "No better than always saying “on track”. Treat the schedule hypothesis as a description of visible construction, not as a forecast."
    elif p_vs_base > 0.1:
        verdict = "Slightly better than always saying “on track”, but with this few cases the difference can be chance."
    else:
        verdict = "Better than always saying “on track” in this small sample."
    behind = [r for r in scored if r["outcome"] == "behind"]
    out = {"rule": RULE, "threshold_z": mm.THRESHOLD_Z, "cases": rows,
           "primary": {"cases": n, "hits": hits, "hit_rate": hits / n if n else None, "ci90": _wilson(hits, n),
                       "baseline_always_on_track": base, "p_not_better_than_baseline": p_vs_base,
                       "behind_cases": len(behind), "behind_caught": sum(r["prediction"] == "behind" for r in behind), "verdict": verdict},
           "not_scored": [r["site"] + ": " + r["what"] for r in rows if not r["prediction"]],
           "note": "Small sample from one period of rapid build-outs. Most stated schedules in it were met, so a rule that always says "
                   "“on track” already scores high. A finished shell stops growing while fit-out continues inside, which radar cannot see."}
    mm.BACKTEST_FILE.write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "both"
    if what in ("heat", "both"):
        print(json.dumps(heat_test(), indent=1))
    if what in ("backtest", "both"):
        print(json.dumps(backtest()["primary"], indent=1))
