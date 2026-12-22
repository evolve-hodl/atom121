"""Checks that findings only state what was measured.   python -m pytest tests"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from atom import development, findings, mining_monitor as mm  # noqa: E402


def campus(monkeypatch, radar, optical):
    index = pd.date_range("2023-01-01", periods=47, freq="MS")
    df = pd.DataFrame({"strong_m2": radar, "cleared_m2": optical}, index=index, dtype=float)
    monkeypatch.setattr(mm, "monthly", lambda site: df)
    site = {"name": "Test", "lat": 33.0, "lon": -97.0, "radius_km": 1.0, "operator": "Test", "use": "bitcoin", "verified": True,
            "milestones": [{"date": "2026-10", "announced": "2025-10-01", "kind": "announced_target", "event": "first phase", "source_url": ""}]}
    return findings._campus(site, pd.Timestamp("2026-12-22"))


def test_campus_without_images_is_not_reported_as_quiet(monkeypatch):
    f = campus(monkeypatch, np.nan, np.nan)
    assert f["direction"] == "unclear" and not f["readings"] and "No visible construction" not in f["headline"]


def test_campus_states_the_month_of_its_last_measurement(monkeypatch):
    noise = 50_000 + 2_000 * np.random.default_rng(0).standard_normal(47)
    late = np.where(np.arange(47) < 45, noise, np.nan)
    f = campus(monkeypatch, late, late)
    assert f["as_of"] == "2026-09" and f["direction"] == "none"
    assert "Neither radar" in f["summary"]
    assert "not enough recent images" in campus(monkeypatch, noise, np.nan)["summary"]


def test_headline_and_summary_state_the_same_growth(monkeypatch):
    built = pd.Series([0.0, 0.0, 0.1, 4.2, 9.8, 15.1, 19.7, 25.3, 30.2], index=range(2018, 2027))
    trend = development.trend(built, at_least=0.5)
    assert trend["clear"] and trend["since"] < 0
    monkeypatch.setattr(development, "report", lambda *a, **k: {"areas": pd.DataFrame({"built": built, "bare": 0.0, "day": "2026-07-01"}), "place": a[0]})
    monkeypatch.setattr(findings.interpretation, "measurements", lambda b: {})
    f = findings._place({"name": "Test", "lat": 30.0, "lon": 31.7, "half_width_km": 5, "kind": "region"})
    assert f"A new built-up area of {trend['until']:.0f} km²" in f["headline"] and f"0.0 to {trend['until']:.1f} km²" in f["summary"]
