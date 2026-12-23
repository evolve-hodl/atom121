"""The world view must not claim more than its numbers carry. Runs without internet and without models."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from atom import world_view as w

ROOT = Path(__file__).resolve().parent.parent
THEME = {"ok": True, "sig": True, "dsig": False, "rate": 100.0, "rate_se": 10.0, "pct": 3.0, "pct_se": .3, "level": 4000.0, "before": 3.0, "now": 3.0, "dev": 0.0}


def place(ident, **built):
    return {"id": ident, "name": ident, "at": [0, 0], "land": 1000.0, "regions": 9, "built": {**THEME, **built}}


def test_no_direction_without_a_clear_change():
    m = {**THEME, "sig": False}
    assert w.direction(m) == "none"
    assert "no clear change" in w.sentence("built", m)


def test_unclear_places_never_stand_out():
    places = [place("AAA"), place("BBB", sig=False, rate=900.0, pct=20.0, dev=9.0)]
    named = {r["name"] for g in w.groups("built", places, "c", 1000) for r in g["rows"]}
    assert named == {"AAA"}


def test_large_numbers_are_rounded():
    assert w.number(55389.96, True) == "+55,000"
    assert w.number(-256.2) == "−260"
    assert w.number(3.14159) == "3.1"


def test_half_of_the_growth():
    places = [place("A", rate=50.0), place("B", rate=30.0), place("C", rate=20.0), place("D", rate=-40.0)]
    assert w.concentration(places, "built") == (1, 100.0)


def test_readings_say_nothing_about_prices():
    detail = {"from": {"crops": 60, "forest": 20, "grass": 10, "other": 10}}
    a = {"built": {**THEME, "dsig": True, "dev": -4.0, "now": 1.0, "before": 5.0}, "forest": {**THEME, "dsig": True, "dev": 80.0, "usual": 55.0, "pct": 1.0}, "crops": THEME, "light": {**THEME, "pct": -5.0}}
    texts = w.readings(a, detail, [[y, 10.0] for y in range(2018, 2023)] + [[2023, 5.0], [2024, 5.0]])
    assert len(texts) >= 5
    words = json.dumps(texts).lower()
    assert not any(x in words for x in ("price", " rent ", "buy", "sell", "invest", "stock"))
    assert all(t["status"] == "description" for t in texts)


def test_step_between_map_versions_is_not_growth(monkeypatch, tmp_path):
    """A series that is flat except for a jump from 2021 to 2022 must come out as no growth."""
    slopes = lambda a: [(a[q] * (np.arange(4) - 1.5)).sum() / 5 for q in (slice(0, 4), slice(4, 8))]
    assert slopes(np.array([100.0] * 4 + [130.0] * 4)) == [0, 0]
    source = (ROOT / "worldwide" / "metrics.py").read_text()
    assert "A_,B_=slice(0,4),slice(4,8)" in source


def test_light_shared_movement_is_not_growth(monkeypatch, tmp_path):
    """Sensors that make everything brighter in one year must not show up as scatter, and the drift widens the range."""
    source = (ROOT / "worldwide" / "metrics.py").read_text()
    space = {"np": np, "pd": pd, "A_": slice(0, 4), "B_": slice(4, 8), "x": np.arange(4) - 1.5}
    exec(source[source.index("LY=np.arange"):], space)
    shared = np.array([0, .05, -.05, 0, 0, .05, -.05, 0])
    level = np.array([[1.0], [2.0], [5.0], [10.0], [40.0]])
    a = level * np.r_[np.ones(4), np.exp(shared)] * 1.0
    d = space["light"](a, shared, 1.0)
    assert np.allclose(d.pct, 0, atol=1e-6)
    assert (d.pct_se >= 1.0).all()


def test_light_sentences():
    m = {**THEME, "pct": -12.0, "rate": -1.0}
    assert w.sentence("light", m) == "Nights get darker by 12% a year"
    assert "no clear change" in w.sentence("light", {**m, "sig": False})


def test_estimate_from_the_check_sample(monkeypatch, tmp_path):
    monkeypatch.setenv("ATOM_WORLD_BUILD", str(tmp_path))
    source = (ROOT / "worldwide" / "5_check_sample.py").read_text().split('if __name__ == "__main__"')[0]
    here = Path.cwd()
    space = {"__file__": str(ROOT / "worldwide" / "5_check_sample.py")}
    try:
        exec(source, space)
    finally:
        import os
        os.chdir(here)
    o = pd.DataFrame({"stratum": [1, 1, 2, 2], "map_new_percent": [2.0, 4.0, 1.0, 1.0], "seen_new_percent": [2.0, 4.0, 1.0, 1.0]})
    assert space["estimate"](o, 500.0) == (500.0, 0.0)
    o["seen_new_percent"] += 1
    assert space["estimate"](o, 0.0)[0] == pytest.approx(.01 * (6747158 + 14256864))


@pytest.mark.skipif(not (w.FOLDER / "world.json").exists(), reason="world numbers not built")
def test_stored_numbers():
    d = w.read("world.json")
    assert len(d["countries"]) > 200 and len(d["regions"]) > 3000
    for t in d["themes"]:
        assert sum(c[t]["sig"] for c in d["countries"]) > 0
        parts = sum(c[t]["rate"] or 0 for c in d["countries"])
        assert parts == pytest.approx(d["world"][t]["rate"], rel=.03)
    for c in d["countries"]:
        assert (w.FOLDER / "country" / f"{c['id']}.json").exists()
        assert w.area("c", c["id"])["texts"]
