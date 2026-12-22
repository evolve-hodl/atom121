"""The readings must follow from the measurements. Runs without model weights, images or internet: python -m pytest tests"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from atom import findings, interpretation  # noqa: E402


def m(clear=True, **percent):
    """Measurements with the given growth in percent per year."""
    out = {k: {"name": k, "percent": v, "period": "2010 to 2020", "source": "test", "clear": clear, "km2": v} for k, v in percent.items()}
    if "light" in out:
        out["light"]["since_built"] = {"percent": percent["light"], "period": "2017 to 2024", "clear": clear}
    return out


def rules(measured, **kw):
    return {h["rule"]: h for h in interpretation.hypotheses(measured, **kw)}


HOUSING = m(population=1.0, commercial=2.0, residential=1.0)


def test_failed_rule_gives_no_price_statement(monkeypatch):
    bad = {"cases": 152, "hits": 0.38, "uncertainty": 0.08}
    monkeypatch.setattr(interpretation, "_tested", lambda rule: {"price": {**bad, "hits": 0.53}, "rent": bad})
    h = rules(HOUSING)["commercial_outpaces_housing"]
    assert h["outlook"]["status"] == "contradicted" and "38%" in h["outlook"]["text"] and "no conclusion" in h["outlook"]["text"]
    assert not re.search(r"(rents?|prices?) (could|may|will)", h["text"])


def test_text_follows_a_repeated_backtest(monkeypatch):
    good = {"cases": 400, "hits": 0.7, "uncertainty": 0.05}
    monkeypatch.setattr(interpretation, "_tested", lambda rule: {"price": good, "rent": good})
    o = rules(HOUSING)["commercial_outpaces_housing"]["outlook"]
    assert o["status"] == "supported" and "no conclusion" not in o["text"]


def test_newer_official_growth_stops_the_decline_reading():
    assert "shrinks" in rules(m(population=-0.3))
    found = rules(m(population=-0.3, population_region=0.4))
    assert "shrinks" not in found and found["figures_disagree"]["against"]


def test_housing_that_grows_much_faster_is_not_called_even():
    found = rules(m(population=1.0, commercial=1.2, residential=6.0))
    assert "both_grow" not in found and "housing_outpaces_commercial" in found


def test_no_housing_reading_without_residents():
    measured = m(commercial=5.0, residential=6.0, population=-10.0)
    measured["population"]["clear"] = False
    assert not rules(measured)


def test_old_light_is_not_credited_to_new_buildings():
    measured = m(built=3.0, light=5.0)
    assert "expansion_with_light" in rules(measured)
    measured["light"]["since_built"]["percent"] = 0.1
    assert set(rules(measured)) == {"expansion_without_light"}


def test_bare_soil_names_the_dry_years():
    assert rules(m(bare=5.0), rain_change=-20.0)["bare_soil_grows"]["against"]
    assert not rules(m(bare=5.0), rain_change=3.0)["bare_soil_grows"]["against"]


def test_changes_within_the_noise_give_no_reading():
    assert not rules(m(False, built=5.0, light=5.0, bare=9.0, population=-3.0, commercial=4.0, residential=1.0))


def test_every_rule_has_a_next_check():
    source = Path(interpretation.__file__).read_text()
    names = set(re.findall(r'add_item\("(\w+)", (?!name|"Night|"Strong)', source.split("def hypotheses")[1])) | {"both_grow", "housing_outpaces_commercial"}
    assert names <= set(findings.CHECKS)
