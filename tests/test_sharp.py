"""Checks for new buildings from a sharp image.   python -m pytest tests   (no internet needed)"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from atom import combined, model, point, sharp  # noqa: E402
from atom.sources import cbers  # noqa: E402

PLACE = {"lat": -23.66, "lon": -46.6, "radius_km": 0.2}
SIZE = 40


@pytest.fixture
def ready(tmp_path, monkeypatch):
    """A model of one tree that only asks whether the sharp image is bright, and a scene with one bright roof."""
    trees = {"feature": np.array([[66]], np.int16), "border": np.array([[2.0]], np.float32), "leaf": np.array([[-4.0, 4.0]], np.float32), "bias": np.float32(0)}
    np.savez(tmp_path / f"{sharp.NAME}.npz", models=1, **{f"{k}_0": v for k, v in trees.items()})
    (tmp_path / f"{sharp.NAME}.json").write_text(json.dumps({"threshold": 0.5}))
    monkeypatch.setattr(model, "FOLDER", tmp_path)
    sharp._trees.cache_clear()
    pan = np.random.default_rng(0).uniform(100, 200, (SIZE * 5, SIZE * 5)).astype(np.float32)
    pan[50:100, 50:100] = 900
    monkeypatch.setattr(cbers, "images", lambda *a: [{"date": "2020-03-01"}, {"date": "2024-02-01"}])
    monkeypatch.setattr(cbers, "window", lambda info, band, lat, lon, radius, shape: pan if band == cbers.PAN else np.full(shape, 300, np.float32))
    yield {"trees": np.zeros((SIZE, SIZE), np.float32), "without_change": np.zeros((SIZE, SIZE), np.float32), "layers": np.zeros((64, SIZE, SIZE), np.float32)}
    sharp._trees.cache_clear()


def test_number_of_features():
    assert sum(combined.GROUPS.values()) == 64
    x = sharp.features(np.zeros((64, 8, 8)), np.zeros((8, 8)), np.full((8, 8), np.nan), np.random.default_rng(0).uniform(1, 9, (40, 40)), np.ones((3, 8, 8)))
    assert x.shape == (sharp.FEATURES, 8, 8) and np.isfinite(x).all()


def test_the_roof_is_found_where_it_stands(ready):
    found = sharp.new_buildings(PLACE, 2023, ready)  # the image of the year after counts as well
    assert found["date"] == "2024-02-01"
    assert found["new"][12:18, 12:18].all() and not found["new"][25:].any()


def test_nothing_without_a_fitting_image(ready):
    assert sharp.new_buildings(PLACE, 2021, ready) is None  # neither 2021 nor 2022
    assert sharp.new_buildings({**PLACE, "radius_km": 6}, 2023, ready) is None  # larger than what was checked for clouds
    assert sharp.new_buildings({**PLACE, "lat": 52.0, "lon": 13.0}, 2023, ready) is None


def test_hidden_pixels_stay_empty(ready):
    ready["trees"][12:18, 12:18] = np.nan
    assert not sharp.new_buildings(PLACE, 2023, ready)["new"][12:18, 12:18].any()


def test_a_failure_does_not_stop_the_measurement(ready, monkeypatch):
    def broken(*a):
        raise OSError("connection lost")
    monkeypatch.setattr(sharp, "new_buildings", broken)
    assert point._sharp_new_buildings(PLACE, (2018, 2023), ready) is None
    assert point._sharp_new_buildings(PLACE, None, None) is None  # single months


def test_without_the_model_nothing_changes(monkeypatch, tmp_path):
    monkeypatch.setattr(model, "FOLDER", tmp_path)
    assert not sharp.possible(PLACE)
