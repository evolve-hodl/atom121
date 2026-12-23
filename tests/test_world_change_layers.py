"""Checks the answers and extra layers that the worldwide model learns from.   python -m pytest tests"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training"))
import world_change_layers as layers  # noqa: E402

NIGHT = np.stack([np.full((13, 13), 2.0), np.full((13, 13), 5.0)]).astype(np.float32)


def evidence(change=0.5, night=NIGHT):
    return [np.full((64, 64), change, np.float32), night, np.array([5.7, 6.2], np.float32)]


def test_names_of_the_extra_layers():
    assert layers.extra_layers("") == layers.extra_layers("0") == ()
    assert layers.extra_layers("1") == ("light",)
    assert layers.extra_layers("evidence, light") == ("light", "evidence")
    with pytest.raises(ValueError):
        layers.extra_layers("weather")


def test_new_land_without_a_change_becomes_unknown():
    y = np.ones((3, 256, 256), np.uint8)
    y[:, :, :8] = 0
    e = evidence()
    e[0][:32], e[0][63] = 0.1, np.nan  # upper half without a change, last row without data
    building, *others = layers.check_answers(y, e)
    assert (building == y[0]).all()  # single houses are too small for this check
    for v in others:
        assert (v[:128, 8:] == 255).all() and (v[:, :8] == 0).all()
        assert (v[128:, 8:] == 1).all()  # changed, or not known: the answer stays
    assert (y[1:, :, 8:] == 1).all()  # the original is not touched
    assert layers.check_answers(y, None) is y


def test_layers_say_what_is_missing():
    assert not layers.evidence_input(None, 50, (256, 256)).any()
    e = evidence()
    e[0][0] = np.nan
    x = layers.evidence_input(e, 50, (256, 256))
    assert x.shape == (layers.LAYERS["evidence"], 256, 256) and np.isfinite(x).all()
    assert (x[3] == 1).all() and (x[5, :4] == 0).all() and (x[5, 4:] == 1).all() and np.allclose(x[4, 4:], 1)
    assert np.allclose(x[0], np.log1p(2) / 3) and np.allclose(x[1], np.log1p(5) / 3) and np.allclose(x[2], (np.log1p(5) - np.log1p(2)) / 3)
    dark = layers.evidence_input(evidence(night=np.full((2, 13, 13), np.nan, np.float32)), 50, (256, 256))
    assert not dark[:4].any() and (dark[5] == 1).all()


def test_opposite_order_of_the_images():
    x = layers.evidence_input(evidence(), 50, (256, 256))
    y = layers.backwards(x)
    assert (y[0] == x[1]).all() and (y[2] == -x[2]).all() and (y[3:] == x[3:]).all() and (layers.backwards(y) == x).all()


def test_night_light_lies_where_it_belongs():
    box = np.expm1(3 * (np.arange(13)[:, None] * 0.1 + np.arange(13)[None] * 0.01))  # after the logarithm a straight slope
    v = layers.night_on_grid(box, (5.7, 6.2), 60, (256, 256))
    assert v[127:129, 127:129].mean() == pytest.approx(5.7 * 0.1 + 6.2 * 0.01, abs=1e-5)
    down, right = v[-1, 128] - v[0, 128], v[128, -1] - v[128, 0]
    assert down == pytest.approx(2550 * 240 / 111_320 * 0.1, rel=1e-3) and right == pytest.approx(2550 * 240 / 111_320 / 0.5 * 0.01, rel=1e-3)


def test_layers_are_left_out_at_random():
    x, z = np.ones((6, 4, 4), np.float32), np.random.default_rng(0)
    seen = [tuple(layers.leave_out(x, z)[[0, 4], 0, 0]) for _ in range(400)]
    assert set(seen) == {(0, 0), (0, 1), (1, 0), (1, 1)}
    assert 0.3 < np.mean([a == 0 for a, _ in seen]) < 0.5 and x.all()


def test_two_models_are_compared_at_the_same_places():
    """One model marks exactly the new land, the other also a false patch at every place."""
    import place_scores as ps
    new = np.zeros((40, 40), np.uint8)
    new[5:15, 5:15] = 1
    good, bad = new * 0.9, new * 0.9
    bad[25:30, 25:30] = 0.8
    ok = np.ones((40, 40), bool)
    a, b = (np.stack([ps.counts(p, new, new, ok)] * 10) for p in (good, bad))
    assert ps.summary(a[:, ps.choose(a)]) == {"areas_found": 1, "false_areas_per_place": 0, "precision": 1, "recall": 1, "f1": 1, "places": 10}
    assert ps.THRESHOLDS[ps.choose(b)] >= 0.8 and ps.average(ps.fair(b))["false_areas_per_place"] == 0  # a higher threshold drops the false patches
    low = [z[:, 10] for z in (a, b)]  # both at the same low threshold
    d = ps.difference([low[1]], [low[0]])
    assert d["false_areas_per_place"] == [1, 1, 1] and d["areas_found"] == [0, 0, 0] and d["f1"][2] < 0
