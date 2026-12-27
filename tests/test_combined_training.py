"""Checks how the small combined model gets its answers.   python -m pytest tests"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training"))
import combined_training as t  # noqa: E402

FOREST, FIELD, BUILT, BARE, CLOUD = 2, 5, 7, 8, 10


def answers(changed, solar=None, sites=None, **maps):
    """kinds() for a row of cases, each of them three pixels wide so that its middle touches no other case."""
    wide = lambda v: None if v is None else np.repeat(np.array([v]), 3, axis=1)
    return t.kinds({k: wide(v) for k, v in maps.items()}, wide(changed).astype(bool), wide(solar), wide(sites))[0, 1::3].tolist()


def test_what_counts_as_new():
    maps = {"io2018": [FIELD, FIELD, FIELD, BUILT, BUILT, FIELD, BUILT, FIELD, CLOUD, FOREST], "io2023": [BUILT, BARE, FIELD, BUILT, BUILT, BUILT, BUILT, FIELD, BUILT, FIELD]}
    changed = [1, 1, 1, 1, 0, 0, 1, 1, 1, 1]
    assert answers(changed, **maps) == [t.DEVELOPED, t.CLEARED, t.NOTHING, t.BUILT_TWICE, t.NOTHING, t.UNKNOWN, t.BUILT_TWICE, t.NOTHING, t.UNKNOWN, t.OTHER]
    solar, sites = [0, 0, 1, 0, 0, 0, 0, 255, 0, 0], [0, 255, 0, 1, 1, 0, 0, 1, 0, 0]
    assert answers(changed, solar, sites, **maps) == [t.DEVELOPED, t.UNKNOWN, t.SOLAR, t.REBUILT, t.UNKNOWN, t.UNKNOWN, t.BUILT_TWICE, t.SITE, t.UNKNOWN, t.OTHER]


def test_new_land_has_to_be_there_a_year_later_too():
    maps = {"io2018": [FIELD, FIELD, FIELD, FIELD, FIELD], "io2023": [BUILT, BUILT, BARE, BARE, FIELD], "io2024": [BUILT, FIELD, BARE, FIELD, BUILT]}
    assert answers([1] * 5, **maps) == [t.DEVELOPED, t.UNKNOWN, t.CLEARED, t.UNKNOWN, t.UNKNOWN]


def test_edges_are_left_out():
    d = {"io2018": np.full((1, 6), FIELD), "io2023": np.array([[FIELD, FIELD, FIELD, BUILT, BUILT, BUILT]])}
    assert t.kinds(d, np.ones((1, 6), bool), None, None).tolist() == [[t.NOTHING, t.NOTHING, t.UNKNOWN, t.UNKNOWN, t.DEVELOPED, t.DEVELOPED]]


@pytest.fixture
def window(tmp_path, monkeypatch):
    """A window with fields that turn into built-up land in the left quarter and stay fields elsewhere. Its first feature is the column of the pixel."""
    size, half = 256, np.zeros((256, 256), int)
    old, new = half + FIELD, half + FIELD
    new[:, :64] = BUILT
    path = tmp_path / "10.0000_20.0000.npz"
    np.savez(path, io2018=old, io2023=new, lat=10.0, lon=20.0)
    layers = np.zeros((2, 3, size, size), np.float32)
    layers[:, 0], layers[1, 1] = np.arange(size), 1
    monkeypatch.setattr(t, "combined_layers", lambda d, e: iter(layers))
    monkeypatch.setattr(t, "seen", lambda d: [np.arange(size) < np.full((size, 1), 200), np.ones((size, size), bool)])
    evidence = np.full((64, 64), 0.5, np.float32), None, None
    return path, evidence


def test_a_pixel_comes_from_a_pair_that_shows_it(window):
    x, new, weight, cell, outlined = t.sample((*window, None, None, None))
    assert cell == (3, 6) and not outlined and (new == (x[:, 0] < 64)).all()
    assert new.sum() == t.TAKE and (x[:, 0] < 200).all()  # what the first pair does not show has no answer
    assert 0.3 < x[:, 1].mean() < 0.7  # both pairs are used
    assert weight[new] == pytest.approx(np.sqrt(63 * 256 / t.TAKE))  # the edge is left out


def test_answers_in_doubt_are_left_out(window, monkeypatch):
    p = np.full((256, 256), 0.01)
    p[:, :32], p[:, 100:120], p[:, 120:140] = 0.9, 0.6, 0.3
    monkeypatch.setattr(t.c, "probability", lambda layers, valid, models: p)
    x, new, *_ = t.sample((*window, None, None, {(3, 6): "trees"}))
    column = x[:, 0]
    assert column[new].max() < 32  # new for the map, but the first round sees nothing in the columns 32 to 63
    assert not ((column >= 100) & (column < 120)).any()  # nothing new for the map, but the first round sees something
    assert ((column >= 120) & (column < 140)).sum() >= t.LIKELY_MISTAKES


def test_outlined_sites_are_never_in_doubt(window, monkeypatch):
    monkeypatch.setattr(t.c, "probability", lambda layers, valid, models: np.zeros((256, 256)))
    sites = np.zeros((256, 256), np.uint8)
    sites[:, 100:110] = 1
    x, new, weight, _, outlined = t.sample((*window, None, sites, {(3, 6): "trees"}))
    assert outlined and set(x[new, 0]) <= set(range(101, 109)) and new.sum() == t.TAKE
    assert weight[new] == pytest.approx(np.sqrt(8 * 256 / t.TAKE) * t.SITES_WEIGHT)


def test_nobody_judges_a_cell_it_knows(tmp_path, monkeypatch):
    cell = np.array([(i // 2, 0) for i in range(24)])  # 12 cells with two windows each
    np.savez(tmp_path / "table.npz", cell=cell, outlined=np.arange(24) % 5 == 0)
    learned = []

    def fit(d, learn, check, seed):
        learned.append(learn)
        assert not (learn & check).any() and not (d["outlined"] & (learn | check)).any()
        return {k: np.array([seed]) for k in ("feature", "border", "leaf", "bias")}
    monkeypatch.setattr(t, "fit", fit)
    t.judge(tmp_path / "table.npz", tmp_path / "judge.npz")
    trees = t.load_judge(tmp_path / "judge.npz")
    assert len(trees) == 12 and len(learned) == t.FOLDS
    for i, c in enumerate(cell):
        assert not learned[int(trees[tuple(map(int, c))]["leaf"][0])][i]


def test_rebuilt_land_is_only_left_out_in_the_second_round(window, monkeypatch):
    path, evidence = window
    d = dict(np.load(path))
    d["io2018"][:, 64:], d["io2023"][:, 64:] = BUILT, BUILT
    np.savez(path, **d)
    x, new, *_ = t.sample((path, evidence, None, None, None))
    assert (x[~new, 0] >= 64).sum() == t.TAKE
    monkeypatch.setattr(t.c, "probability", lambda layers, valid, models: np.full((256, 256), 0.3))
    assert t.sample((path, evidence, None, None, {(3, 6): "trees"}))[1].all()


def test_small_areas_are_not_in_doubt():
    m = np.zeros((20, 20), bool)
    m[0, :5], m[5:11, 5:11] = True, True
    assert t.areas(m).sum() == 36 and not t.areas(np.zeros((5, 5), bool)).any()
