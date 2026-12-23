"""Checks the comparison with the yearly satellite embeddings, without the network.   python -m pytest tests"""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent.parent / "training")]
import world_change_evidence as evidence  # noqa: E402
from atom import second_opinion as so  # noqa: E402


def test_every_area_is_confirmed_or_not_as_a_whole():
    change = np.full((10, 10), 0.02, np.float32)
    change[:5, :5], change[8:, 8:] = 0.5, np.nan
    mask = np.zeros((100, 100), bool)
    mask[10:20, 10:20] = True  # inside the changed part
    mask[10:20, 40:70] = True  # one third inside, two thirds outside
    mask[60:70, 10:20] = True  # nothing changed there
    mask[85:95, 85:95] = True  # no data
    confirmed, open_ = so.split(mask, change)
    assert confirmed.sum() == 100 and confirmed[10:20, 10:20].all()
    assert not (confirmed & open_).any() and ((confirmed | open_) == mask).all()  # nothing disappears
    nothing, _ = so.split(np.zeros((100, 100), bool), change)
    assert not nothing.any()


def test_coarse_pixels_fill_the_image():
    c = np.arange(9.0).reshape(3, 3)
    assert (so.to_grid(c, (6, 9)) == c.repeat(2, 0).repeat(3, 1)).all()
    odd = so.to_grid(c, (7, 7))
    assert odd.shape == (7, 7) and odd[0, 0] == 0 and odd[-1, -1] == 8


def test_stored_numbers_become_directions():
    raw = np.random.default_rng(0).integers(-127, 128, (64, 4, 4)).astype(np.int8)
    raw[5, 0, 0] = so.NONE
    v = so.unit_vectors(raw)
    assert np.isnan(v[:, 0, 0]).all() and np.allclose((v[:, 1:] ** 2).sum(0), 1, atol=1e-5)
    assert (np.sign(v[:, 1, 1]) == np.sign(raw[:, 1, 1])).all()


def test_years_without_embeddings(monkeypatch):
    monkeypatch.setattr(so, "years", lambda: (2017, 2025))
    assert so.covered_years(2018, 2023) == (2018, 2023, True)
    assert so.covered_years(2018, 2026) == (2018, 2025, False)  # what is newer cannot be confirmed yet
    assert so.covered_years(2015, 2023) is None and so.covered_years(2025, 2026) is None


def test_pieces_of_several_files():
    a, b = np.full((64, evidence.N ** 2), so.NONE, np.int8), np.full((64, evidence.N ** 2), 10, np.int8)
    a[:, :100] = 50
    b[0] = -90
    v = evidence.join([a, b])
    assert np.isfinite(v).all() and np.allclose(v[:, 0], 1 / 8) and v[0, 200] < 0  # the first file counts first
    assert np.isnan(evidence.join([a])[:, 100:]).all()


def test_list_of_windows(tmp_path):
    (tmp_path / "names.txt").write_text("-1.5000_30.2500.npz\n\n40.0000_-80.0000.npz 2017 2021\n5.0000_6.0000.npz 2018 2022 2021\n")
    assert evidence.places(tmp_path / "names.txt") == [("-1.5000_30.2500.npz", -1.5, 30.25, (2018, 2023)), ("40.0000_-80.0000.npz", 40, -80, (2017, 2021)),
                                                       ("5.0000_6.0000.npz", 5, 6, (2018, 2022, 2021))]
