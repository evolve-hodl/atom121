"""Checks for the map of all buildings of a year.   python -m pytest tests   (no internet needed)"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from rasterio.warp import transform

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from atom import all_buildings, cache, model  # noqa: E402
from atom.sources import open_buildings  # noqa: E402

ACCRA, UTRECHT = (5.62, -0.24), (52.09, 5.12)


@pytest.fixture(autouse=True)
def own_folders(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "CACHE_FOLDER", tmp_path / "cache")
    monkeypatch.setattr(model, "FOLDER", tmp_path)
    (tmp_path / "all_buildings.json").write_text((ROOT / "models" / "all_buildings.json").read_text())
    (tmp_path / "all_buildings.pt").write_bytes(b"")


@pytest.fixture
def maps(monkeypatch):
    """Google's map: nothing at first, one large and one tiny building later, one that was there all the time. Nothing in Europe."""
    asked = []

    def presence(epsg, west, north, size, year, pixel=2.5):
        asked.append(year)
        p = np.full((size, size), np.nan if epsg == 32631 else 0.0, np.float32)
        if epsg != 32631 and size > 100:
            p[10:20, 10:20] = 0.9
            if year >= 2021:
                p[40:50, 40:50], p[70, 70] = 0.8, 0.8
        return p
    monkeypatch.setattr(open_buildings, "presence", presence)
    return asked


def test_the_square_lies_on_the_pixels_of_the_satellite():
    epsg, west, north, side = all_buildings.square(*ACCRA, 1)
    assert epsg == 32630 and side == 2000 and west % 60 == north % 60 == 0
    (x,), (y,) = transform("EPSG:4326", f"EPSG:{epsg}", [ACCRA[1]], [ACCRA[0]])
    assert abs(west + 1000 - x) <= 30 and abs(north - 1000 - y) <= 30
    first = all_buildings.corners(epsg, west, north, side)[0]
    assert first[0] < ACCRA[1] and first[1] > ACCRA[0]


@pytest.mark.parametrize("lat, lon, tile", [(52.09, 5.12, "31/U/FT"), (-23.66, -46.6, "23/K/LP"), (5.62, -0.24, "30/N/ZM"), (-41.2, 174.9, "60/G/UV")])
def test_satellite_tile(lat, lon, tile):
    assert tile in all_buildings.tiles(*all_buildings.square(lat, lon, 1)[:3])


def test_google_comes_first(maps):
    assert all_buildings.choices(*ACCRA) == {"source": "google", "years": list(range(2016, 2024)), "gap": 3}
    other = all_buildings.choices(*UTRECHT)
    assert other["source"] == "network" and other["years"][0] == 2019 and other["gap"] is None
    asked = len(maps)
    all_buildings.choices(*ACCRA)
    assert len(maps) == asked  # remembered


def test_without_the_network_there_is_nothing_to_choose(maps, tmp_path):
    (tmp_path / "all_buildings.pt").unlink()
    assert all_buildings.choices(*UTRECHT)["years"] == [] and all_buildings.choices(*ACCRA)["years"]


def test_what_is_new_between_two_years(maps):
    r = all_buildings.find(*ACCRA, 1, 2023, 2018)
    assert r["new"][45, 45] and not r["new"][15, 15] and not r["new"][70, 70] and r["new"].sum() == 100  # the tiny one is scatter
    assert r["standing"][15, 15] and r["standing"][45, 45] and r["seen"].all()
    assert not all_buildings.find(*ACCRA, 1, 2023)["new"].any()


def test_years_that_cannot_be_compared(maps):
    for place, until, since in ((ACCRA, 2023, 2021), (ACCRA, 2024, None), (UTRECHT, 2023, 2019)):
        with pytest.raises(ValueError):
            all_buildings.find(*place, 1, until, since)


def test_holes_in_the_map_are_neither_old_nor_new(maps, monkeypatch):
    whole = open_buildings.presence

    def torn(*a, **k):
        p = whole(*a, **k)
        if a[4] == 2018 and p.shape[0] > 100:
            p[:, 40:50] = np.nan
        return p
    monkeypatch.setattr(open_buildings, "presence", torn)
    r = all_buildings.find(*ACCRA, 1, 2023, 2018)
    assert not r["new"].any() and not r["standing"][45, 45] and not r["seen"][45, 45] and r["seen"][15, 15]


def test_network_result_is_kept(maps, monkeypatch):
    calls = []
    monkeypatch.setattr(all_buildings, "images", lambda place, year: (calls.append(year) or np.zeros((4, 200, 200), np.float32), 9, ["2022-03-01", "2022-08-01"]))
    answer = np.zeros((800, 800), np.float32)
    answer[100:110, 100:110] = 0.9
    monkeypatch.setattr(all_buildings, "recognised", lambda mean, n: answer)
    for _ in range(2):
        r = all_buildings.find(*UTRECHT, 1, 2022)
        assert r["source"] == "network" and r["standing"].sum() == 100 and r["images"] == 9 and r["days"] == ["2022-03-01", "2022-08-01"] and not r["new"].any()
    assert calls == [2022]


def test_mean_image_ignores_light_and_odd_ones():
    z = np.random.default_rng(0)
    ground = z.normal(1000, 200, (4, 60, 60))
    frames = np.stack([ground * k + b for k, b in ((1, 0), (1.3, 200), (0.8, -50), (1.1, 1000))] + [z.normal(1000, 200, (4, 60, 60))])
    mean, n = all_buildings.mean_image(frames)
    assert n == 4 and np.corrcoef(mean[1].ravel(), ground[1].ravel())[0, 1] > 0.999


def test_half_a_year_or_the_whole():
    assert all_buildings.best_months(np.array([1, 5, 5, 6, 7, 7, 8, 9, 10, 12])) == (5, 6)
    assert all_buildings.best_months(np.array([1, 5, 6, 7])) == (1, 12)


def test_network_shape_and_input():
    import torch
    net = all_buildings.network(16 * 4)
    x = all_buildings.prepared(np.random.default_rng(0).normal(900, 300, (4, 40, 40)), 8)
    assert x.shape == (5, 40, 40) and np.allclose(x[4], 0) and abs(np.median(x[0])) < 1e-4
    assert net(torch.from_numpy(x)[None]).shape == (1, 160, 160)


def test_colours_with_and_without_a_comparison():
    standing = np.ones((2, 2), bool)
    new = np.array([[True, False], [False, False]])
    assert tuple(all_buildings.colored(standing, new, True)[0, 0]) == (*all_buildings.NEW, 255)
    assert tuple(all_buildings.colored(standing, new & False, True)[0, 0][:3]) == all_buildings.OLD  # compared, but nothing is new
    assert tuple(all_buildings.colored(standing, new & False, False)[0, 0][:3]) == all_buildings.NEW


def test_stated_accuracy_has_what_the_page_shows():
    t = json.loads((ROOT / "models" / "all_buildings.json").read_text())["test"]
    for source in ("google", "network"):
        assert 0 < t[source]["right"] < 1 and {"50 to 200 m2", "over 600 m2"} <= set(t[source]["found"])
