"""Checks the construction sites that people outlined as answers for the worldwide model.   python -m pytest tests"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training"))
sites = pytest.importorskip("world_change_sites")
NAME, LAT, LON = "10.0000_20.0000.npz", 10.0, 20.0


def square(value, metres, east=0.0, north=0.0):
    h, k = metres / 2 / 111_000, np.cos(np.radians(LAT))
    lat, lon = LAT + north / 111_000, LON + east / 111_000 / k
    ring = [[lon + x * h / k, lat + y * h] for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))]
    return {"id": "XX_C001_0001", "value": value, "region": "XX_C001", "outline": {"type": "Polygon", "coordinates": [ring]}, "lat": lat, "lon": lon,
            "box": (lon - h / k, lat - h, lon + h / k, lat + h)}


def test_only_work_between_the_images_is_new():
    assert sites.value("positive_pending", "2019-01-01", "2020-05-01") == 1
    assert sites.value("positive_pending", "2021-03-01", None) == 1  # still going on, but certainly begun
    for status, start, end in (("positive_pending", "2018-08-01", "2019-05-01"), ("positive_pending", None, "2020-05-01"), ("positive_pending", "2022-09-01", None),
                               ("negative", "2019-05-01", "2020-05-01"), ("positive_excluded", "2019-05-01", "2020-05-01"), ("ignore", "2019-05-01", None)):
        assert sites.value(status, start, end) == 255
    assert sites.value("positive_pending", "2015-01-01", "2017-05-01") == 0


def test_a_site_from_file(tmp_path):
    s = square(1, 400)
    text = {"features": [{"properties": {"type": "site", "site_id": "XX_C001_0001", "region_id": "XX_C001", "status": "positive_pending", "start_date": "2019-05-01", "end_date": None}, "geometry": s["outline"]}]}
    (tmp_path / "a.geojson").write_text(json.dumps(text))
    got = sites.load_site(tmp_path / "a.geojson")
    assert got["value"] == 1 and got["box"] == pytest.approx(s["box"]) and (got["lat"], got["lon"]) == pytest.approx((LAT, LON))


def test_sites_on_the_grid():
    y, ids = sites.answer(NAME, [square(1, 400), square(255, 200, east=800), square(1, 300, east=5000)])
    assert ids == ["XX_C001_0001"]
    assert y[128, 128] == 1 and y[128, 208] == 255 and y[20, 20] == 0
    assert 36 ** 2 <= (y == 1).sum() <= 39 ** 2  # 40 x 40 pixels without the edge
    n, m = (y == 1).any(0).nonzero()[0][[0, -1]]
    assert y[128, n - 1] == y[128, m + 1] == 255 and y[128, n - 4] == 0


def test_a_doubtful_outline_beside_a_sure_one_takes_nothing_away():
    y, _ = sites.answer(NAME, [square(1, 400), square(255, 400, east=200)])
    assert y[128, 135] == 1 and y[128, 155] == 255


def test_new_windows_keep_their_distance(monkeypatch):
    monkeypatch.setitem(sites.COUNTRIES, "XX", "Nowhere")
    far, anywhere = np.array([[-60.0, 0.0]]), lambda lat, lon: True
    three = [square(1, 300), square(1, 300, east=500), square(1, 300, east=20_000), square(255, 300, east=40_000)]
    found = sites.pick(three, far, 10, anywhere)
    assert len(found) == 2 and {c for *_, c in found} == {"Nowhere"}  # the first two sites share a window, the doubtful one gets none
    assert len(sites.pick(three, far, 1, anywhere)) == 1
    assert len(sites.pick(three, far, 10, lambda lat, lon: lon > LON + 0.1)) == 1
    assert len(sites.pick(three, np.array([[LAT, LON]]), 10, anywhere)) == 1  # there is a window already
