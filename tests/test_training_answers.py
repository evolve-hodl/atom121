"""Checks the answers for newly developed land that two sources have to agree on.   python -m pytest tests"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training"))
import world_change_answers as answers  # noqa: E402
import world_change_layers as layers  # noqa: E402

OPEN = 255


def test_new_land_needs_the_map_and_the_model():
    y = np.zeros((3, 4, 4), np.uint8)
    y[1, 0], y[2, 1], y[1, 2] = 1, 1, OPEN  # rows: built up, cleared, unknown, nothing new
    solar = np.zeros((4, 4), np.uint8)
    solar[3, :2] = 1, OPEN
    verdict = np.array([0.9, 0.3, 0.05, np.nan], np.float32) * np.ones((4, 1), np.float32)  # columns: new, unsure, old, not seen
    new = [1, OPEN, OPEN, OPEN]
    assert layers.agreed(y, verdict, solar).tolist() == [new, new, [OPEN] * 4, [1, OPEN, 0, OPEN]]
    assert layers.agreed(y, verdict).tolist() == [new, new, [OPEN] * 4, [OPEN, OPEN, 0, OPEN]]  # new for the model alone is not enough


def test_a_window_from_file_to_answer(tmp_path, monkeypatch):
    """Two image pairs, a gap in the first one, and a map that calls the upper half built up although the embeddings only changed on its left side."""
    n = 256
    image = np.full((2, 6, n, n), 0.2, np.float16)
    gap = image.copy()
    gap[0, :, :, :8] = np.nan
    built = np.zeros((n, n), np.uint8)
    built[:128] = 1
    path = tmp_path / "10.0000_20.0000.npz"
    np.savez(path, before=gap, after=image, dates_before=["2018-06-01"] * 2, dates_after=["2023-06-01"] * 2, sun_before=np.full((2, 2), 50.0), sun_after=np.full((2, 2), 50.0),
             building=built * 0 + OPEN, developed=built, cleared=built * 0, lat=10.0, lon=20.0)
    change = np.full((64, 64), 0.05, np.float32)
    change[:, :32] = 0.5
    evidence = [change, np.ones((2, 13, 13), np.float32), np.array([6.0, 6.0])]
    looked_at = []

    def model(pairs, valid):
        looked_at.extend(x.shape for x in pairs)
        assert len(valid) == 2 and not valid[0][:, :8].any() and valid[1].all()
        return np.where(built == 1, 0.9, 0.02).astype(np.float32)
    monkeypatch.setattr(answers.c, "probability", model)
    y = answers.answer((path, evidence, None))
    assert looked_at == [(64, n, n)] * 2
    assert (y[:128, :128] == 1).all() and (y[:128, 128:] == OPEN).all() and (y[128:] == 0).all()


def test_only_new_solar_parks_count(monkeypatch):
    geopandas, solar = pytest.importorskip("geopandas"), pytest.importorskip("world_change_solar")
    from shapely import STRtree, box
    crs, _, (x0, y0, x1, y1) = solar.wt.grid(10.0, 20.0)
    parks = geopandas.GeoDataFrame({"construction_year": [2020, 2016]}, geometry=[box(x0, y0, x0 + 500, y1), box(x1 - 500, y0, x1, y1)], crs=crs).to_crs(3857)
    y = solar.answer("10.0000_20.0000.npz", parks, STRtree(parks.geometry.values))
    assert (y[:, :49] == 1).all() and not y[:, 51:205].any() and (y[:, 207:] == OPEN).all()
    assert not solar.answer("10.0000_21.0000.npz", parks, STRtree(parks.geometry.values)).any()


def test_images_of_given_days(monkeypatch):
    """Of every day the clearest scene is taken, in the order asked for. A day without a clear one is left out. Without days it is the clearest of the year."""
    import datetime
    from types import SimpleNamespace
    data = pytest.importorskip("world_change_data")
    n = data.SIZE
    cloudy = {"a": 0.1, "b": 0.0, "c": 0.5, "d": 0.05}  # share of the window under clouds
    scene = lambda name, day: SimpleNamespace(id=name, datetime=datetime.datetime.fromisoformat(day), properties={"s2:mean_solar_zenith": 40, "s2:mean_solar_azimuth": 150},
                                              assets={v: SimpleNamespace(href=(name, v)) for v in [data.s.SENSORS["sentinel2"]["mask"], *data.s.SENSORS["sentinel2"]["bands"].values()]})
    year = [scene("a", "2018-05-01"), scene("b", "2018-05-01"), scene("c", "2018-06-01"), scene("d", "2018-07-01")]

    def find_scenes(lat, lon, y, sensor, max_clouds, limit=30, period=None):
        return [i for i in year if period in (None, f"{i.datetime.date()}/{i.datetime.date()}")]

    def read(href, box, shape, how):
        name, layer = href
        if layer != data.s.SENSORS["sentinel2"]["mask"]:
            return np.full(shape, 1000 * (1 + "abcd".index(name)), np.uint16)
        classes = np.full(shape, 4, np.uint8)
        classes[:round(n * cloudy[name])] = 9
        classes[-1, :] = 3  # some shadow, so that the clouds are believed
        return classes
    monkeypatch.setattr(data.s, "find_scenes", find_scenes)
    monkeypatch.setattr(data.s, "_read_window_area", read)
    monkeypatch.setattr(data.s, "_scaling", lambda item, sensor: (1e-4, 0.0))
    monkeypatch.setattr(data.s, "_keep_bright_roofs", lambda invalid, classes: invalid)
    x, days, sun = data.images(10.0, 20.0, 2018, ["2018-07-01", "2018-06-01", "2018-05-01"])
    assert days == ["2018-07-01", "2018-05-01"] and x.shape == (2, 6, n, n) and sun.tolist() == [[50, 150]] * 2
    assert np.nanmax(x.astype(float), (1, 2, 3)).round(2).tolist() == [0.4, 0.2] and np.isnan(x[0, :, 0]).all()
    x, days, _ = data.images(10.0, 20.0, 2018)
    assert days == ["2018-05-01"] and x.shape == (1, 6, n, n) and round(float(np.nanmax(x)), 2) == 0.2
    assert data.images(10.0, 20.0, 2018, ["2018-06-01"])[0] is None
