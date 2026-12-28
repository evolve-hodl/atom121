"""Checks that the app does not turn missing or unfinished data into findings.   python -m pytest tests   (no internet needed)"""
import datetime as dt
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from rasterio.transform import from_origin
from rasterio.warp import transform, transform_bounds

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from atom import cache, point  # noqa: E402
from atom.analysis import change_map  # noqa: E402
from atom.sources import cropland, geodata, ghsl, satellite  # noqa: E402

TEXAS = {"name": "Test", "lat": 33.17, "lon": -96.8}


@pytest.fixture(autouse=True)
def own_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "CACHE_FOLDER", tmp_path)


def image(name="scene", valid=1.0):
    return {"bands": {b: np.ones((4, 4), np.float32) for b in ("red", "swir2")}, "meta": {"id": name, "date": "2026-07-01", "valid_share": valid, "radius_km": 1, "sensor": "sentinel2"}}


# ---------------------------------------------------------------- satellite images

@pytest.mark.parametrize("lat, last", [(50, "2027-09-30"), (-30, "2027-03-31"), (0, "2027-12-31")])
def test_season_is_over_only_after_its_last_day(lat, last):
    day = dt.date.fromisoformat(last)
    assert not satellite.season_over(lat, 2027, day)
    assert satellite.season_over(lat, 2027, day + dt.timedelta(1))


def test_running_year_never_falls_back_to_winter(monkeypatch):
    asked = []
    monkeypatch.setattr(satellite, "catalog", lambda: SimpleNamespace(search=lambda **k: asked.append(k["datetime"]) or SimpleNamespace(items=lambda: [])))
    monkeypatch.setattr(satellite, "season_over", lambda lat, year: False)
    assert satellite.find_scenes(50, 8, 2027) == [] and asked == ["2027-05-01/2027-09-30"]


def scene(name, day, east=9.0, west=7.0, nodata=0, clouds=10):
    """A scene from June 2024 with an outline from west to east"""
    ring = [[west, 49], [east, 49], [east, 51], [west, 51], [west, 49]]
    return SimpleNamespace(id=name, datetime=dt.datetime(2024, 6, day), geometry={"type": "Polygon", "coordinates": [ring]}, properties={"s2:nodata_pixel_percentage": nodata, "eo:cloud_cover": clouds})


def test_the_tile_that_shows_the_whole_place_counts(monkeypatch):
    square = satellite.bbox_around_point(50, 8, 2)
    cut, whole, alone, same = scene("cut", 1, east=8.0), scene("whole", 1, nodata=60), scene("alone", 2, east=8.01), scene("fuller", 1, nodata=20)
    assert satellite.shown(cut, square) == pytest.approx(0.5, abs=0.03) and satellite.shown(whole, square) == 1 and satellite.shown(scene("far", 1, east=7.5), square) == 0
    assert {i.id for i in satellite.one_per_day([cut, whole, alone], square)} == {"whole", "alone"} and satellite.one_per_day([whole, same], square) == [same]
    assert satellite.shown(SimpleNamespace(id="without outline"), square) == satellite.shown(SimpleNamespace(geometry={"type": "Polygon", "coordinates": []}), square) == 1
    read = []
    monkeypatch.setattr(satellite, "load_scene", lambda item, *a: read.append(item.id) or {"meta": {"valid_share": 1.0}})
    monkeypatch.setattr(satellite, "find_scenes", lambda *a, **k: [cut, whole, alone])
    satellite.load_image_for(50, 8, 2024)
    assert read == ["whole"]


def test_failed_reads_are_not_the_same_as_no_scene(monkeypatch):
    def broken(*a):
        raise OSError("connection lost")
    monkeypatch.setattr(satellite, "load_scene", broken)
    monkeypatch.setattr(satellite, "find_scenes", lambda *a, **k: [])
    assert satellite.load_image_for(50, 8, 2024) is None
    monkeypatch.setattr(satellite, "find_scenes", lambda *a, **k: [scene("a", 1)])
    with pytest.raises(RuntimeError):
        satellite.load_image_for(50, 8, 2024)


def test_images_are_stored_only_for_finished_seasons(monkeypatch):
    calls = []
    monkeypatch.setattr(satellite, "load_image_for", lambda *a, **k: calls.append(a) or image())
    monkeypatch.setattr(satellite, "season_over", lambda lat, year: year < 2027)
    for year in (2026, 2026, 2027, 2027):
        assert change_map.cached_image(TEXAS, year, "sentinel2", 1)
    assert [c[2] for c in calls] == [2026, 2027, 2027]


def test_old_empty_entries_are_tried_once_more():
    cache.save_image("new", None)
    assert cache.load_image("new") == {"empty": True}
    np.savez_compressed(cache._path("images", "old", "npz"), meta=json.dumps({"empty": True}))
    assert cache.load_image("old") is None


@pytest.mark.parametrize("before, after, expected", [
    ([1], [7, 8, 9], [(1, 7), (1, 8), (1, 9)]), ([1, 2, 3], [9], [(1, 9), (2, 9), (3, 9)]), ([1, 2, 3], [7, 8, 9], [(1, 7), (2, 8), (3, 9)]), ([1, 2], [7, 8, 9], [(1, 7), (2, 8), (2, 9)])])
def test_newest_image_always_takes_part(before, after, expected):
    assert point._pairs(before, after) == expected


# ---------------------------------------------------------------- EU building data

@pytest.mark.parametrize("lat, lon", [(33.17, -96.8), (39.54, -119.44), (52.395, 13.795), (-24.27, -69.07), (5.66, -0.01)])
def test_ghsl_counts_the_square_and_nothing_else(lat, lon):
    bbox = satellite.bbox_around_point(lat, lon, 5)
    x0, y0, x1, y1 = transform_bounds("EPSG:4326", "ESRI:54009", *bbox, densify_pts=21)
    x0, y1 = np.floor(x0 / 100) * 100, np.ceil(y1 / 100) * 100
    shape = int((y1 - y0) / 100) + 1, int((x1 - x0) / 100) + 1
    inside = ghsl._inside("ESRI:54009", from_origin(x0, y1, 100, 100), shape, bbox)
    assert inside.sum() * 0.01 == pytest.approx(100, rel=0.02)  # km², Mollweide keeps areas
    (x,), (y,) = transform("EPSG:4326", "ESRI:54009", [lon], [lat])
    assert inside[int((y1 - y) / 100), int((x - x0) / 100)]


# ---------------------------------------------------------------- crops and shipping

def test_empty_noaa_answer_keeps_stored_years(monkeypatch):
    columns = ["year", "week", "ndvi", "temp", "vci", "tci", "vhi"]
    year = dt.date.today().year
    stored = pd.DataFrame([[y, 1, 1, 1, 1, 1, 50.0] for y in range(year - 3, year + 1)], columns=columns)
    monkeypatch.setattr(cropland, "FOLDER", cache.CACHE_FOLDER / "cropland")
    path = cropland._path("plants_USA_1_MAIZ")
    stored.to_parquet(path)
    monkeypatch.setattr(cropland, "_fresh", lambda *a: False)
    monkeypatch.setattr(cropland, "_plants_text", lambda *a: ("", pd.DataFrame(columns=columns, dtype=float)))
    assert len(cropland.plants("USA", 1, "MAIZ")) == 4 and len(pd.read_parquet(path)) == 4


def test_every_shipping_layer_uses_the_last_day_of_its_own_table(monkeypatch, tmp_path):
    last = {"Daily_Ports_Data": dt.date(2026, 11, 20), "Daily_Chokepoints_Data": dt.date(2026, 11, 27), "Daily_Trade_Data_REG": dt.date(2026, 11, 13)}
    used = {}
    monkeypatch.setattr(geodata, "TARGET", tmp_path)
    monkeypatch.setattr(geodata, "latest_day", lambda table: last[table])
    for name in ("ports", "straits", "countries"):
        monkeypatch.setattr(geodata, f"_{name}", lambda day, name=name: used.update({name: day}))
    for name in ("_cropland", "_routes", "_nasa"):
        monkeypatch.setattr(geodata, name, dict)
    info = geodata.build_all()
    assert used == {"ports": dt.date(2026, 11, 20), "straits": dt.date(2026, 11, 27), "countries": dt.date(2026, 11, 13)}
    assert info["until"] == "2026-11-20" and not info["failed"]
