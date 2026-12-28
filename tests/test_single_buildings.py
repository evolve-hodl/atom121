"""Checks for single new buildings with the building map.   python -m pytest tests   (no internet needed)"""
import json
import sys
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import shapely
from rasterio.warp import transform

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "training")]
from atom import cache, combined, model, point, single_buildings  # noqa: E402
from atom.sources import building_map, satellite  # noqa: E402

PLACE = {"lat": 48.1, "lon": 11.6, "radius_km": 0.5}
SHAPE = (100, 100)
SHARE = sum(single_buildings.GROUPS.values()) - single_buildings.GROUPS["map"]  # column of the covered share


def house(east: float, north: float, side: float) -> bytes:
    """A square house, so many metres away from the middle of the place."""
    grid = satellite._grid(PLACE["lat"], PLACE["lon"])
    (x,), (y,) = transform("EPSG:4326", grid, [PLACE["lon"]], [PLACE["lat"]])
    corners = np.array([(0, 0), (side, 0), (side, side), (0, side), (0, 0)]) + (x + east, y + north)
    return shapely.to_wkb(shapely.Polygon(np.stack(transform(grid, "EPSG:4326", *corners.T), 1)))


@pytest.fixture
def ready(tmp_path, monkeypatch):
    """A model of one tree that only asks whether the map shows a building, one house on the map, and grey images."""
    trees = {"feature": np.array([[SHARE]], np.int16), "border": np.array([[0.5]], np.float32), "leaf": np.array([[-4.0, 4.0]], np.float32), "bias": np.float32(0)}
    np.savez(tmp_path / f"{single_buildings.NAME}.npz", models=1, **{f"{k}_0": v for k, v in trees.items()})
    (tmp_path / f"{single_buildings.NAME}.json").write_text(json.dumps({"threshold": 0.5}))
    monkeypatch.setattr(model, "FOLDER", tmp_path)
    monkeypatch.setattr(cache, "CACHE_FOLDER", tmp_path / "cache")
    monkeypatch.setattr(building_map, "index", lambda: {"release": "2026-12-16.0"})
    monkeypatch.setattr(building_map, "outlines", lambda *a: ([house(100, 200, 60)], "2026-12-16.0"))
    single_buildings._trees.cache_clear()
    asked = []

    def images(lat, lon, day, radius, count, first):
        asked.append(day)
        return [{"bands": {b: np.full(SHAPE, v, np.float32) for b in model.BANDS}} for v in (0.1, 0.3)]
    monkeypatch.setattr(satellite, "season_images", images)
    empty = np.zeros(SHAPE, np.float32)
    yield {"trees": empty, "without_change": empty, "layers": np.zeros((64, *SHAPE), np.float32), "before": ["2020-05-01", "2020-06-01", "2020-06-20"], "after": ["2023-05-01"]}, asked
    single_buildings._trees.cache_clear()


def test_number_of_features():
    z = np.zeros((6, *SHAPE), np.float32)
    x = single_buildings.features(np.zeros((64, *SHAPE)), z[0], np.full(SHAPE, np.nan), z, np.full_like(z, np.nan), z[:2])
    assert sum(combined.GROUPS.values()) + 2 == single_buildings.GROUPS["combined"]
    assert x.shape == (sum(single_buildings.GROUPS.values()), *SHAPE) and np.isfinite(x).all()


def test_a_house_is_drawn_where_it_stands():
    share, size = building_map.draw([house(100, 200, 60), house(110, 210, 10)], *PLACE.values(), SHAPE)
    row, column = (float((share * n).sum() / share.sum()) for n in np.indices(SHAPE))
    assert (column - 49.5) * 10.35 == pytest.approx(130, abs=2) and (49.5 - row) * 10.32 == pytest.approx(230, abs=2)  # its middle, the pixels are a little over 10 m
    assert share.sum() * 100 == pytest.approx(3600, rel=0.05)
    assert size.max() == pytest.approx(np.log(3600), abs=0.01)
    assert not building_map.draw([], *PLACE.values(), SHAPE).any()


def test_the_new_building_is_found(ready):
    found, asked = ready
    r = single_buildings.new_buildings(PLACE, found)
    assert r["new"].sum() == pytest.approx(36, abs=8) and r["new"][25:29, 61:65].all()
    assert asked == [date(2020, 6, 1), date(2023, 5, 1)] and r["images"] == [2, 2] and r["map"] == "2026-12-16"
    single_buildings.new_buildings(PLACE, found)
    assert len(asked) == 2  # the averages are kept


def test_hidden_pixels_stay_empty(ready):
    found, _ = ready
    found["trees"] = np.full(SHAPE, np.nan, np.float32)
    assert not single_buildings.new_buildings(PLACE, found)["new"].any()


def test_only_where_it_works(ready, monkeypatch, tmp_path):
    found, _ = ready
    assert single_buildings.new_buildings({**PLACE, "radius_km": 5}, found) is None
    assert single_buildings.new_buildings(PLACE, {k: v for k, v in found.items() if k != "layers"}) is None
    monkeypatch.setattr(building_map, "outlines", lambda *a: 1 / 0)
    assert point._single_new_buildings({**PLACE, "lat": 50.0}, found) is None  # an error does not stop the measurement
    monkeypatch.setattr(model, "FOLDER", tmp_path / "nothing")
    assert not single_buildings.possible(PLACE)


def test_an_average_leaves_out_what_is_hidden(ready, monkeypatch):
    def images(*a):
        a, b = (np.full(SHAPE, v, np.float32) for v in (0.1, 0.3))
        a[0], b[:2] = np.nan, np.nan
        return [{"bands": {n: v for n in model.BANDS}} for v in (a, b)]
    monkeypatch.setattr(satellite, "season_images", images)
    mean, count = single_buildings.average(PLACE, ["2021-06-01"])
    assert count == 2 and np.isnan(mean[0, 0]).all() and np.allclose(mean[0, 1], 0.1) and np.allclose(mean[0, 5], 0.2)


def test_season_images_takes_the_clearest_days(monkeypatch):
    """One image per day, the clearest first, no more than asked for, and nothing from the future."""
    days = [(1, 30), (1, 5), (8, 10), (15, 50), (20, 1), (25, 2)]
    items = [SimpleNamespace(id=f"{d}-{c}", datetime=datetime(2024, 6, d), properties={"eo:cloud_cover": c, "s2:nodata_pixel_percentage": c}, assets={"SCL": SimpleNamespace(href="")}) for d, c in days]
    asked = {}

    def search(**k):
        asked.update(k)
        return SimpleNamespace(items=lambda: items)
    monkeypatch.setattr(satellite, "catalog", lambda: SimpleNamespace(search=search))
    monkeypatch.setattr(satellite, "_read_window_area", lambda href, bbox, form, method: np.full(form, 4))
    monkeypatch.setattr(satellite, "load_scene", lambda item, *a: {"meta": {"id": item.id, "valid_share": 1}} if item.id != "20-1" else 1 / 0)
    assert [i["meta"]["id"] for i in satellite.season_images(48, 11, date(2024, 6, 1), 0.5, 3)] == ["25-2", "1-5", "8-10"]
    assert asked["datetime"] == "2024-03-02/2024-08-31"
    assert [i["meta"]["id"] for i in satellite.season_images(48, 11, date(2024, 6, 1), 0.5, 2, ("2024-06-15",))] == ["15-50", "25-2"]  # days asked for come first
    satellite.season_images(48, 11, date.today(), 0.5, 3)
    assert asked["datetime"].endswith(str(date.today()))


def test_nothing_is_loaded_that_is_not_needed(monkeypatch, tmp_path):
    """Stored scenes are taken from the disk, cloudy ones only cost a look at the mask, and no more are loaded than are missing."""
    monkeypatch.setattr(cache, "CACHE_FOLDER", tmp_path)
    items = [SimpleNamespace(id=f"s{d}", datetime=datetime(2024, 6, d), properties={"eo:cloud_cover": d}, assets={"SCL": SimpleNamespace(href=f"s{d}")}) for d in range(1, 9)]
    image = {"bands": {n: np.zeros((100, 100), np.float32) for n in model.BANDS}, "meta": {"id": "s1", "valid_share": 1}}
    for name, stored in (("s1", image), ("s2", None)):  # one that is clear, one that is known to be cloudy
        cache.save_image(cache.slug("scene", 48, 11, 0.5, name), stored)
    looked, loaded = [], []

    def mask(href, bbox, form, method):
        looked.append(href)
        return np.full(form, 9 if href == "s3" else 4)

    def load(item, *a):
        loaded.append(item.id)
        assert a[-1] is not None  # the mask is not read a second time
        return {"meta": {"id": item.id, "valid_share": 1}}
    monkeypatch.setattr(satellite, "catalog", lambda: SimpleNamespace(search=lambda **k: SimpleNamespace(items=lambda: items)))
    monkeypatch.setattr(satellite, "_read_window_area", mask)
    monkeypatch.setattr(satellite, "load_scene", load)
    assert [i["meta"]["id"] for i in satellite.season_images(48, 11, date(2024, 6, 1), 0.5, 3)] == ["s1", "s4", "s5"]
    assert sorted(loaded) == ["s4", "s5"] and sorted(looked) == ["s3", "s4", "s5", "s6"]


def test_the_map_is_read_only_where_the_place_is(monkeypatch, tmp_path):
    """Two files, one of them far away: only the other one's table of contents is read, and only once."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from pyarrow import fs
    folder = tmp_path / "bucket" / building_map.RELEASES / "2026-12-16.0" / building_map.PART
    folder.mkdir(parents=True)
    near = [house(0, 0, 20), house(30000, 0, 20)]
    for name, shapes in (("here", near), ("far", [shapely.to_wkb(shapely.box(100, 10, 100.1, 10.1))])):
        west, south, east, north = shapely.bounds(shapely.from_wkb(shapes)).T
        box = json.dumps({"columns": {"geometry": {"bbox": [west.min(), south.min(), east.max(), north.max()]}}})
        table = pa.table({"bbox": [{"xmin": w, "xmax": e, "ymin": s, "ymax": n} for w, s, e, n in zip(west, south, east, north)], "geometry": shapes})
        pq.write_table(table.replace_schema_metadata({"geo": box}), folder / f"{name}.parquet", row_group_size=1)
    monkeypatch.setattr(cache, "CACHE_FOLDER", tmp_path / "cache")
    monkeypatch.setattr(building_map, "_bucket", lambda: fs.SubTreeFileSystem(str(tmp_path / "bucket"), fs.LocalFileSystem()))
    old = tmp_path / "cache" / "building_map" / "2026-11-18.0.npz"  # as the first version of the app kept it
    old.parent.mkdir(parents=True)
    old.touch()
    assert building_map.outlines(*PLACE.values()) == (near[:1], "2026-12-16.0")
    kept = old.parent / "2026-12-16.0"
    assert sorted(p.name for p in kept.iterdir()) == ["here.parquet", "index.json"] and not old.exists()
    monkeypatch.setattr(building_map, "_box", lambda file: 1 / 0)
    assert building_map.outlines(*PLACE.values())[0] == near[:1]


def test_an_outdated_map_lacks_only_the_new_buildings():
    import single_buildings_training as t
    y = np.zeros(SHAPE, np.uint8)
    y[27, 62] = 1  # one pixel of the first house
    shapes = [house(100, 200, 60)] + [house(x, z, 20) for x in range(-400, 400, 50) for z in range(-400, 100, 50)]
    full, old = (d[0] for d in (building_map.draw(shapes, *PLACE.values(), SHAPE), t.without_new(shapes, y, *PLACE.values())))
    assert full[24:30, 60:66].all() and not old[20:34, 56:70].any()  # the whole house is gone, not only the pixel
    assert (old <= full).all() and 0.8 < old[40:].sum() / full[40:].sum() < 0.97  # and a few old ones as well
    assert not t.without_new([], y, *PLACE.values()).any()
