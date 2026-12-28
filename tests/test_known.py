"""Checks for atom/known.py and the two map readers behind it: which solar parks are new, how much forest was lost, and that nothing stops the measurement.
No internet: the forest maps are small files made here, the solar parks come from the file of the app or are made up."""
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from atom import cache, known, point  # noqa: E402
from atom.analysis import change_map  # noqa: E402
from atom.sources import forest, satellite, solar_parks  # noqa: E402

PLACE = {"lat": 48.0, "lon": 11.0, "radius_km": 2, "ground": "normal"}
N, AREA = 400, 16.0


# ---------------------------------------------------------------- forest

@pytest.mark.parametrize("bbox, names", [
    ((11.0, 48.0, 11.1, 48.1), ["50N_010E"]), ((-60.1, -3.2, -60.0, -3.1), ["00N_070W"]), ((9.95, 49.95, 10.05, 50.05), ["50N_000E", "50N_010E", "60N_000E", "60N_010E"]),
    ((-0.05, -0.05, 0.05, 0.05), ["00N_010W", "00N_000E", "10N_010W", "10N_000E"]), ((150.0, -35.0, 150.1, -34.9), ["30S_150E"]), ((20.0, 40.0, 20.1, 40.1), ["50N_020E"]),
    ((0.0, -79.0, 0.1, -78.9), [])])
def test_files_that_a_box_touches(bbox, names):
    assert forest.tiles(bbox) == names


def write(path, values, west, north, step, nodata=None):
    with rasterio.open(path, "w", driver="GTiff", width=values.shape[1], height=values.shape[0], count=1, dtype="uint8", crs="EPSG:4326", transform=from_origin(west, north, step, step), nodata=nodata) as f:
        f.write(values, 1)


@pytest.mark.parametrize("nodata", [None, 0])
def test_values_are_read_as_they_are(tmp_path, nodata):
    v = np.zeros((4, 4), np.uint8)
    v[1, 2], v[3, 0] = 7, 25
    write(tmp_path / "a.tif", v, 10, 50, 0.1, nodata)
    lon, lat = np.array([[10.25, 10.35, 10.05, 9.95, 10.05]]), np.array([[49.85, 49.85, 49.65, 49.85, 50.05]])
    assert forest._read(str(tmp_path / "a.tif"), lon, lat).tolist() == [[7, 0, 25, 0, 0]]  # nothing stays nothing, outside is nothing as well
    assert forest._read(str(tmp_path / "a.tif"), lon + 50, lat).tolist() == [[0] * 5]


@pytest.fixture
def maps(monkeypatch, tmp_path):
    """A forest in the west of the place. Its north was lost in 2005, its south in 2020. The cause changes from north to south."""
    step, n = 0.00014, 400  # a little larger than the place
    west, north = PLACE["lon"] - n / 2 * step, PLACE["lat"] + n / 2 * step
    year, cover = np.zeros((n, n), np.uint8), np.zeros((n, n), np.uint8)
    cover[:, :200] = 80
    cover[:, 200:] = forest.COVER - 1  # not dense enough to count
    year[:150], year[250:] = 5, 20
    causes = np.full((4, 4), 255, np.uint8)
    causes[0], causes[3] = 5, 4
    write(tmp_path / "lossyear.tif", year, west, north, step)
    write(tmp_path / "treecover2000.tif", cover, west, north, step)
    write(tmp_path / "cause.tif", causes, west, north, 100 * step)
    monkeypatch.setattr(forest, "MAP", str(tmp_path / "{layer}.tif"))
    monkeypatch.setattr(forest, "CAUSE_MAP", str(tmp_path / "cause.tif"))
    monkeypatch.setattr(satellite, "retry_read", lambda f, *a, **k: f(*a, **k))
    monkeypatch.setattr(cache, "CACHE_FOLDER", tmp_path / "cache")
    return tmp_path


def test_forest_loss_of_a_place(maps):
    facts = known.load(PLACE, (N, N))
    year, trees = facts["forest"]
    assert facts["unread"] == [] and set(np.unique(year)) == {0, 2005, 2020}
    assert year[:, 300:].max() == 0  # where hardly any trees stood, nothing can be lost
    lost, w = known.woods(facts, 2018, 2023, AREA)
    assert not lost[: N // 2].any() and lost[-60:, :150].mean() > 0.95  # the south only
    assert (w["first"], w["last"], w["from"]) == (2019, 2023, 2001) and w["causes"] == [["logging", 100]]
    assert w["by_year"][2020 - 2001] == pytest.approx(w["km2"]) and sum(v > 0 for v in w["by_year"]) == 2 and len(w["by_year"]) == 25
    assert w["share"] == pytest.approx(100 * w["km2"] / (trees.mean() * AREA)) and w["forest"] == pytest.approx(100 * trees.mean())
    assert known.woods(facts, 2003, 2006, AREA)[1]["causes"] == [["wildfire", 100]]


def test_years_outside_the_forest_map(maps):
    facts = known.load(PLACE, (N, N))
    lost, w = known.woods(facts, 1990, 1999, AREA)
    assert not lost.any() and w["first"] is None and w["km2"] == 0
    assert known.woods(facts, 1990, 2010, AREA)[1]["first"] == 2001 and known.woods(facts, 2019, 2026, AREA)[1]["last"] == forest.LAST
    lost, w = known.woods(facts, 2004, 2005, AREA)
    assert (w["first"], w["last"]) == (2005, 2005) and lost.any()
    assert not known.woods(facts, 2005, 2006, AREA)[0].any()  # the first year itself lies before the period


def test_the_forest_map_is_kept(maps, monkeypatch):
    first = known.load(PLACE, (N, N))
    monkeypatch.setattr(forest, "_read", lambda *a: pytest.fail("it is in the cache"))
    again = known.load(PLACE, (N, N))
    assert all((a == b).all() for a, b in zip([*first["forest"], first["cause"]], [*again["forest"], again["cause"]]))


def test_a_map_that_cannot_be_read_is_named(maps):
    (maps / "cause.tif").unlink()
    facts = known.load(PLACE, (N, N))
    assert facts["unread"] == ["cause"] and known.woods(facts, 2018, 2023, AREA)[1]["causes"] == []
    (maps / "lossyear.tif").unlink()
    facts = known.load(PLACE | {"radius_km": 3}, (N, N))  # another place, so nothing is kept
    assert "forest" in facts["unread"] and known.woods(facts, 2018, 2023, AREA) == (None, None)


def test_a_map_that_takes_too_long_is_left_out(maps, monkeypatch):
    go = threading.Event()
    monkeypatch.setattr(known, "PATIENCE", 0.05)
    monkeypatch.setattr(forest, "cause", lambda *a: go.wait(20))
    try:
        known.load(PLACE, (N, N))  # may be too slow for the forest as well, but then it is in the cache
        assert "cause" in known.load(PLACE, (N, N))["unread"]
    finally:
        go.set()


def test_no_word_about_forest_where_there_is_none():
    bare = {"forest": (np.zeros((N, N), np.int16), np.zeros((N, N), bool)), "cause": None}
    assert known.woods(bare, 2018, 2023, AREA) == (None, None)


# ---------------------------------------------------------------- solar parks

@pytest.mark.parametrize("years, since, until, new", [
    ([2020, 2021], 2018, 2023, True), ([2017, 2020, 2021], 2018, 2023, None), ([2018, 2020, 2021], 2018, 2023, True), ([2018, 2019], 2018, 2023, None), ([2023, 2024], 2018, 2023, None),
    ([2016, 2017], 2018, 2023, False), ([2016, 2017, 2020], 2018, 2023, False), ([2020], 2018, 2023, None), ([], 2018, 2023, None), ([2018, 2018, 2019], 2018, 2023, None),
    ([2017, 2017], 2015, 2020, None), ([2017, 2016, 2016], 2015, 2020, True), ([2017, 2017], 2016, 2017, None), ([2024, 2024], 2018, 2023, None), ([2018, 2018], 2017, 2018, True)])
def test_at_least_two_registers_have_to_agree(years, since, until, new):
    assert known.is_new(years, since, until) is new


def park(rows, columns, years, number=1, plant=None, km2=1.0):
    m = np.zeros((N, N), bool)
    m[rows, columns] = True
    return {"mask": m, "years": years, "park": number, "park_km2": km2, "plant": plant}


NAMED = {"name": "Sunny Hill", "mw": 50.0, "year": 2020, "building": False}


def solar(outlines, marked=None, since=2018, until=2023, listed=()):
    return known.solar({"outlines": outlines, "listed": list(listed)}, since, until, np.zeros((N, N), bool) if marked is None else marked, 10, AREA)


def test_a_park_that_two_registers_call_new_counts_as_a_whole():
    o = park(slice(100, 200), slice(100, 200), [2020, 2021], plant=NAMED)
    marked = np.zeros((N, N), bool)
    marked[195:205, 100:200] = True  # half of it lies in the park, the other half next to it
    marked[300:310] = True  # far away
    new, s = solar([o], marked)
    assert new.sum() == 100 * 105 and not new[300:310].any()
    assert s["parks"] == [{"name": "Sunny Hill", "mw": 50.0, "years": [2020, 2021], "km2": pytest.approx(1.05), "building": False, "by": "registers"}]
    assert s["standing"] == 0 and s["beside"] == 0


def test_new_land_that_touches_a_park_is_mentioned_but_not_counted():
    marked = np.zeros((N, N), bool)
    marked[100:200, 200:240], marked[300:310, 300:310] = True, True
    new, s = solar([park(slice(100, 200), slice(100, 200), [2020, 2021])], marked)
    assert new[100:200, 200:205].all() and not new[100:200, 206:].any()  # only the edge, 50 m
    assert s["beside"] == pytest.approx(0.35)


def test_an_open_year_needs_the_eyes_of_the_models():
    o = park(slice(100, 200), slice(100, 200), [2020, 2024])
    marked = np.zeros((N, N), bool)
    marked[100:130, 100:200] = True  # less than a third
    new, s = solar([o], marked)
    assert not new.any() and s["parks"] == [] and s["standing"] == 1
    marked[100:140, 100:200] = True
    new, s = solar([o], marked)
    assert (new == marked).all() and s["parks"][0]["by"] == "outline" and s["parks"][0]["years"] == [2020, 2024]


def test_an_old_park_stays_out_even_if_the_models_mark_it():
    marked = np.zeros((N, N), bool)
    marked[100:200, 100:200] = True
    new, s = solar([park(slice(100, 200), slice(100, 200), [2016, 2017])], marked)
    assert not new.any() and s["parks"] == [] and s["standing"] == 1


def test_several_outlines_of_one_park():
    big, small, other = park(slice(100, 200), slice(100, 200), [2020, 2020], plant=NAMED), park(slice(210, 230), slice(100, 200), [2022, 2022], plant=NAMED | {"name": "Edge"}), park(slice(0, 20), slice(0, 20), [2021, 2021], 2)
    new, s = solar([small, big, other, park(slice(240, 260), slice(100, 200), [2015, 2016])])
    assert [p["name"] for p in s["parks"]] == ["Sunny Hill", None] and s["parks"][0]["years"] == [2020, 2022]
    assert s["standing"] == 0  # its old part belongs to the same park
    assert sum(p["km2"] for p in s["parks"]) == pytest.approx(new.mean() * AREA)


def report(name, mw, year, building=False, at=(0, 0)):
    return {"name": name, "mw": mw, "year": year, "building": building, "lon": 0.0, "lat": 0.0, "at": np.array(at, float)}


def test_parks_without_an_outline_are_listed_if_they_fit_the_period():
    made = [report("before", 5.0, 2017), report("small", 5.0, 2020), report("large", 90.0, 2023), report("later", 5.0, 2025), report("site", None, None, True), report("unknown", 9.0, None)]
    new, s = solar([], listed=made)
    assert [p["name"] for p in s["listed"]] == ["large", "small", "site"] and s["listed"][0] == {"name": "large", "mw": 90.0, "year": 2023, "building": False} and not new.any()


def test_a_report_names_the_marked_land_at_its_point():
    marked = np.zeros((N, N), bool)
    marked[100:200, 100:200], marked[100:200, 204:250], marked[300:310, 300:310] = True, True, True  # two fields with a road in between, and something small
    new, s = solar([], marked, until=2026, listed=[report("Fields", 80.0, 2025, at=(90, 150)), report("Same place", 60.0, None, True, at=(150, 150)), report("Too large", 100.0, 2025, at=(305, 305)), report("Too far", 3.0, 2025, at=(340, 305))])
    assert new[100:200, 100:200].all() and new[100:200, 204:250].all() and not new[:, 200:204].any() and not new[300:310].any()
    assert s["parks"] == [{"name": "Fields", "mw": 80.0, "years": [2025], "km2": pytest.approx(1.46), "building": False, "by": "report"}]
    assert [p["name"] for p in s["listed"]] == ["Too large", "Same place", "Too far"]  # one patch, one name
    new, s = solar([], marked, until=2026, listed=[report("Twin", 60.0, 2025, at=(90, 150)), report("Twin", 1.0, 2025, at=(305, 305))])
    assert len(s["parks"]) == 2 and sum(p["km2"] for p in s["parks"]) == pytest.approx(new.mean() * AREA)  # two parks can have the same name
    new, s = solar([], marked, until=2026, listed=[report("Site", None, None, True, at=(305, 305))])
    assert new.sum() == 100 and s["parks"][0]["building"] and s["parks"][0]["years"] == []


def test_reports_give_no_name_to_what_older_models_mark(monkeypatch, tmp_path):
    marked = np.zeros((N, N), bool)
    marked[100:200, 100:200] = True
    told = report("Fields", 50.0, 2022, at=(150, 150))
    new, s = known.solar({"outlines": [], "listed": [told]}, 2018, 2023, marked, 10, AREA, by_report=False)
    assert not new.any() and s["parks"] == [] and [p["name"] for p in s["listed"]] == ["Fields"]
    facts = some_facts() | {"outlines": [], "listed": [told]}
    assert [p["name"] for p in measure(monkeypatch, tmp_path, facts)["known"]["solar"]["parks"]] == ["Fields"]
    monkeypatch.setattr(point, "_combined", lambda *a: None)  # no clear images, for example
    r = measure(monkeypatch, tmp_path, facts)
    assert r["known"]["solar"]["parks"] == [] and len(r["known"]["solar"]["listed"]) == 1 and "new_solar" not in r["changed"]


def test_an_outline_comes_before_a_report():
    marked = np.zeros((N, N), bool)
    marked[100:200, 100:200] = True
    again = report("Again", 50.0, 2021, at=(210, 150))
    new, s = solar([park(slice(100, 200), slice(100, 200), [2020, 2021], plant=NAMED)], marked, listed=[again])
    assert [p["name"] for p in s["parks"]] == ["Sunny Hill"] and s["listed"] == [] and new.sum() == 100 * 100
    marked = np.roll(marked, 110, 1)  # an extension of an old park
    new, s = solar([park(slice(100, 200), slice(100, 200), [2016, 2016], plant=NAMED)], marked, listed=[again])
    assert [(p["name"], p["by"]) for p in s["parks"]] == [("Again", "report")] and s["standing"] == 1 and new.sum() == 100 * 100


@pytest.mark.parametrize("mw, away, hectares, found", [(3, 150, 4, True), (3, 250, 4, False), (100, 700, 150, True), (100, 900, 150, False), (100, 100, 15, False), (3, 100, 0.8, False), (3, 100, 30, False), (None, 150, 4, True), (None, 250, 4, False)])
def test_distance_and_size_have_to_fit_the_power(mw, away, hectares, found):
    side = round(np.sqrt(hectares * 100))
    marked = np.zeros((N, N), bool)
    marked[200 - side // 2:200 - side // 2 + side, 150:150 + side] = True
    s = solar([], marked, until=2026, listed=[report("A", mw, 2025, at=(150 - away / 10, 200))])[1]
    assert bool(s["parks"]) is found and bool(s["listed"]) is not found


def test_an_outline_lands_on_the_right_pixels():
    s, w, n, e = 48.0, 11.0, 48.005, 11.01  # north-east of the centre
    ring = np.array([[w, s], [e, s], [e, n], [w, n], [w, s]])
    hole = np.array([[w + .004, s + .002], [w + .006, s + .002], [w + .006, s + .003], [w + .004, s + .003], [w + .004, s + .002]])
    m = known._draw([ring, hole], PLACE, (N, N))
    r, c = np.argwhere(m).min(0), np.argwhere(m).max(0)
    assert abs(r[0] - (200 - 55.6)) < 4 and abs(c[0] - 200) < 4 and abs(r[1] - 200) < 4 and abs(c[1] - (200 + 74.6)) < 4  # 0.005 degrees are 556 m, 0.01 are 746 m
    assert not m[200 - 28, 200 + 37] and m.mean() * AREA == pytest.approx(0.556 * 0.746 * 0.96, rel=0.03)


# ---------------------------------------------------------------- the file of the app

def test_the_file_holds_together():
    f = solar_parks._file()
    n, plants = len(f["west"]), len(f["plant_name"])
    assert n > 60_000 and plants > 20_000 and f["name"].max() < plants and (f["west"] <= f["east"]).all() and (f["south"] <= f["north"]).all()
    assert (np.diff(f["ring_owner"]) >= 0).all() and np.unique(f["ring_owner"]).size == n and f["ring_points"].min() >= 4
    assert f["ring_points"].sum(dtype=np.int64) == len(f["dx"]) == len(f["dy"])
    assert f["year"].shape == (3, n) and ((f["year"] > 0).sum(0) >= 1).all() and int(f["year"].max()) + 1950 <= 2030  # some phases are still being built
    assert not any(q.lower().endswith((" solar farm", " solar project")) for q in f["plant_name"])


def test_a_known_park_is_found_where_it_stands():
    """Weesow-Willmersdorf near Berlin, the largest one of its country when it was built in 2020"""
    found = solar_parks.outlines((13.66, 52.63, 13.73, 52.67))
    named = [o for o in found if o["plant"] and o["plant"]["name"] == "Weesow-Willmersdorf"]
    assert named and named[0]["plant"]["mw"] == pytest.approx(187, abs=1)
    north = [o["rings"][0][:, 1].max() > 52.657 for o in named]  # a small field that stood there before
    assert [known.is_new(o["years"], 2018, 2023) for o, old in zip(named, north) if old] == [None] and any(known.is_new(o["years"], 2018, 2023) for o in named)
    for o in named:
        lon, lat = np.concatenate(o["rings"]).T
        assert 13.66 < lon.min() < lon.max() < 13.73 and 52.63 < lat.min() < lat.max() < 52.67 and (o["rings"][0][0] == o["rings"][0][-1]).all()
    assert solar_parks.outlines((-30.0, 40.0, -29.9, 40.1)) == [] == solar_parks.without_outline((-30.0, 40.0, -29.9, 40.1))  # open sea


def test_without_the_file_the_app_goes_on(monkeypatch, tmp_path):
    solar_parks._file.cache_clear()
    monkeypatch.setattr(solar_parks, "FILE", tmp_path / "none.npz")
    try:
        assert solar_parks.outlines((13.66, 52.63, 13.73, 52.67)) == [] == solar_parks.without_outline((13.66, 52.63, 13.73, 52.67))
    finally:
        solar_parks._file.cache_clear()


# ---------------------------------------------------------------- in a measurement

def measure(monkeypatch, tmp_path, facts, period=(2018, 2023), sensor="sentinel2", metres=10):
    def found(place, since, until, keep=False):
        p = np.zeros((N, N), np.float32)
        p[100:200, 100:240] = 0.9
        return {"p": p, "threshold": 0.5, "before": ["2018-07-01"], "after": ["2023-07-02"], "change": 2023, "night": None, "unread": [], "network": False} if since >= 2017 else None
    monkeypatch.setattr(point, "IMAGES", tmp_path)
    monkeypatch.setattr(point.model, "FOLDER", tmp_path)
    monkeypatch.setattr(point.combined, "new_construction", found)
    monkeypatch.setattr(point.second_opinion, "covered_years", lambda *a: None)
    monkeypatch.setattr(point.known, "load", facts if callable(facts) else lambda place, shape: facts)
    monkeypatch.setattr(point, "_sharp_new_buildings", lambda *a: None)
    green, bare = np.full((N, N), 0.05, np.float32), np.full((N, N), 0.2, np.float32)
    bands = [dict(zip(point.model.BANDS, (green, green, green, b, bare, green))) for b in (np.full((N, N), 0.4, np.float32), np.full((N, N), 0.1, np.float32))]
    made = [{"bands": b, "meta": {"date": d, "id": d, "sensor": sensor, "resolution_m": metres, "valid_share": 1.0}} for b, d in zip(bands, ("2018-07-01", "2023-07-02"))]
    return point.evaluate(PLACE, ([made[0]], [made[1]]), period)


def some_facts():
    year, trees = np.zeros((N, N), np.int16), np.zeros((N, N), bool)
    trees[300:], year[300:350], year[350:360] = True, 2021, 2010
    return {"forest": (year, trees), "cause": np.full((N, N), 4, np.uint8), "unread": [], "outlines": [park(slice(100, 200), slice(100, 200), [2020, 2021], plant=NAMED)], "listed": []}


def test_a_measurement_names_the_park_and_counts_the_forest(monkeypatch, tmp_path):
    r = measure(monkeypatch, tmp_path, some_facts())
    c = r["changed"]
    assert list(c)[0] == "forest_lost" and c["new_solar"] == pytest.approx(1.05) and c["newly_built"] == pytest.approx(0.35) and c["forest_lost"] == pytest.approx(2.0)
    assert r["known"]["solar"]["parks"][0]["name"] == "Sunny Hill" and r["known"]["solar"]["beside"] == pytest.approx(0.35)
    assert r["known"]["forest"]["causes"] == [["logging", 100]] and r["known"]["unread"] == []
    assert [q["label"] for q in r["known"]["forest"]["legend"]] == ["2001 to 2018", "2019 to 2023"] and point.LOSS in r["images"]
    without = measure(monkeypatch, tmp_path, None)
    assert "new_solar" not in without["changed"] and "forest_lost" not in without["changed"] and without["known"] is None
    assert without["changed"]["newly_built"] == pytest.approx(c["new_solar"] + c["newly_built"])  # the same land, only with a name
    assert without["images"]["Change"] != r["images"]["Change"]


def test_years_before_sentinel(monkeypatch, tmp_path):
    r = measure(monkeypatch, tmp_path, some_facts(), (1995, 2010), "landsat", 30)
    assert r["combined"] is None and "new_solar" not in r["changed"] and r["known"]["solar"]["parks"] == []
    f = r["known"]["forest"]
    assert (f["first"], f["last"]) == (2001, 2010) and r["changed"]["forest_lost"] == pytest.approx(f["km2"]) == pytest.approx(0.4)
    assert [q["label"] for q in f["legend"]] == ["2001 to 2010", "2011 to 2025"]


def test_a_failing_source_does_not_stop_the_measurement(monkeypatch, tmp_path):
    def broken(place, shape):
        raise OSError("no connection")
    r = measure(monkeypatch, tmp_path, broken)
    assert r["known"] is None and r["changed"]["newly_built"] == pytest.approx(1.4)


def test_single_months_do_not_ask_for_years(monkeypatch, tmp_path):
    r = measure(monkeypatch, tmp_path, lambda *a: pytest.fail("there is no period"), None)
    assert r["known"] is None


def test_every_class_has_a_colour_and_a_name():
    assert set(change_map.COLORS) == set(change_map.COLOR_NAMES) and len(set(change_map.COLORS.values())) == len(change_map.COLORS)
