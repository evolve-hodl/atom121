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


def patch(rows, columns):
    m = np.zeros((N, N), bool)
    m[rows, columns] = True
    return m


def seen_lost(m):
    return known.kinds.Lost(np.where(m, 0.9, 0.1).astype(np.float32), np.ones((N, N), np.float32), 0.4, 0.6)


def with_our_trees(seen, outlines=(), marked=None, until=2026, listed=(), close=None, shown=None):
    """close: where the registers know a park nearby. Everywhere if it is left out. shown: what the images alone show."""
    facts = {"outlines": list(outlines), "listed": list(listed), "close": np.ones((N, N), bool) if close is None else close}
    return known.solar(facts, 2018, until, patch(0, slice(0, 0)) if marked is None else marked, 10, AREA, True, seen, shown)


def test_our_own_trees_find_parks_that_no_register_knows():
    seen = patch(slice(100, 150), slice(100, 200)) | patch(slice(100, 150), slice(204, 250)) | patch(slice(300, 306), slice(300, 308))  # two fields with a road in between, and 0.48 hectares
    new, s = with_our_trees(seen, marked=patch(slice(100, 110), slice(100, 200)))  # nobody else has to have marked it
    assert [(p["by"], p["name"], p["years"], p["mw"]) for p in s["parks"]] == [("model", None, [], None)] and s["beside"] == 0
    assert (new == seen & ~patch(slice(300, 306), slice(300, 308))).all() and s["parks"][0]["km2"] == pytest.approx(50 * 146 * 1e-4) and s["maybe"] == 0
    for rare in ({"until": 2024, "shown": seen}, {"close": patch(slice(151, 400), slice(0, 400))}):  # the registers cover the whole period, or no park is nearby: it is only mentioned
        new, s = with_our_trees(seen, **rare)
        assert not new.any() and s["parks"] == [] and s["maybe"] == pytest.approx(50 * 146 * 1e-4)
    assert with_our_trees(seen, close=patch(slice(149, 400), slice(0, 110)))[1]["maybe"] == 0  # a corner of it is near enough
    assert not known.solar({"outlines": [], "listed": []}, 2018, 2023, patch(0, slice(0, 0)), 10, AREA)[0].any()  # they did not judge


def test_a_field_that_the_images_alone_show_needs_no_neighbour():
    nowhere, large, edge = np.zeros((N, N), bool), patch(slice(0, 20), slice(0, 50)), patch(slice(0, 20), slice(0, 15))  # 10 hectares, 3 of them
    near, far = patch(slice(0, 10), slice(240, 250)), patch(slice(0, 10), slice(250, 260))  # 1,910 and 2,010 m away
    named = lambda shown, seen=large: with_our_trees(seen, close=nowhere, shown=shown)  # noqa: E731
    new, s = named(edge)
    assert (new == large).all() and [p["by"] for p in s["parks"]] == ["model"] and s["maybe"] == 0
    for less in (edge & ~patch(0, 0), None):  # one pixel less, or nobody looked at the images alone
        new, s = named(less)
        assert not new.any() and s["maybe"] == pytest.approx(0.1)
    for other, area in ((near, 0), (far, 0.01)):  # it is a neighbour for smaller ones
        new, s = named(large, large | other)
        assert new[other].all() == (area == 0) and s["maybe"] == pytest.approx(area)


def test_parks_nearby_count_also_outside_the_images(monkeypatch):
    west, south, east, north = satellite.bbox_around_point(PLACE["lat"], PLACE["lon"], PLACE["radius_km"])
    wide, high = (east - west) / 4000, (north - south) / 4000  # degrees for a metre
    ring = lambda x, y: np.array([[west + (x + a) * wide, south + (y + b) * high] for a, b in ((0, 0), (200, 0), (200, 200), (0, 200), (0, 0))])  # 200 x 200 m, metres from the corner
    inside = lambda box, x, y: box[0] < west + x * wide < box[2] and box[1] < south + y * high < box[3]
    pixel = lambda x, y: known._pixels([west + x * wide], [south + y * high], PLACE, (N, N))[0]
    at = {"outline": [(-1200, 2000)], "report": []}
    monkeypatch.setattr(solar_parks, "outlines", lambda box: [{"rings": [ring(*p)]} for p in at["outline"] if inside(box, *p)])
    monkeypatch.setattr(solar_parks, "without_outline", lambda box: [{"lon": west + x * wide, "lat": south + y * high} for x, y in at["report"] if inside(box, x, y)])
    close, (column, row) = known._close(PLACE, (N, N)), pixel(-1000, 2100)  # the park ends 1,000 m west of the images
    assert close[round(row)].argmin() == pytest.approx(column + 200, abs=2) and not close[:, 120:].any() and close[60, 10] and not close[10, 90]
    at["outline"], at["report"] = [], [(2000, 5500)]  # a point 1,500 m north of the images
    close, (column, row) = known._close(PLACE, (N, N)), pixel(2000, 5500)
    assert close[:, round(column)].argmin() == pytest.approx(row + 200, abs=2) and not close[70:].any()
    at["report"] = [(2000, 6500)]
    assert not known._close(PLACE, (N, N)).any()


def test_an_outline_that_ends_too_early_is_completed():
    park_, seen = park(slice(100, 200), slice(100, 200), [2020, 2021], plant=NAMED), patch(slice(100, 200), slice(180, 260))
    new, s = with_our_trees(seen, [park_], patch(slice(100, 200), slice(100, 300)), until=2023)
    assert [(p["name"], p["by"]) for p in s["parks"]] == [("Sunny Hill", "registers")] and s["parks"][0]["km2"] == pytest.approx(1.6)
    assert (new == patch(slice(100, 200), slice(100, 260))).all() and s["beside"] == pytest.approx(0.4)  # the rest next to it stays open


def test_an_old_park_is_not_new_because_our_trees_say_so():
    old, seen = park(slice(100, 200), slice(100, 200), [2016, 2016]), patch(slice(98, 260), slice(98, 202))
    new, s = with_our_trees(seen, [old])
    assert s["standing"] == 1 and not new[100:200, 100:200].any() and new[200:260, 98:202].all() and [p["by"] for p in s["parks"]] == ["model"]  # but what was added is


def test_a_report_still_gives_its_name_to_what_our_trees_see():
    seen = patch(slice(100, 200), slice(100, 200))
    new, s = with_our_trees(seen, listed=[report("Fields", 50.0, 2025, at=(150, 150))])
    assert [(p["name"], p["by"]) for p in s["parks"]] == [("Fields", "report")] and new.sum() == 100 * 100


def test_a_park_that_only_a_report_knows_is_a_neighbour_as_well():
    marked, seen, nowhere = patch(slice(100, 160), slice(0, 100)), patch(slice(100, 160), slice(290, 350)) | patch(slice(340, 390), slice(300, 350)), np.zeros((N, N), bool)
    parks = with_our_trees(seen, marked=marked, listed=[report("Fields", 50.0, 2025, at=(20, 130))], close=nowhere)[1]
    assert [(p["name"], round(p["km2"], 2)) for p in parks["parks"]] == [("Fields", 0.6), (None, 0.36)] and parks["maybe"] == pytest.approx(0.25)  # 1,900 m from its edge, and too far away
    assert with_our_trees(seen, marked=marked, close=nowhere)[1]["parks"] == []


def test_fields_of_a_park_can_lie_apart():
    first, second, third, far = (patch(slice(100, 160), slice(x, x + 60)) for x in (0, 90, 180, 271))  # two gaps of 300 m, then one of 310
    told = report("Fields", 50.0, 2025, at=(30, 130))
    new, s = with_our_trees(second | third | far, marked=first, listed=[told])
    assert [(p["name"], p["by"], round(p["km2"], 2)) for p in s["parks"]] == [("Fields", "report", 1.08), (None, "model", 0.36)] and s["alone"] == pytest.approx(1.08)
    assert (new == first | second | third | far).all() and s["maybe"] == 0
    parks = with_our_trees(second | third | far, marked=first, listed=[told | {"mw": 10.0}])[1]["parks"]  # room for 80 hectares at most
    assert [(p["name"], round(p["km2"], 2)) for p in parks] == [("Fields", 0.72), (None, 0.36), (None, 0.36)]
    assert [round(p["km2"], 2) for p in with_our_trees(first | second | third | far)[1]["parks"]] == [1.08, 0.36]  # nobody knows a name
    between = patch(slice(100, 160), slice(81, 150))
    two = with_our_trees(between, marked=first | third, listed=[told, report("Others", 90.0, 2025, at=(210, 130))])[1]["parks"]
    assert {p["name"]: round(p["km2"], 2) for p in two} == {"Fields": round(.36 + .41, 2), "Others": 0.36}  # the closer one gets it


def test_our_own_trees_look_for_lost_forest_after_the_last_year_of_the_map():
    year, trees = np.zeros((N, N), np.int16), patch(slice(0, 300), slice(0, N))
    year[100:150, 100:200], year[0:10, 0:10] = 2024, 2010
    seen = seen_lost(patch(slice(90, 170), slice(90, 210)) | patch(slice(290, 310), slice(300, 310)) | patch(slice(290, 305), slice(100, 104)) | patch(slice(0, 10), slice(0, 10)))
    facts = {"forest": (year, trees), "cause": None}
    lost, w = known.woods(facts, 2018, 2026, AREA, seen)
    beside = patch(slice(90, 170), slice(90, 210)) & ~patch(slice(100, 150), slice(100, 200))  # what the map knows is not counted twice
    late = patch(slice(290, 300), slice(300, 310))  # only where trees stood, and the third area is too small there
    assert (lost == (year == 2024) | beside | late).all() and w["own"] == pytest.approx((beside | late).sum() * 1e-4)
    assert (w["first"], w["last"]) == (2019, 2025) and w["km2"] == pytest.approx(0.5) and sum(w["by_year"]) == pytest.approx(0.51)  # numbers of the map stay those of the map
    assert known.woods(facts, 2018, 2025, AREA, seen)[1]["own"] is None  # up to there the map is better
    assert known.woods(facts, 2018, 2026, AREA)[1]["own"] is None and known.woods(facts, 2018, 2026, AREA, seen_lost(patch(0, slice(0, 0))))[1]["own"] == 0  # not asked, nothing found
    cloudy = seen._replace(clear=np.ones((N, N), np.float32) - patch(slice(0, 150), slice(0, N)))
    assert w["hidden"] == 0 and known.woods(facts, 2018, 2026, AREA, cloudy)[1]["hidden"] == pytest.approx(100 * (150 * N - 50 * 100 - 100) / (300 * N - 50 * 100 - 100))  # share of the forest that still stood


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

def measure(monkeypatch, tmp_path, facts, period=(2018, 2023), sensor="sentinel2", metres=10, own=None):
    def found(place, since, until, keep=False):
        p = np.zeros((N, N), np.float32)
        p[100:200, 100:240] = 0.9
        return {"p": p, "threshold": 0.5, "before": ["2018-07-01"], "after": ["2023-07-02"], "change": 2023, "night": None, "unread": [], "network": False, "kinds": own} if since >= 2017 else None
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
    return {"forest": (year, trees), "cause": np.full((N, N), 4, np.uint8), "unread": [], "outlines": [park(slice(100, 200), slice(100, 200), [2020, 2021], plant=NAMED)], "listed": [], "close": np.ones((N, N), bool)}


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


def test_a_measurement_shows_what_our_own_trees_see(monkeypatch, tmp_path):
    facts, own = some_facts(), {"solar": patch(slice(0, 20), slice(0, 50)), "lost": seen_lost(patch(slice(370, 400), slice(0, 100)))}
    without = measure(monkeypatch, tmp_path, facts, (2018, 2026))
    r = measure(monkeypatch, tmp_path, facts, (2018, 2026), own=own)
    assert r["changed"]["forest_lost"] == pytest.approx(without["changed"]["forest_lost"] + 0.3) and r["changed"]["new_solar"] == pytest.approx(without["changed"]["new_solar"] + 0.1)
    assert r["changed"]["newly_built"] == pytest.approx(without["changed"]["newly_built"]) and [p["by"] for p in r["known"]["solar"]["parks"]] == ["registers", "model"]
    f = r["known"]["forest"]
    assert f["own"] == pytest.approx(0.3) and [(q["label"], round(q["km2"], 2)) for q in f["legend"]] == [("2001 to 2018", 0.4), ("2019 to 2025", 2.0), ("After 2025, seen in the images", 0.3)]
    assert r["images"][point.LOSS] != without["images"][point.LOSS] and r["images"]["Change"] != without["images"]["Change"]
    assert "kinds" not in r["combined"]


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
