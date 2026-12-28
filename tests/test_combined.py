"""Checks for atom/combined.py: what the model sees, how the trees are read, and that missing data never stops it. No internet, no weights needed."""
import datetime as dt
import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent.parent / "training")]
import place_scores  # noqa: E402
from atom import combined as c  # noqa: E402
from atom.sources import night_lights, satellite  # noqa: E402


def image(value=0.1, n=64):
    x = np.full((6, n, n), value, np.float32)
    x[3] += 0.2
    return x


def test_order_and_number_of_layers():
    x = c.layers(image(), image(0.3), np.zeros(7), c.night(None, None, 50, (64, 64)), c.change(None, (64, 64)))
    assert x.shape == (sum(c.GROUPS.values()), 64, 64)
    assert np.isnan(x[-7:]).all() and np.isfinite(x[:-7]).all()


def test_colours_see_the_change_and_survive_gaps():
    a, b = image(), image()
    b[:, 20:40, 20:40] += 0.2
    b[:, :5] = np.nan
    x = c.colours(a, b)
    assert np.isfinite(x).all()
    change = x[22:33]  # over 30 m
    assert change[0, 30, 30] == pytest.approx(0.2, abs=1e-5) and change[0, 50, 50] == pytest.approx(0, abs=1e-6)


def test_light_shifts_the_seasons_of_the_southern_hemisphere():
    north, south = (c.light((50, 150), (52, 160), "2018-07-01", "2023-07-03", lat) for lat in (40, -40))
    assert north[2] == 2 and north[4] == pytest.approx(-south[4], abs=0.02)
    assert north[6] == pytest.approx(1, abs=0.01)  # both images from the same time of the year


@pytest.mark.parametrize("lat, day, elevation, azimuth", [(31.5381, "2018-07-16", 70.2, 115.0), (31.5381, "2023-07-25", 69.1, 118.8)])
def test_sun_position_agrees_with_the_image_data(lat, day, elevation, azimuth):
    e, a = place_scores.sun_position(lat, day)
    assert abs(e - elevation) < 2.5 and abs(a - azimuth) < 6


def test_night_light_is_read_at_the_right_pixel():
    n = 2 * night_lights.HALF + 1
    boxes = np.zeros((2, n, n), np.float32)
    boxes[1, 0, 0] = 100  # brighter in the north-west corner only
    v = c.night(boxes, (6.0, 6.0), 0, (256, 256))
    assert np.allclose(v[0], 0) and v[1].max() == 0  # the corner lies outside the window
    assert np.allclose(v[3], np.log1p(100) / n ** 2)  # but it belongs to the surroundings
    boxes[1] = np.arange(n)[:, None]  # brighter towards the south
    v = c.night(boxes, (6.0, 6.0), 0, (256, 256))
    assert v[1, -1, 0] > v[1, 0, 0]
    assert np.isnan(c.night(np.full_like(boxes, np.nan), (6.0, 6.0), 0, (8, 8))).all()


def test_a_larger_area_gets_a_larger_night_box():
    assert c._night_box(1.28, 40) == night_lights.HALF
    assert c._night_box(5, 60) > c._night_box(5, 0) > night_lights.HALF


def test_change_ignores_gaps():
    v = np.full((16, 16), 0.3, np.float32)
    v[0, 0] = np.nan
    x = c.change(v, (64, 64))
    assert np.isnan(x[:, 0, 0]).all() and np.allclose(x[1:, 5, 5], 0.3, atol=1e-5)


def tree():
    """One tree with two questions: layer 0 > 0.5? layer 1 > 0.5? Only two times yes means new."""
    return {"feature": np.array([[0, 1]], np.int16), "border": np.array([[0.5, 0.5]], np.float32), "leaf": np.array([[-3, -3, -3, 3]], np.float32), "bias": np.float32(0)}


def test_trees_and_missing_values():
    x = np.array([[0, 1, 0, 1, np.nan], [0, 0, 1, 1, 1]], np.float32)
    assert (c.judge(x, tree()) > 0.5).tolist() == [False, False, False, True, False]


def test_both_verdicts_at_once_are_the_same_as_two_passes():
    dice = np.random.default_rng(0)
    trees = {"feature": dice.integers(0, 8, (50, 6)).astype(np.int16), "border": dice.normal(size=(50, 6)).astype(np.float32),
             "leaf": dice.normal(size=(50, 64)).astype(np.float32), "bias": np.float32(0.1)}
    x = dice.normal(size=(8, 1000)).astype(np.float32)
    x[:, ::7] = np.nan
    without = np.where(np.arange(8)[:, None] < 5, x, np.nan)
    assert (c.judge(x, trees, 3) == np.stack([c.judge(x, trees), c.judge(without, trees)])).all()


class Listener:
    """In the place of kinds.Panel: two more judges, who only repeat the first two layers. Remembers what it hears about every image pair."""

    def __init__(self):
        self.heard = []

    def questions(self, x):
        return [(k, lambda part, k=k: x[k].ravel()[part]) for k in range(2)]

    def listen(self, answers, seen):
        self.heard.append((answers, seen))

    def areas(self):
        return {"solar": self.heard[-1][0][0] > 0.5, "lost": None}


def test_a_large_area_is_judged_in_parts(monkeypatch):
    x, ok = np.random.default_rng(0).random((2, 2, 50, 70), np.float32), np.ones((2, 50, 70), bool)
    ok[1, :9] = False
    first, second = Listener(), Listener()
    whole = c._maps(x, ok, [tree(), tree()], 1, first)
    monkeypatch.setattr(c, "ROWS", 64)
    monkeypatch.setattr(c, "MOST", 300)
    parts = c._maps(iter(x), ok, [tree(), tree()], 1, second)  # the pairs can also be made one after the other
    assert len(whole) == 2 and all((a == b).all() for a, b in zip(whole, parts))
    for heard in (first.heard, second.heard):
        assert all((answers == pair).all() and (seen == visible).all() for (answers, seen), pair, visible in zip(heard, x, ok, strict=True))


def test_every_pixel_counts_only_the_pairs_that_show_it():
    new, old = np.ones((2, 40, 40), np.float32), np.zeros((2, 40, 40), np.float32)
    cloud, clear = np.zeros((40, 40), bool), np.ones((40, 40), bool)
    cloud[:, 20:] = True  # the second pair is only clear on the right
    nowhere = np.zeros((40, 40), bool)
    p = c.probability([new, old], [clear, cloud], [tree()])
    assert p[20, 5] > 0.9 and p[20, 35] == pytest.approx(0.5, abs=0.02)
    assert np.isnan(c.probability([new], [nowhere], [tree()])).all()


def scene(day, clouds, name=""):
    return types.SimpleNamespace(id=name or day, datetime=dt.datetime.fromisoformat(day), properties={"eo:cloud_cover": clouds})


def test_scenes_of_the_same_season_come_first():
    first = [scene("2018-01-10", 0), scene("2018-07-01", 3)]
    last = [scene("2023-07-05", 2), scene("2023-01-20", 30), scene("2023-10-01", 1)]
    a, b = satellite.same_season([first, last], 50)
    assert a[0].id == "2018-07-01" and b[0].id == "2023-07-05"


def test_the_last_complete_year_of_night_light_stands_in(monkeypatch):
    monkeypatch.setattr(night_lights, "_monthly_files", lambda y: tuple("x" * (12 if y <= 2024 else 6 if y == 2025 else 0)))
    monkeypatch.setattr(night_lights, "_around", lambda f, lat, lon, half: np.ones((2 * half + 1,) * 2, np.float32))
    monkeypatch.setattr(night_lights.cache, "_path", lambda *a: types.SimpleNamespace(exists=lambda: False, write_bytes=None))
    monkeypatch.setattr(np, "savez_compressed", lambda *a, **k: None)
    assert night_lights.two_years(10, 20, 2018, 2026)[2] == (2018, 2024)
    assert night_lights.two_years(10, 20, 2024, 2026) is None


def test_nothing_without_weights_or_before_sentinel(monkeypatch, tmp_path):
    place = {"lat": 10, "lon": 20, "radius_km": 1}
    assert c.new_construction(place, 2010, 2020) is None
    monkeypatch.setattr(c.model, "FOLDER", tmp_path)
    assert c.new_construction(place, 2018, 2023) is None


def test_thresholds_and_trees_of_different_trainings_are_not_mixed(monkeypatch, tmp_path):
    monkeypatch.setattr(c.model, "FOLDER", tmp_path)
    trees, info = tmp_path / f"{c.NAME}.npz", tmp_path / f"{c.NAME}.json"
    trees.write_bytes(b"new trees")
    info.write_text('{"threshold": 0.9}')
    assert c.available()  # files from before this check
    info.write_text('{"threshold": 0.9, "trees": "%s"}' % c.fingerprint())
    assert c.available()
    trees.write_bytes(b"old trees")
    assert not c.available()


PLACE = {"lat": 10, "lon": 20, "radius_km": 0.32}


def ready(monkeypatch, folder, trees=None):
    """A model of one tree and one image pair."""
    (folder / f"{c.NAME}.json").write_text('{"threshold": 0.5, "threshold_running_year": 0.4, "threshold_without_change": 0.3}')
    monkeypatch.setattr(c.model, "FOLDER", folder)
    monkeypatch.setattr(c, "available", lambda: True)
    monkeypatch.setattr(c, "_trees", lambda: [trees or tree()])
    made = [{"bands": dict(zip(c.model.BANDS, image(v))), "meta": {"date": day}} for v, day in ((0.1, "2018-07-01"), (0.3, "2023-07-02"))]
    monkeypatch.setattr(satellite, "matching_images", lambda *a: ([made[0]], [made[1]]))


def test_works_when_the_other_sources_are_out_of_reach(monkeypatch, tmp_path):
    def broken(*a, **k):
        raise OSError("no connection")
    ready(monkeypatch, tmp_path)
    monkeypatch.setattr(night_lights, "two_years", broken)
    monkeypatch.setattr(c.second_opinion, "covered_years", broken)
    r = c.new_construction(PLACE, 2018, 2023)
    assert r["threshold"] == 0.3 and r["change"] is None and r["night"] is None and r["p"].shape == (64, 64)
    assert r["unread"] == ["change", "night"]  # they exist, so measuring again can help


def test_the_running_year_uses_the_embeddings_of_the_year_before(monkeypatch, tmp_path):
    last, seen = sum(c.GROUPS.values()) - 3, []  # the first layer of the change
    moved = {"feature": np.array([[last]], np.int16), "border": np.array([[0.2]], np.float32), "leaf": np.array([[-3, 3]], np.float32), "bias": np.float32(0)}
    ready(monkeypatch, tmp_path, moved)
    monkeypatch.setattr(night_lights, "two_years", lambda *a: None)
    monkeypatch.setattr(c.second_opinion, "years", lambda: (2017, 2025))

    def change(lat, lon, radius, since, until):
        seen.append((since, until))
        return np.pad(np.full((16, 8), 0.5), ((0, 0), (0, 8)))  # the left half changed
    monkeypatch.setattr(c.second_opinion, "change", change)
    r = c.new_construction(PLACE, 2018, 2026)
    assert seen == [(2018, 2025)] and r["change"] == 2025 and r["threshold"] == 0.4
    assert r["p"][30, 10] > 0.9 and r["p"][30, 55] < 0.1
    assert c.new_construction(PLACE, 2018, 2025)["threshold"] == 0.5
    r = c.new_construction(PLACE, 2025, 2026)
    assert r["change"] is None and r["unread"] == []  # nothing went wrong, there is just nothing to compare yet


def test_what_was_built_since_the_last_embeddings_can_still_be_found():
    """The first question asks for no change and speaks against new construction, a missing value answers no."""
    against = {"feature": np.array([[1, 0]], np.int16), "border": np.array([[0.5, 0.5]], np.float32), "leaf": np.array([[-3, -3, 3, -3]], np.float32), "bias": np.float32(0)}
    x = np.zeros((sum(c.GROUPS.values()), 9, 9), np.float32)
    x[0], against["feature"][0, 0] = 1, len(x) - 1
    x[-3:] = 1
    ok = [np.ones((9, 9), bool)]
    assert c.probability([x], ok, [against]).max() < 0.1 and c.running_year([x], ok, [against]).min() > 0.9
    assert (x[-3:] == 1).all()  # the layers themselves stay as they are


def test_other_judges_say_more_about_the_same_pixels(monkeypatch, tmp_path):
    """Recognising solar parks and lost forest must not change what counts as new construction."""
    dice = np.random.default_rng(0)
    ready(monkeypatch, tmp_path, {"feature": dice.integers(0, 60, (30, 6)).astype(np.int16), "border": dice.uniform(0, 0.4, (30, 6)).astype(np.float32), "leaf": dice.normal(size=(30, 64)).astype(np.float32), "bias": np.float32(0)})
    monkeypatch.setattr(night_lights, "two_years", lambda *a: None)
    monkeypatch.setattr(c.second_opinion, "years", lambda: (2017, 2025))
    monkeypatch.setattr(c.second_opinion, "change", lambda *a: np.full((16, 16), 0.3))
    for period, way in (((2018, 2023), "all data"), ((2018, 2026), "running year"), ((2025, 2026), "without change")):
        monkeypatch.setattr(c.kinds, "panel", lambda *a: None)
        alone = c.new_construction(PLACE, *period)
        asked, panel = [], Listener()
        monkeypatch.setattr(c.kinds, "panel", lambda *a: asked.append(a) or panel)
        both, kept = c.new_construction(PLACE, *period), c.new_construction(PLACE, *period, keep=True)
        assert alone["kinds"] is None and asked[0][:2] == (way, period[1]) and asked[0][-2:] == ((64, 64), [1])  # its images are from the first and from the second of July
        for r in (both, kept):
            assert (r["p"] == alone["p"]).all() and r["threshold"] == alone["threshold"] and r["kinds"]["lost"] is None and r["kinds"]["solar"].shape == (64, 64)
        assert (panel.heard[-1][0] == kept["layers"][:2]).all() and panel.heard[-1][1].all()  # its own maps, not those of the trees


def test_the_app_counts_what_the_combined_model_finds(monkeypatch, tmp_path):
    from atom import point
    asked = []

    def found(place, since, until, keep=False):
        asked.append((since, until))
        p = np.zeros((64, 64), np.float32)
        p[10:30, 10:30] = 0.9
        p[:5] = np.nan  # never visible
        return {"p": p, "threshold": 0.5, "before": ["2018-07-01"], "after": ["2023-07-02"], "change": 2023, "night": (2018, 2023), "unread": [], "network": True, "kinds": None}
    monkeypatch.setattr(point, "IMAGES", tmp_path)
    monkeypatch.setattr(point.model, "FOLDER", tmp_path)  # no weights: the older models stay out of it
    monkeypatch.setattr(point.combined, "new_construction", found)
    monkeypatch.setattr(point.second_opinion, "covered_years", lambda *a: pytest.fail("the combined model knows that source already"))
    monkeypatch.setattr(point.known, "load", lambda *a: None)  # tested in test_known.py
    made = [{"bands": dict(zip(c.model.BANDS, image())), "meta": {"date": day, "id": day, "sensor": "sentinel2", "resolution_m": 10, "valid_share": 1.0}} for day in ("2018-07-01", "2023-07-02")]
    place = PLACE | {"ground": "normal"}
    r = point.evaluate(place, ([made[0]], [made[1]]), (2018, 2023))
    area = 400 * 1e-4 * 64 / 59  # the hidden part is taken to be like the visible one
    assert asked == [(2018, 2023)] and r["changed"]["newly_built"] == pytest.approx(area, rel=0.03)
    assert r["combined"] == {"before": ["2018-07-01"], "after": ["2023-07-02"], "change": 2023, "night": (2018, 2023), "unread": [], "network": True} and r["second_opinion"] is None
    cloudy = {**made[1], "bands": {k: np.where(np.arange(64)[:, None] < 40, np.nan, v) for k, v in made[1]["bands"].items()}}
    r = point.evaluate(place, ([made[0]], [cloudy]), (2018, 2023))  # a cloud in the images for everything else hides nothing
    assert r["visible"] < 40 and r["changed"]["newly_built"] == pytest.approx(area, rel=0.03)
    single_months = point.evaluate(place, ([made[0]], [made[1]]))
    assert len(asked) == 2 and single_months["combined"] is None and single_months["changed"]["newly_built"] == 0
