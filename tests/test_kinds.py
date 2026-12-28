"""Checks for atom/kinds.py, the trees that recognise new solar parks and lost forest. Made-up trees and places, no internet.   python -m pytest tests"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from atom import combined, kinds, second_opinion as so  # noqa: E402

SHAPE, FEATURES = (128, 128), sum(combined.GROUPS.values())
INPUTS = dict(zip(kinds.JUDGES, ("+likeness", "images", "images", "+describe")))
WIDTH = dict(zip(kinds.JUDGES, (FEATURES + 4, FEATURES, kinds.SHOWN, kinds.SHOWN + 2 + 64)))


def question(feature, border=0.5, yes=3.0):
    """A tree that asks one thing"""
    return {"feature": np.array([[feature]], np.int16), "border": np.array([[border]], np.float32), "leaf": np.array([[-yes, yes]], np.float32), "bias": np.float32(0)}


@pytest.fixture
def folder(monkeypatch, tmp_path):
    monkeypatch.setattr(kinds.model, "FOLDER", tmp_path)
    kinds._sets.cache_clear()
    yield tmp_path
    kinds._sets.cache_clear()


def save(folder, trees, thresholds=None, inputs=INPUTS, likeness=None):
    """trees: a list of sets, {judge: tree}"""
    a = {"sets": len(trees)}
    for i, s in enumerate(trees):
        a[f"likeness_{i}"] = np.zeros((2, 65), np.float32) if likeness is None else likeness[i]
        a |= {f"{k}_{n}_{i}": v for n, j in enumerate(kinds.JUDGES) for k, v in s[j].items()}
    np.savez(folder / f"{kinds.NAME}.npz", **a)
    (folder / f"{kinds.NAME}.json").write_text(json.dumps({"trees": kinds.fingerprint(), "inputs": inputs, "thresholds": dict.fromkeys(kinds.JUDGES, (0.4, 0.6)) | (thresholds or {})}))


def same(*questions):
    return dict(zip(kinds.JUDGES, questions if len(questions) == 4 else questions * 4))


def description(value=10, n=32):
    return np.full((64, n, n), value, np.int8)


def answers(panel, x, part=slice(None)):
    """All maps of a panel for one image pair, added up as in combined._maps()"""
    maps = np.zeros((len(panel.asked) + 1, len(range(x[0].size)[part])), np.float32)
    for k, ask in panel.questions(x):
        maps[k] += ask(part)
    return maps


def concluded(panel, *pairs):
    """What a panel makes of these maps, one list for every image pair"""
    for maps in pairs:
        panel.listen(np.stack(maps), np.ones(SHAPE, bool))
    return panel.areas()


NOTHING, EVERYWHERE = np.zeros(SHAPE, np.float32), np.ones(SHAPE, bool)


def spots(p, *corners):
    """The probability p in squares of 20 x 20 pixels"""
    m = NOTHING.copy()
    for y, x in corners:
        m[y:y + 20, x:x + 20] = p
    return m


def test_every_judge_sees_what_it_learned_with():
    n = 5
    x, wide, like, raw = (np.zeros((k, n)) for k in (FEATURES, 23, 4, 128))
    like += np.arange(4)[:, None]
    raw += np.arange(128)[:, None]
    assert {j: len(kinds.rows(j, INPUTS[j], x, wide, like, raw)) for j in kinds.JUDGES} == WIDTH
    later = kinds.rows("lost, running year", "+describe", x, wide, like, raw)
    assert [v[0] for v in later[kinds.SHOWN:kinds.SHOWN + 2]] == [0, 1] and [v[0] for v in later[-64:]] == list(range(64))  # nothing about a year that is not over
    assert len(kinds.rows("solar", "+describe", x, wide, like, raw)) == FEATURES + 4 + 128
    wide += np.arange(23)[:, None]
    surrounded = kinds.rows("solar, running year", "+likeness+context", x, wide, like, raw)
    assert [v[0] for v in surrounded[kinds.SHOWN:]] == [*range(23), 0, 1]


def test_the_running_year_sees_nothing_that_comes_from_yearly_descriptions():
    assert kinds.SHOWN == FEATURES - combined.GROUPS["change"] and list(combined.GROUPS)[-1] == "change"


def test_who_is_asked(folder):
    save(folder, [same(question(0))])
    asked = lambda way, until=2026, first=description(), last=description(): getattr(kinds.panel(way, until, first, last, SHAPE), "asked", None)  # noqa: E731
    assert asked("all data", 2024) == ["solar"] and asked("running year") == ["solar", "solar, running year", "lost, running year"]
    assert asked("without change") == ["solar, running year", "lost, running year"] and asked("without change", first=None, last=None) == ["solar, running year"]
    assert asked("without change", last=None) == ["solar, running year", "lost, running year"]  # that of the last year is not missed
    assert asked("all data", 2025) == ["solar", "solar, running year"] == asked("running year", 2025)  # the forest map knows better, but the outlines have ended
    assert asked("all data") == ["solar", "lost", "solar, running year"]
    save(folder, [same(question(0))], {"solar, running year": None, "lost, running year": None})
    assert asked("without change") is None and asked("running year") == ["solar"] == asked("all data", 2025)  # answers that failed their test are not used


def test_the_mean_of_all_sets_counts(folder):
    save(folder, [same(question(0)), same(question(1))])
    p = kinds.panel("without change", 2023, None, None, SHAPE)
    x = np.zeros((FEATURES, 4), np.float32)
    x[0, 1], x[1, 2], x[:2, 3] = 1, 1, 1
    low, high = 1 / (1 + np.exp(3)), 1 / (1 + np.exp(-3))
    assert answers(p, x[:, None])[:-1] == pytest.approx(np.array([[low, 0.5, 0.5, high]]), abs=1e-4)


def test_every_pixel_gets_the_description_under_it(folder):
    """The description has pixels of 40 m, the images of 10 m."""
    first = description(n=32)
    first[7, 5, 9] = 90
    save(folder, [same(question(0), question(0), question(0), question(kinds.SHOWN + 2 + 7, 50))])
    p = kinds.panel("without change", 2026, first, None, SHAPE)
    x = np.zeros((FEATURES, *SHAPE), np.float32)
    whole = answers(p, x)[1].reshape(SHAPE)
    assert (whole[20:24, 36:40] > 0.9).all() and (whole > 0.9).sum() == 16
    parts = np.concatenate([answers(p, x, s) for s in (slice(0, 5000), slice(5000, 5001), slice(5001, None))], 1)
    assert (parts[1].reshape(SHAPE) == whole).all()  # large places are judged in parts


def test_the_surroundings_reach_as_far_as_they_should():
    x = np.zeros((FEATURES, 101, 101), np.float32)
    x[3, 50, 50], x[11 + 4, 50, 50], x[11 + 10, 50, 50] = 1, 1, 1
    wide = kinds.around(x)
    assert wide.shape == (23, 101, 101)
    reach = [np.ptp(np.argwhere(v > 1e-6), 0).tolist() if (v > 1e-6).any() else None for v in wide]
    assert {k: r for k, r in enumerate(reach) if r} == {3: [30, 30], 10: [30, 30], 16: [8, 8], 19: [8, 8], 22: [30, 30]}  # near infrared before, shortwave infrared after twice and uneven, brightness after


def test_likeness_is_a_weighted_sum(folder):
    dice = np.random.default_rng(0)
    raw, w = dice.integers(-127, 128, (2, 64, 3, 3)).astype(np.int8), dice.normal(size=(2, 65)).astype(np.float32)
    u = [so.unit_vectors(r) for r in raw]
    got = kinds.likeness(raw[0], w)
    assert got.shape == (2, 3, 3) and got[1, 2, 0] == pytest.approx(float((u[0][:, 2, 0] * w[1, :64]).sum() + w[1, 64]), abs=1e-5)
    save(folder, [same(question(FEATURES + 3, 0))], likeness=[w])  # the last number for finished years: how much it looks like forest afterwards
    p = kinds.panel("all data", 2024, *raw, (3, 3))
    assert ((answers(p, np.zeros((FEATURES, 3, 3), np.float32))[0] > 0.5) == (kinds.likeness(raw[1], w)[1] > 0).ravel()).all()


def test_only_areas_with_a_sure_core_and_a_tested_size_count():
    p = np.zeros(SHAPE, np.float32)
    p[:7, :7] = 0.9  # 49 pixels are not half a hectare
    p[20:30, 20:30], p[20:25, 20:25] = 0.45, 0.65  # a quarter of it is sure, so all of it counts
    p[50:60, 50:60], p[50:54, 50:56] = 0.59, 0.65  # one pixel short of a core
    p[90:, 90:] = np.nan  # never visible
    m = kinds.marked(p, 0.4, 0.6)
    assert m.sum() == 100 and m[20:30, 20:30].all()


def test_clouds_have_no_say_about_forest(folder):
    """Blue, green, red and three times infrared of a pixel, before and after."""
    forest, soil, cloud = (0.03, 0.05, 0.03, 0.3, 0.15, 0.07), (0.08, 0.12, 0.18, 0.25, 0.35, 0.3), (0.3, 0.3, 0.31, 0.4, 0.3, 0.2)
    x = np.zeros((FEATURES, 5), np.float32)
    for k, (before, after) in enumerate(((forest, forest), (forest, soil), (forest, cloud), (cloud, forest), (soil, soil))):
        x[:6, k], x[11:17, k] = before, after
    assert kinds.cloudy(x).tolist() == [False, False, True, True, False]
    save(folder, [same(question(0, -1))])  # sure of everything
    p = kinds.panel("without change", 2026, description(), None, SHAPE)
    solar, lost, clear = answers(p, x[:, None])
    assert (solar > 0.9).all() and clear.tolist() == [1, 1, 0, 0, 1] and ((lost > 0.9) == (clear == 1)).all()


def test_one_clear_pair_is_enough_to_see_lost_forest(folder):
    save(folder, [same(question(0))])
    west = np.tile(np.arange(SHAPE[1]) < 64, (SHAPE[0], 1))
    cloudy, clear = np.where(west, 0, 1), np.ones(SHAPE)
    clear[100:, :64] = 0  # there nobody saw anything
    r = concluded(kinds.panel("without change", 2026, description(), None, SHAPE), (NOTHING, NOTHING, cloudy), (NOTHING, spots(0.9, (0, 0)), clear), (NOTHING, NOTHING, cloudy))["lost"]
    assert r.within(EVERYWHERE).sum() == 400 and r.within(~west).sum() == 0  # only where forest stood
    assert r.hidden(west) == pytest.approx(100 * 28 / 128, abs=1) and r.hidden(~west) == 0 == r.hidden(~EVERYWHERE)


def test_bare_trees_are_not_lost_forest(folder):
    """The first image pair, March and April, takes two places for felled. The second one was taken twice in May and agrees on one of them."""
    save(folder, [same(question(0))], {"lost, running year": (0.4, 0.4)})
    sure, green, clear = spots(0.95, (0, 0), (50, 50)), spots(0.95, (0, 0)), np.ones(SHAPE)

    def seen(*apart, clear=clear):
        return concluded(kinds.panel("without change", 2026, description(), None, SHAPE, list(apart)), (NOTHING, sure, np.ones(SHAPE)), (NOTHING, green, clear))["lost"].within(EVERYWHERE)
    m = seen(26, 2)
    assert m.sum() == 400 and m[:20, :20].all()
    for all_count in (seen(), seen(20, 2), seen(26, 26)):  # the days are unknown, both are close enough, or there is no better pair
        assert all_count[50:70, 50:70].sum() > 300
    hidden = clear - spots(1, (40, 40), (40, 60), (60, 40), (60, 60))
    assert seen(26, 2, clear=hidden).sum() == 800  # the better pair is cloudy there, so it cannot object


def test_two_judges_of_the_same_answer_complete_each_other(folder):
    save(folder, [same(question(0))])
    clear = np.ones(SHAPE)
    a = concluded(kinds.panel("running year", 2026, description(), description(), SHAPE), (spots(0.9, (0, 0)), np.maximum(spots(0.9, (30, 30)), 0.2), NOTHING, clear))
    assert a["solar"].sum() == 800 and a["lost"].within(EVERYWHERE).sum() == 0
    assert a["images"].sum() == 400 and a["images"][30:50, 30:50].all()  # what the second one sees is also kept on its own
    assert concluded(kinds.panel("all data", 2024, description(), description(), SHAPE), (spots(0.9, (0, 0)), clear))["images"] is None
    alone = kinds.panel("running year", 2025, None, None, SHAPE)
    assert alone.asked == ["solar, running year"] and concluded(alone, (NOTHING, clear))["lost"] is None  # nobody looked for it, which is not the same as nothing


def test_the_images_can_rule_out_what_the_yearly_descriptions_say(folder):
    save(folder, [same(question(0))])

    def solar(until, *images):
        return concluded(kinds.panel("all data", until, description(), description(), SHAPE), (spots(0.9, (30, 30)), *images, np.ones(SHAPE)))["solar"].sum()
    maybe, no = (np.full(SHAPE, p, np.float32) for p in (0.12, 0.08))
    assert solar(2025, maybe) == 400 and solar(2025, no) == 0 and solar(2024) == 400  # up to the end of the outlines nobody asks the images alone
    maybe[:, :30] = np.nan
    assert not kinds.ruled_out(maybe).any()  # what nobody saw does not speak against its neighbours
    park = np.full(SHAPE, 0.3, np.float32)
    park[:, 40:45] = 0
    assert not kinds.ruled_out(park).any()  # a road of 50 m through a park


def test_nothing_is_said_where_a_description_has_a_gap(folder):
    save(folder, [same(question(0))])
    first = description()
    first[:, :, 16:] = so.NONE
    a = concluded(kinds.panel("without change", 2026, first, None, SHAPE), [np.full(SHAPE, 0.9, np.float32)] * 3)
    lost = a["lost"].within(EVERYWHERE)
    assert a["solar"].all() and lost[:, :64].all() and not lost[:, 64:].any()  # the judge for solar parks needs no description here


def test_trees_and_thresholds_of_different_trainings_are_not_mixed(folder):
    assert kinds.info() is None and kinds.panel("all data", 2023, description(), description(), SHAPE) is None
    save(folder, [same(question(0))])
    assert kinds.info()["trees"] == hashlib.sha256((folder / f"{kinds.NAME}.npz").read_bytes()).hexdigest()[:16]
    (folder / f"{kinds.NAME}.npz").write_bytes(b"other trees")
    assert kinds.info() is None


def test_descriptions_are_only_loaded_if_someone_needs_them(folder, monkeypatch):
    asked = []

    def described(lat, lon, radius, year):
        asked.append(year)
        if year == 2023:
            raise OSError("no connection")
        return description()
    monkeypatch.setattr(so, "described", described)
    monkeypatch.setattr(so, "years", lambda: (2017, 2025))
    assert kinds.descriptions(10, 20, 1.28, 2018, 2023) == (None, None) and not asked  # no trees, no download
    save(folder, [same(question(0))])
    first, last = kinds.descriptions(10, 20, 1.28, 2018, 2023)
    assert first.shape == (64, 32, 32) and last is None and asked == [2018, 2023]
    assert kinds.descriptions(10, 20, 1.28, 2026, None) == (None, None) and len(asked) == 2  # that year is not over
