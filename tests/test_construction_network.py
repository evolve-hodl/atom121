"""Checks for atom/construction_network.py: the network sees what it was trained with, both judges count, and without it the trees go on alone. No internet
and no weights needed. A few need PyTorch or the packages of the training, without them they are skipped."""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent.parent / "training")]
from atom import combined as c, construction_network as n, model  # noqa: E402
from atom.sources import night_lights, satellite  # noqa: E402
from world_change_layers import evidence_input  # noqa: E402

SUN = (50.0, 150.0), (62.0, 118.0)
DAYS = "2018-02-10", "2023-11-20"
THRESHOLDS = {"trees": 0.88, "building": 0.8, "developed": 0.3, "together": 0.4}


def evidence(night=True, change=True):
    dice, size = np.random.default_rng(0), 2 * night_lights.HALF + 1
    boxes, moved = dice.uniform(0, 40, (2, size, size)).astype(np.float32), dice.uniform(0, 1, (64, 64)).astype(np.float32)
    boxes[0, 3, 3], moved[:9, :9] = np.nan, np.nan
    return moved if change else np.full_like(moved, np.nan), boxes if night else np.full_like(boxes, np.nan), (6.1, 5.8)


@pytest.mark.parametrize("known", [{}, {"night": False}, {"change": False}])
def test_the_evidence_is_the_one_of_the_training(known):
    moved, night, centre = e = evidence(**known)
    assert np.allclose(n.evidence(c.night(night, centre, 47, (256, 256)), c.change(moved, (256, 256))), evidence_input(e, 47, (256, 256)), atol=1e-6)


def test_the_light_is_the_one_of_the_training():
    pytest.importorskip("torch")
    pytest.importorskip("segmentation_models_pytorch")
    from world_change_training import day_of_year, light_input
    for sun in (SUN, ((np.nan, np.nan), SUN[1])):
        assert np.allclose(n.light(*sun, *DAYS), light_input(*sun, *map(day_of_year, DAYS), (1, 1))[:, 0, 0])


def test_every_judge_has_a_threshold_of_its_own():
    p = np.array([0.01, 0.3, 0.8, 0.88, 0.99, np.nan])
    for t in (0.3, 0.8, 0.88):
        assert ((n.at_half(p, t) >= 0.5) == (p >= t)).all()
    at = lambda **k: float(n.together(*(np.array(THRESHOLDS[j] if j not in k else k[j]) for j in ("trees", "building", "developed")), THRESHOLDS))
    assert at() == pytest.approx(0.5)  # everyone is just as undecided
    assert at(trees=0.01, building=0.99) == pytest.approx(0.5, abs=0.03)  # they contradict each other
    assert at(developed=0.01) == at(building=0.01) == pytest.approx(0.5)  # one output is enough
    assert at(building=0.01, developed=0.01) < 0.3 < 0.7 < at(trees=0.99, building=0.99)


def ready(monkeypatch, folder, trees="same", weights="abc"):
    """One image pair of a place, trees that see something new on the left, and a network that sees it on the right. Returns what the network is asked with."""
    (folder / f"{c.NAME}.npz").write_bytes(b"trees")
    monkeypatch.setattr(model, "FOLDER", folder)
    (folder / f"{c.NAME}.json").write_text(json.dumps({"threshold": 0.88, "threshold_running_year": 0.7, "threshold_without_change": 0.6, "trees": c.fingerprint()}))
    (folder / f"{n.NAME}.json").write_text(json.dumps({"weights": "abc", "trees": c.fingerprint() if trees == "same" else trees, "thresholds": {way: THRESHOLDS for way in c.THRESHOLD}}))
    with zipfile.ZipFile(folder / f"{n.NAME}.ts", "w") as z:  # that is what an exported network is
        z.writestr(f"{n.NAME}/extra/weights", weights)
    left = {"feature": np.array([[0]], np.int16), "border": np.array([[0.5]], np.float32), "leaf": np.array([[-4, 4]], np.float32), "bias": np.float32(0)}
    monkeypatch.setattr(c, "_trees", lambda: [left])
    monkeypatch.setattr(c, "layers", lambda a, b, *_: np.broadcast_to(np.arange(64) < 32, (1, 64, 64)).astype(np.float32))
    made = [{"bands": {b: np.full((64, 64), v, np.float32) for b in model.BANDS}, "meta": {"date": day, "sun": sun}} for v, day, sun in zip((0.1, 0.3), DAYS, SUN)]
    monkeypatch.setattr(satellite, "matching_images", lambda *a: ([made[0]], [made[1]]))
    monkeypatch.setattr(night_lights, "two_years", lambda *a: None)
    monkeypatch.setattr(c.second_opinion, "years", lambda: (2017, 2022))
    monkeypatch.setattr(c.second_opinion, "change", lambda *a: np.full((16, 16), 0.5, np.float32))
    calls = []

    def outputs(before, after, light, layers):
        calls.append(layers)
        right = np.broadcast_to(np.arange(64) >= 32, (64, 64))
        return np.stack([np.where(right, 0.95 if layers[5].any() else 0.5, 0.01), np.full((64, 64), 0.01)]).astype(np.float32)
    monkeypatch.setattr(n, "outputs", outputs)
    return calls


PLACE = {"lat": 10, "lon": 20, "radius_km": 0.32}


def test_what_either_of_them_is_sure_of_counts(monkeypatch, tmp_path):
    calls = ready(monkeypatch, tmp_path)
    r = c.new_construction(PLACE, 2018, 2022)
    assert r["network"] and r["threshold"] == THRESHOLDS["together"] and len(calls) == 1
    assert r["p"][30, 10] > r["threshold"] and r["p"][30, 55] > r["threshold"]


def test_the_verdict_of_the_trees_is_kept_apart(monkeypatch, tmp_path):
    ready(monkeypatch, tmp_path)  # atom/sharp.py was trained with the trees alone
    r = c.new_construction(PLACE, 2018, 2022, keep=True)
    assert r["network"] and r["p"][30, 55] > r["threshold"] and r["trees"][30, 55] < 0.1 < 0.9 < r["trees"][30, 10]
    assert r["layers"].shape == (1, 64, 64) and np.allclose(r["layers"][0, 30], np.arange(64) < 32) and r["without_change"].shape == (64, 64)
    without = c.new_construction(PLACE, 2018, 2022)
    assert np.array_equal(r["p"], without["p"]) and "layers" not in without


def test_in_the_running_year_it_is_asked_twice(monkeypatch, tmp_path):
    calls = ready(monkeypatch, tmp_path)
    r = c.new_construction(PLACE, 2018, 2023)
    assert r["change"] == 2022 and [bool(v[5].any()) for v in calls] == [True, False]  # with the change until the year before, and without
    assert r["p"][30, 55] > r["threshold"]  # the higher verdict counts


def test_it_has_no_say_where_it_does_not_help(monkeypatch, tmp_path):
    calls = ready(monkeypatch, tmp_path)
    path = tmp_path / f"{n.NAME}.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"thresholds": {"all data": THRESHOLDS}}))
    r = c.new_construction(PLACE, 2018, 2023)
    assert not r["network"] and not calls and r["threshold"] == 0.7  # the running year
    assert c.new_construction(PLACE, 2018, 2022)["network"]
    path.write_text(json.dumps(json.loads(path.read_text()) | {"thresholds": {}}))
    assert c.second_judge() is None and not c.new_construction(PLACE, 2018, 2022)["network"]


def test_without_the_network_the_trees_go_on_alone(monkeypatch, tmp_path):
    def broken(*a):
        raise RuntimeError("out of memory")
    ready(monkeypatch, tmp_path)
    monkeypatch.setattr(n, "outputs", broken)
    alone = c.new_construction(PLACE, 2018, 2022)
    results = [alone]
    for other in ({"trees": "others"}, {"weights": "others"}):  # its thresholds were chosen with other trees or for another network
        ready(monkeypatch, tmp_path, **other)
        results.append(c.new_construction(PLACE, 2018, 2022))
    ready(monkeypatch, tmp_path)
    (tmp_path / f"{n.NAME}.ts").unlink()
    for r in (*results, c.new_construction(PLACE, 2018, 2022)):
        assert not r["network"] and r["threshold"] == 0.88 and r["p"][30, 10] > 0.9 and r["p"][30, 55] < 0.1


@pytest.mark.parametrize("shape", [(64, 90), (224, 224), (300, 520)])
def test_tiles_cover_an_area_of_any_size(monkeypatch, shape):
    torch = pytest.importorskip("torch")
    zero, one = np.zeros((6, 1, 1), np.float32), np.ones((6, 1, 1), np.float32)
    before, after, side = (np.random.default_rng(i).random((k, *shape), np.float32) for i, k in ((0, 6), (1, 6), (2, 17)))
    inverse = lambda x: torch.log(x / (1 - x))  # the sigmoid gives the numbers back
    monkeypatch.setattr(model, "_exported", lambda name: (lambda x, r: inverse(torch.stack([x[:, 0], x[:, 7], r[:, 16]], 1).clamp(1e-3, 1 - 1e-3)), zero, one))
    p = model.pair_in_tiles("any", before, after, side)
    assert np.allclose(p, np.clip(np.stack([before[0], after[1], side[16]]), 1e-3, 1 - 1e-3), atol=1e-4)
    monkeypatch.setattr(model, "_exported", lambda name: (lambda x, r: inverse(x[:, 3].clamp(1e-3, 1 - 1e-3)), zero, one))  # one output, without its number
    assert np.allclose(model.pair_in_tiles("any", before, after, side)[0], np.clip(before[3], 1e-3, 1 - 1e-3), atol=1e-4)


def test_thresholds_are_chosen_as_described():
    import construction_network_test as t
    z = np.zeros((3, 5, len(t.THRESHOLDS), 9))
    trees, building, developed = z
    right = np.interp(np.arange(len(t.THRESHOLDS)), [0, 20, 45], [10, 100, 10])  # best at number 20
    for v in (trees, developed):
        v[..., 3], v[..., 5] = right, 100 - right
    trees[..., t.FALSE] = 4
    building[..., t.FALSE] = np.interp(np.arange(len(t.THRESHOLDS)), [0, 5, 45], [0, 45, 0])  # everything marked is one single area, which is not false
    a, b, d = t.pick(z)
    assert a == d == pytest.approx(t.THRESHOLDS[20], abs=0.021)
    assert b == pytest.approx(t.THRESHOLDS[42])  # the first with no more than 4
    runs = t.fair_together(z, lambda limits: trees)
    assert len(runs) == 20 and all((r == trees[:, 20]).all() for r in runs)


def test_the_other_sources_are_counted_with_the_finished_thresholds(monkeypatch, tmp_path):
    import construction_network_test as t
    roof, elsewhere = np.zeros((2, 64, 64), bool)
    roof[10:20, 10:20], elsewhere[40:50, 40:50] = True, True
    images = np.zeros((1, 6, 64, 64), np.float32)
    np.savez(tmp_path / "place.npz", building=roof.astype(np.uint8), developed=np.full((64, 64), 255, np.uint8), before=images, after=images)
    monkeypatch.setattr(t, "ask_network", lambda job, ways: [[np.where(roof, 0.99, 0.01), np.full((64, 64), 0.01)] for _ in ways])
    trees = np.where(elsewhere, 0.89, 0.01)  # hardly sure of something that is not there, and too little for both together
    r = t.other_sources({"usa/place.npz": (tmp_path / "place.npz",)}, [[trees] * len(t.WAYS)], {"all data": THRESHOLDS})
    assert list(r) == ["usa"] and list(r["usa"]) == ["all data"]
    assert r["usa"]["all data"] | {"places": 1} == {"areas_found": 1, "false_areas_per_place": 0, "precision": 1, "recall": 1, "f1": 1, "places": 1}
