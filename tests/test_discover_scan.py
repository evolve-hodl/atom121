"""The rules of the scan behind the page Discover: which changes count, and when a verdict from the pictures still holds. No internet needed."""
import importlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

for package in ("numba", "cv2", "rasterio", "shapely", "scipy", "pyarrow"):
    pytest.importorskip(package)

FOLDER = Path(__file__).resolve().parent.parent / "worldwide" / "discover"


@pytest.fixture(scope="module")
def scripts(tmp_path_factory):
    """The scripts work inside their own folder, so the tests go there and come back."""
    here, os.environ["ATOM_DISCOVER_BUILD"] = os.getcwd(), str(tmp_path_factory.mktemp("build"))
    sys.path.insert(0, str(FOLDER))
    try:
        yield {name: importlib.import_module(name) for name in ("base", "scan", "choose")}
    finally:
        sys.path.remove(str(FOLDER))
        os.chdir(here)
        del os.environ["ATOM_DISCOVER_BUILD"]


def maps(*years, classes={"trees": 2, "crops": 5, "built": 7, "water": 1, "none": 0}):
    """One pixel over eight years as an image of 1 x 1."""
    return np.array([classes[y] for y in years], np.uint8).reshape(8, 1, 1)


@pytest.mark.parametrize("years, first", [
    ([0, 0, 0, 1, 1, 1, 1, 1], 3),  # there from 2021 on
    ([0, 0, 0, 1, 0, 1, 1, 1], 3),  # one year out of line is allowed
    ([0, 0, 0, 0, 0, 0, 0, 1], 7),  # only in the last year: counts, but choose.py calls it less certain
    ([0, 1, 0, 1, 0, 1, 0, 1], 0),  # comes and goes
    ([0, 0, 1, 1, 1, 1, 1, 0], 0),  # gone again
    ([1, 1, 1, 1, 1, 1, 1, 1], 0),  # was always there
])
def test_only_lasting_changes_count(scripts, years, first):
    assert scripts["scan"].STEP[sum(there << t for t, there in enumerate(years))] == first


def test_direction_and_year_of_a_pixel(scripts):
    scan = scripts["scan"]
    town = maps(*["crops"] * 4, *["built"] * 4)
    assert [int(a[0, 0]) for a in scan.of_family(town, "built")] == [1, 4]
    assert not scan.of_family(town, "farmland")[0].any()
    lake = maps(*["water"] * 5, *["crops"] * 3)
    assert [int(a[0, 0]) for a in scan.of_family(lake, "waterloss")] == [1, 5]


def test_years_without_a_map(scripts):
    scan = scripts["scan"]
    assert scan.of_family(maps("trees", "trees", "none", "trees", "crops", "crops", "crops", "crops"), "trees")[0].all()
    assert not scan.of_family(maps("trees", "none", "none", "none", "crops", "crops", "crops", "crops"), "trees")[0].any()


def test_a_verdict_lapses_when_the_area_has_grown(scripts):
    choose = scripts["choose"]
    v = pd.read_csv(FOLDER / "verdicts.csv")
    v = v[(v.whole == 0) & (v.fam == "built")].iloc[0]
    area = lambda **change: pd.DataFrame([dict(fam=v.fam, lat=v.lat, lon=v.lon, km2=v.km2) | change], index=[7])
    assert choose.verdicts(area())[7] == v.verdict
    assert choose.verdicts(area(km2=v.km2 * 1.05))[7] == v.verdict
    assert pd.isna(choose.verdicts(area(km2=v.km2 * 1.5))[7])
    assert pd.isna(choose.verdicts(area(lat=v.lat + 0.05))[7])
    assert pd.isna(choose.verdicts(area(fam="water"))[7])


def test_the_lists_made_by_hand_fit_together(scripts):
    choose = scripts["choose"]
    v = pd.read_csv(FOLDER / "verdicts.csv")
    assert set(v.verdict) <= choose.RIGHT | {"no", "natural", "unclear"}
    assert not v.duplicated(["fam", "lat", "lon", "km2", "whole"]).any()
    projects = pd.read_csv(FOLDER / "known_projects.csv")
    assert set("|".join(projects.expect).split("|")) <= {*scripts["base"].FAMILIES, "solar"}
