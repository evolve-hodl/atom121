"""Checks that the building map is put together from all of its files.   python -m pytest tests"""
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training"))
import world_change_layers as layers  # noqa: E402
import world_test as wt  # noqa: E402

LAT, LON = 10.0, 9.0  # the middle of UTM zone 32


def test_every_file_adds_its_part(monkeypatch, tmp_path):
    """Two files cover the whole site, each holds only its own half. A building in the right half is new."""
    crs, _, (x0, _, x1, y1) = wt.grid(LAT, LON)
    left, top, cell = round(x0) - 2000, round(y1) + 2000, 20
    n, middle = 400, int(((x0 + x1) / 2 - left) / cell)
    for year in (2018, 2023):
        for part in ("a", "b"):
            v = np.zeros((3, n, n), np.float32)
            if year == 2023:
                v[2, 180:200, middle + 20:middle + 40] = 1  # 400 m wide, right of the middle
            v[:, :, slice(middle, None) if part == "a" else slice(0, middle)] = -99
            with rasterio.open(tmp_path / f"{part}_{year}.tif", "w", driver="GTiff", width=n, height=n, count=3, dtype="float32", crs=crs, transform=from_origin(left, top, cell, cell), nodata=-99) as f:
                f.write(v)
    opened = rasterio.open
    monkeypatch.setattr(wt.rasterio, "open", lambda path, *a, **k: opened(str(path).removeprefix("/vsicurl/"), *a, **k))
    monkeypatch.setattr(wt.nbd, "manifests", lambda: {str(crs.to_epsg()): ["list_2018_06_30.json"]})
    parts = ["a"]
    monkeypatch.setattr(wt.nbd, "tiles", lambda name: {(left + i, top): str(tmp_path / f"{p}_{name[5:9]}.tif") for i, p in enumerate(parts)})
    b = wt.open_buildings(LAT, LON, (2018, 2023))["building"]
    assert (b[:, 135:] == 255).all() and (b[:, :120] == 0).all()  # one file: the other half stays unknown
    parts.append("b")
    b = wt.open_buildings(LAT, LON, (2018, 2023))["building"]
    assert (b != 255).mean() > 0.98 and (b == 1).sum() == pytest.approx(40 * 40, rel=0.1) and not (b[:, :128] == 1).any()
    parts.clear()
    assert wt.open_buildings(LAT, LON, (2018, 2023)) is None  # no file at all: no map here


def test_only_windows_with_answers_are_replaced(tmp_path):
    known = np.zeros((4, 4), np.uint8)
    np.savez(tmp_path / "b.npz", names=["1_1.npz", "2_2.npz"], building=np.stack([known, known + 255]))
    assert list(layers.load_answers(tmp_path / "b.npz", "building")) == ["1_1.npz"] and layers.load_answers(tmp_path / "missing.npz", "building") == {}
