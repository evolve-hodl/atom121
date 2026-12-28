"""Checks for the 2 m images of South America.   python -m pytest tests   (no internet needed)"""
import io
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
from PIL import Image
from rasterio.transform import from_origin
from rasterio.warp import transform
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from atom import cache  # noqa: E402
from atom.sources import cbers, satellite  # noqa: E402

LAT, LON = -23.66, -46.6


@pytest.fixture(autouse=True)
def own_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "CACHE_FOLDER", tmp_path / "cache")


def town(size=512, seed=0):
    return ndimage.gaussian_filter(np.random.default_rng(seed).normal(size=(size, size)), 2) * 2000 + 500


def scene(day, level="L4"):
    return f"CBERS4A/WPM/202/143/CBERS_4A_WPM_{day}_202_143_{level}/"


def test_only_places_below_the_satellite():
    assert cbers.covers(LAT, LON) and not cbers.covers(52.5, 13.4)
    assert cbers.images(52.5, 13.4) == []  # without asking anybody


@pytest.mark.parametrize("move", [(0, 0), (3.4, -2.7), (-6.2, 5.5)])
def test_offset_is_found_in_fractions_of_a_pixel(move):
    fixed = town()
    found, agree = cbers.offset(ndimage.shift(fixed, move, order=3, mode="reflect") * 0.5 + 80, fixed)  # another light as well
    assert np.allclose(found, move, atol=0.15) and agree > 0.8


def test_clouds_do_not_agree():
    assert cbers.offset(town(seed=1), town(seed=2))[1] < cbers.AGREE


def test_the_best_clear_scene_of_every_year(monkeypatch):
    agree = {scene("20200101"): 0.4, scene("20200801"): 0.6, scene("20210101"): None, scene("20250301"): 0.5}
    monkeypatch.setattr(cbers, "scenes", lambda *a: list(agree))
    monkeypatch.setattr(cbers, "reference", lambda *a: np.ones((4, 4)))
    monkeypatch.setattr(cbers, "_look", lambda s, *a: {"scene": s, "date": cbers._day(s), "agree": agree[s]} if agree[s] else None)
    found = cbers.images(LAT, LON)
    assert [i["date"] for i in found] == ["2020-08-01", "2025-03-01"]
    monkeypatch.setattr(cbers, "_look", None)
    assert cbers.images(LAT, LON) == found  # from the cache


def test_one_year_gives_its_first_and_last_scene(monkeypatch):
    days = ["20250105", "20250601", "20251201"]
    monkeypatch.setattr(cbers, "scenes", lambda *a: [scene(d) for d in days])
    monkeypatch.setattr(cbers, "reference", lambda *a: np.ones((4, 4)))
    monkeypatch.setattr(cbers, "_look", lambda s, *a: {"scene": s, "date": cbers._day(s), "agree": 0.5})
    assert [i["date"] for i in cbers.images(LAT, LON)] == ["2025-01-05", "2025-12-01"]
    del days[1:]
    monkeypatch.setattr(cache, "load_json", lambda *a: None)
    assert [i["date"] for i in cbers.images(LAT, LON)] == ["2025-01-05"]


def test_a_failed_read_is_not_remembered_as_cloudy(monkeypatch):
    def broken(*a):
        raise OSError("connection lost")
    monkeypatch.setattr(cbers, "scenes", lambda *a: [scene("20250105")])
    monkeypatch.setattr(cbers, "reference", lambda *a: np.ones((4, 4)))
    monkeypatch.setattr(cbers, "_look", broken)
    assert cbers.images(LAT, LON) == []
    monkeypatch.setattr(cbers, "_look", lambda s, *a: {"scene": s, "date": cbers._day(s), "agree": 0.5})
    assert len(cbers.images(LAT, LON)) == 1


def test_reference_skips_cloudy_images(monkeypatch):
    items = [SimpleNamespace(id=i, assets={"SCL": SimpleNamespace(href=i + "SCL"), "B04": SimpleNamespace(href=i + "B04")}) for i in ("cloudy", "clear")]
    monkeypatch.setattr(satellite, "find_scenes", lambda *a, **k: items)
    monkeypatch.setattr(cbers, "_read", lambda address, *a: np.full((64, 64), 700.0 if address.endswith("B04") else 3.0 if address.startswith("cloudy") else 4.0))
    monkeypatch.setattr(satellite, "_keep_bright_roofs", lambda invalid, classes: invalid)
    assert (cbers.reference(LAT, LON) == 700).all()


def test_tile_puts_the_scene_in_its_right_place(tmp_path, monkeypatch):
    """A bright square whose scene claims to lie 60 m too far south and 40 m too far east."""
    (x,), (y,) = transform("EPSG:4326", "EPSG:32723", [LON], [LAT])
    for band, metres in ((0, 2), (1, 8), (2, 8), (3, 8)):
        n = 8000 // metres
        v = np.full((n, n), 200, np.int16)
        row, column, half = (4000 + 60) // metres, (4000 + 40) // metres, 60 // metres
        v[row - half:row + half, column - half:column + half] = 900
        with rasterio.open(tmp_path / f"{band}.tif", "w", driver="GTiff", width=n, height=n, count=1, dtype="int16", crs="EPSG:32723", transform=from_origin(x - 4000, y + 4000, metres, metres)) as f:
            f.write(v, 1)
    monkeypatch.setattr(cbers, "_address", lambda s, band: str(tmp_path / f"{band}.tif"))
    ident = cache.slug("CBERS_4A_WPM_20250101_202_143_L4", LAT, LON)
    cache.save_json("cbers", ident, {"scene": "", "stretch": [[100, 900]] * 3, "shift_m": {str(b): [60, 40] for b in range(4)}})
    z = 15
    fx, fy = (LON + 180) / 360 * 2 ** z, (0.5 - np.log((1 + np.sin(np.radians(LAT))) / (1 - np.sin(np.radians(LAT)))) / (4 * np.pi)) * 2 ** z
    image = np.asarray(Image.open(io.BytesIO(cbers.tile(ident, z, int(fx), int(fy))))).astype(float).mean(2)
    assert image.shape == (256, 256)
    r, c = np.nonzero(image > 200)
    assert abs(c.mean() - (fx % 1) * 256) < 2 and abs(r.mean() - (fy % 1) * 256) < 2
    assert cbers.tile(ident, z, int(fx) + 40, int(fy)) is None  # outside the scene


def test_unknown_or_strange_tiles_are_refused():
    for ident in ("CBERS_4A_WPM_unknown", "../secret", "CBERS_4A_WPM_/../x"):
        assert cbers.tile(ident, 14, 1, 1) is None


def test_detail_comes_from_the_sharp_image_and_the_colour_stays():
    pan = np.full((40, 40), 100.0)
    pan[20, 20] = 200
    out = cbers.sharpen(np.stack([np.full((40, 40), v) for v in (30.0, 60.0)]), pan, 2)
    assert out[0, 20, 20] > 45 and np.allclose(out[1] / out[0], 2) and np.allclose(out[0, :5, :5], 30)
    assert cbers.sharpen(np.ones((1, 4, 4)), np.ones((4, 4)), 0.1).shape == (1, 4, 4)
