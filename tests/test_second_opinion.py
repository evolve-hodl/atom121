"""Checks the comparison with the yearly satellite embeddings, without the internet.   python -m pytest tests"""
import itertools
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine, from_bounds
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform, transform_bounds

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent.parent / "training")]
import world_change_evidence as evidence  # noqa: E402
from atom import cache, second_opinion as so  # noqa: E402
from atom.sources import satellite  # noqa: E402


def test_every_area_is_confirmed_or_not_as_a_whole():
    change = np.full((10, 10), 0.02, np.float32)
    change[:5, :5], change[8:, 8:] = 0.5, np.nan
    mask = np.zeros((100, 100), bool)
    mask[10:20, 10:20] = True  # inside the changed part
    mask[10:20, 40:70] = True  # one third inside, two thirds outside
    mask[60:70, 10:20] = True  # nothing changed there
    mask[85:95, 85:95] = True  # no data
    confirmed, open_ = so.split(mask, change)
    assert confirmed.sum() == 100 and confirmed[10:20, 10:20].all()
    assert not (confirmed & open_).any() and ((confirmed | open_) == mask).all()  # nothing disappears
    nothing, _ = so.split(np.zeros((100, 100), bool), change)
    assert not nothing.any()


def test_coarse_pixels_fill_the_image():
    c = np.arange(9.0).reshape(3, 3)
    assert (so.to_grid(c, (6, 9)) == c.repeat(2, 0).repeat(3, 1)).all()
    odd = so.to_grid(c, (7, 7))
    assert odd.shape == (7, 7) and odd[0, 0] == 0 and odd[-1, -1] == 8


def test_stored_numbers_become_directions():
    raw = np.random.default_rng(0).integers(-127, 128, (64, 4, 4)).astype(np.int8)
    raw[5, 0, 0] = so.NONE
    v = so.unit_vectors(raw)
    assert np.isnan(v[:, 0, 0]).all() and np.allclose((v[:, 1:] ** 2).sum(0), 1, atol=1e-5)
    assert (np.sign(v[:, 1, 1]) == np.sign(raw[:, 1, 1])).all()


def test_years_without_embeddings(monkeypatch):
    monkeypatch.setattr(so, "years", lambda: (2017, 2025))
    assert so.covered_years(2018, 2023) == (2018, 2023, True)
    assert so.covered_years(2018, 2026) == (2018, 2025, False)  # what is newer cannot be confirmed yet
    assert so.covered_years(2015, 2023) is None and so.covered_years(2025, 2026) is None


def test_pieces_of_several_files():
    a, b = np.full((64, evidence.N ** 2), so.NONE, np.int8), np.full((64, evidence.N ** 2), 10, np.int8)
    a[:, :100] = 50
    b[0] = -90
    v = evidence.join([a, b])
    assert np.isfinite(v).all() and np.allclose(v[:, 0], 1 / 8) and v[0, 200] < 0  # the first file counts first
    assert np.isnan(evidence.join([a])[:, 100:]).all()


def test_list_of_windows(tmp_path):
    (tmp_path / "names.txt").write_text("-1.5000_30.2500.npz\n\n40.0000_-80.0000.npz 2017 2021\n5.0000_6.0000.npz 2018 2022 2021\n")
    assert evidence.places(tmp_path / "names.txt") == [("-1.5000_30.2500.npz", -1.5, 30.25, (2018, 2023)), ("40.0000_-80.0000.npz", 40, -80, (2017, 2021)),
                                                       ("5.0000_6.0000.npz", 5, 6, (2018, 2022, 2021))]


@pytest.fixture
def archive(tmp_path, monkeypatch):
    """A file like those of the archive on a server of our own, which can break off transfers. Returns a function that makes the file."""
    state, number = {"sent": 0, "broken": ()}, itertools.count(1)

    class Server(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def do_GET(self):
            data = (tmp_path / self.path.strip("/")).read_bytes()
            part = re.match(r"bytes=(\d+)-(\d+)", self.headers.get("Range", ""))
            a, b = (int(part[1]), min(int(part[2]) + 1, len(data))) if part else (0, len(data))
            self.send_response(206 if part else 200)
            self.send_header("Content-Length", str(b - a))
            self.send_header("Content-Range", f"bytes {a}-{b - 1}/{len(data)}")
            self.end_headers()
            if self.command == "GET":
                broken = a > 0 and next(number) in state["broken"]
                state["sent"] += b - a
                self.wfile.write(data[a:(a + b) // 2 if broken else b])
                self.close_connection = broken
        do_HEAD = do_GET
    monkeypatch.setattr(ThreadingHTTPServer, "request_queue_size", 64)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(so, "SOURCE", f"http://127.0.0.1:{server.server_address[1]}/")
    monkeypatch.setattr(cache.time, "sleep", lambda s: None)

    def make(lat, lon, zone):
        """512 x 512 pixels of 10 m around the place with 64 layers of random numbers, stored from south to north like the real ones."""
        name = f"{lat}_{lon}_{zone}.tiff"
        (x,), (y,) = transform("EPSG:4326", f"EPSG:{zone}", [lon], [lat])
        with rasterio.open(tmp_path / name, "w", driver="GTiff", width=512, height=512, count=64, dtype="int8", nodata=so.NONE, crs=f"EPSG:{zone}", tiled=True,
                           blockxsize=64, blockysize=64, interleave="band", transform=Affine(10, 0, x - 2560, 0, 10, y - 2560)) as d:
            d.write(np.random.default_rng(0).integers(-127, 128, (64, 512, 512)).astype(np.int8))
            d.build_overviews([2, 4], Resampling.nearest)
        monkeypatch.setattr(so, "files", lambda *a: [name])
        return tmp_path / name
    yield make, state
    server.shutdown()


def through_gdal(path, lat, lon, radius):
    """What GDAL itself makes of the file on the map grid of the place."""
    grid = satellite._grid(lat, lon)
    n = round(2000 * radius / so.METRES)
    box = transform_bounds("EPSG:4326", grid, *satellite.bbox_around_point(lat, lon, radius), densify_pts=21)
    with rasterio.open(path, overview_level=so.OVERVIEW) as d, WarpedVRT(d, crs=grid, transform=from_bounds(*box, n, n), width=n, height=n, resampling=Resampling.nearest) as v:
        return so.unit_vectors(v.read())


@pytest.mark.parametrize("lon, zone", [(9.3, 32632), (11.99, 32633), (15.2, 32633)])
def test_every_pixel_gets_its_own_numbers(archive, lon, zone):
    make, state = archive
    expected = through_gdal(make(47.1, lon, zone), 47.1, lon, 2)  # the second file lies in the neighbouring map zone
    v = so.embeddings(47.1, lon, 2, 2020)
    assert v.shape == (64, 100, 100) and (v == expected).all(0).mean() > 0.99
    assert state["sent"] < 3 * 64 * 128 * 128  # no layer is loaded again and again


def test_a_transfer_that_breaks_off_is_repeated(archive):
    make, state = archive
    expected = through_gdal(make(47.1, 9.3, 32632), 47.1, 9.3, 2)
    state["broken"] = (10, 20, 30)
    assert (so.embeddings(47.1, 9.3, 2, 2020) == expected).all()


def test_an_unreadable_file_is_not_a_missing_year(archive):
    make, state = archive
    make(47.1, 9.3, 32632)
    state["broken"] = range(10 ** 6)
    with pytest.raises(rasterio.errors.RasterioIOError):
        so.embeddings(47.1, 9.3, 2, 2020)
    state["broken"] = ()
    assert np.isfinite(so.embeddings(47.1, 9.3, 2, 2020)).all()  # and nothing broken is remembered


def test_the_description_itself_is_kept(archive, monkeypatch, tmp_path):
    monkeypatch.setattr(cache, "_path", lambda folder, name, end: tmp_path / f"{name}.{end}")
    make, state = archive
    make(47.1, 9.3, 32632)
    raw = so.described(47.1, 9.3, 2, 2020)
    assert raw.dtype == np.int8 and np.array_equal(so.unit_vectors(raw), so.embeddings(47.1, 9.3, 2, 2020), equal_nan=True)
    sent = state["sent"]
    assert (so.described(47.1, 9.3, 2, 2020) == raw).all() and (so.change(47.1, 9.3, 2, 2020, 2020) < 1e-5).all() and state["sent"] == sent  # loaded once for both
    monkeypatch.setattr(so, "files", lambda *a: [])
    assert so.described(47.1, 9.3, 2, 2016) is None and len(list(tmp_path.glob("*.npz"))) == 2  # a missing year is not remembered, it may come


def test_a_measurement_may_open_enough_connections():
    pytest.importorskip("resource")
    code = "import resource as r; r.setrlimit(r.RLIMIT_NOFILE, (256, r.getrlimit(r.RLIMIT_NOFILE)[1])); import atom; print(r.getrlimit(r.RLIMIT_NOFILE)[0])"
    allowed = subprocess.run([sys.executable, "-c", code], cwd=Path(so.__file__).parent.parent, capture_output=True, text=True, check=True).stdout
    assert int(allowed) >= 1024 or int(allowed) == -1  # macOS allows 256 by default, which is not enough
