"""Whoever waits for a measurement hears how far it is. Without internet."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from atom import point, progress  # noqa: E402
from atom.analysis import change_map  # noqa: E402

PLACE = {"name": "test", "lat": 33.17, "lon": -96.8, "radius_km": 1, "ground": "normal"}


def test_a_measurement_says_how_far_it_is(monkeypatch):
    monkeypatch.setattr(change_map, "cached_image", lambda *a: None)
    heard = []
    token = progress.listener.set(heard.append)
    point.years(PLACE, 2018, 2024, "sentinel2")
    progress.listener.reset(token)
    point.years(PLACE, 2018, 2024, "sentinel2")  # nobody listens any more
    assert heard == [f"Loading satellite images, {k} of 6" for k in range(1, 7)]
