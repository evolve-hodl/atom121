"""Which test sites may lie where a model was trained.   world_test_overlap.py

The training windows of the new roofs model (training 4) were made on Kaggle and are not kept here. Their places follow from
the fixed seed in new_buildings_data.py, though: every place it may have tried is recomputed, and each window lies at most
about 13 km from its place (a map tile of 12.5 km around it). A test site closer than 20 km to a training place counts as
"maybe trained on". Also checked: the land cover training places, the app's own places and the OSCD cities (EXCLUDED).
Writes data/world_test/overlap.json: for every site file, the distance in km to the nearest training place.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "training")]
import new_buildings_data as nbd  # noqa: E402
from land_cover_data import EXCLUDED  # noqa: E402

D = ROOT / "data/world_test"
NEAR = 20


def training_places():
    z = np.random.default_rng(5)  # as in new_buildings_data.py
    todo = nbd.cities(z)
    todo = [(la + north, lo + east, c) for north, east in ((0, 0), (0.11, 0.02), (-0.03, -0.12)) for la, lo, c in todo]
    # Open Buildings has no maps of the United States, so places there never gave a window
    return np.array([(la, lo) for la, lo, c in todo if c not in nbd.TEST_COUNTRIES and c != "United States of America"])


def km(lat, lon, places):
    return 111 * np.hypot(places[:, 0] - lat, (places[:, 1] - lon) * np.cos(np.radians(lat)))


def main():
    roofs, other = training_places(), np.array(EXCLUDED)
    out, near = {}, []
    for p in sorted(D.glob("*/*.npz")):
        d = np.load(p)
        lat, lon = float(d["lat"]), float(d["lon"])
        a, b = float(km(lat, lon, roofs).min()), float(km(lat, lon, other).min())
        out[f"{p.parent.name}/{p.name}"] = {"new_roofs_training_km": round(a, 1), "other_km": round(b, 1)}
        if min(a, b) < NEAR:
            near.append(f"{p.parent.name}/{p.name}")
    (D / "overlap.json").write_text(json.dumps({"near_km": NEAR, "near": near, "sites": out}, indent=1))
    print(len(near), "of", len(out), "sites closer than", NEAR, "km to a training place")
    for k in sorted({n.split("/")[0] for n in near}):
        print("  ", k, sum(n.startswith(k + "/") for n in near))


if __name__ == "__main__":
    main()
