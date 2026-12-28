"""How often is right what the app takes from finished maps (atom/known.py)? Writes models/known_maps.json.

  .venv/bin/python worldwide/known_check.py [FOLDER]      FOLDER keeps the downloads (about 320 MB), by default data/solar_parks_build

  by eye        known_check.csv: an AI model compared Sentinel-2 images without seeing what the maps and registers say. Solar parks: 50 that Microsoft
                dates to 2019 to 2022, images of 2018 and 2023. Forest: 51 areas that the map marks as lost in these years, same images. These 101 places are
                at least 30 km away from everything the models learned from. Reported parks: 14 patches of marked land that got their name from a report
                alone, images of 2018 and 2026. They lie at 30 random entries of the reports (at least 2 MW, since 2019) that have no outline, and were
                judged together with 36 other patches from there. The rule was set at 15 other entries
  US register   the official register of large solar parks (USPVDB 2.0, public domain), outlined by people, with the year of first operation. The reports that
                give names and years draw on the same US data, so the result is also given without them
  causes        the points that the makers of that map had judged by people (CC BY 4.0)
"""
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from atom import known, model  # noqa: E402
from atom.sources import forest, solar_parks  # noqa: E402

FOLDER = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "data" / "solar_parks_build"
SOURCES = {"us.zip": "https://zenodo.org/api/records/14736300/files/usgsuspvdb-2.0.zip/content", "causes.tif": forest.CAUSE_MAP,
           "causes.csv": "https://zenodo.org/api/records/19485190/files/validation_2001_2022.csv/content"}
PERIODS = [(2017, 2020), (2018, 2021), (2018, 2023), (2019, 2022)]


def fetch(name: str) -> Path:
    path = FOLDER / name
    if not path.exists():
        print("loading", name, flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(SOURCES[name], f"{path}.part")
        Path(f"{path}.part").replace(path)
    return path


def on_globe(lat, lon) -> np.ndarray:
    lat, lon = np.radians(lat), np.radians(lon)
    return 6371 * np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], 1)


def outline_at(lat: float, lon: float) -> dict | None:
    """The outline at a point: the largest one within 100 m."""
    d = 0.001
    found = solar_parks.outlines((lon - d, lat - d, lon + d, lat + d))
    return max(found, key=lambda o: np.ptp(o["rings"][0], 0).prod(), default=None)


def by_eye() -> dict:
    d = pd.read_csv(Path(__file__).with_name("known_check.csv"))
    count = lambda t: {"right": int((t.right == "yes").sum()), "judged": int((t.right != "unclear").sum()), "areas": len(t)}
    new, parks = [], d[d.what == "solar park"]
    for r in parks.itertuples():
        o = outline_at(r.lat, r.lon)
        new.append(o is not None and known.is_new(o["years"], 2018, 2023) is True)
    return {"forest loss": count(d[d.what == "forest loss"]), "new solar parks": count(parks[new]), "parks of one register only, left out": count(parks[~np.array(new)]),
            "parks named by a report": count(d[d.what == "reported park"])}


def us_register() -> dict:
    """Every outline that the official register knows: does known.is_new() agree with its year?"""
    with zipfile.ZipFile(fetch("us.zip")) as z:
        u = pd.read_csv(io.BytesIO(z.read(next(n for n in z.namelist() if n.startswith("uspvdb") and n.endswith(".csv")))))
    f = solar_parks._file()
    lat, lon = (f["south"] + f["north"]) / 2, (f["west"] + f["east"]) / 2
    far, i = cKDTree(on_globe(u.ylat.values, u.xlong.values)).query(on_globe(lat, lon))
    ours = np.flatnonzero(far < np.sqrt(u.p_area.values[i] / 1e6 / np.pi) + 0.3)
    truth, out = u.p_year.values[i[ours]], {}
    for name, registers in (("three registers", 3), ("without the reports", 2)):
        years = [sorted(int(y) + 1950 for y in f["year"][:registers, k] if y) for k in ours]
        out[name] = {}
        for since, until in PERIODS:
            said, new = np.array([known.is_new(y, since, until) is True for y in years]), (truth > since) & (truth <= until)
            out[name][f"{since} to {until}"] = {"right": round(float(new[said].mean()), 3), "found": round(float(said[new].mean()), 3), "new": int(new.sum())}
    return out | {"outlines": len(ours)}


def causes() -> dict:
    d = pd.read_csv(fetch("causes.csv"))
    with rasterio.open(fetch("causes.tif")) as src:
        column, row = (np.floor(v).astype(int) for v in ~src.transform * (d.Longitude.values, d.Latitude.values))
        said = src.read(1)[row, column]
    ok = (said >= 1) & (said <= 7) & d.Driver_primary_code.between(1, 7).values
    said, right = said[ok], d.Driver_primary_code.values[ok]
    return {"points": int(ok.sum()), "right": round(float((said == right).mean()), 3),
            "each": {name: {"right": round(float((right[said == k] == k).mean()), 3), "found": round(float((said[right == k] == k).mean()), 3)} for k, name in forest.CAUSES.items()}}


if __name__ == "__main__":
    result = {"by eye": by_eye(), "US register": us_register(), "causes": causes()}
    (model.FOLDER / "known_maps.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
