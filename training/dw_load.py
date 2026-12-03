"""Load Dynamic World Expert: about 4,400 Sentinel-2 tiles in which experts drew the land cover by hand.

Source: Tait et al. 2021 (CC BY 4.0), prepared on Hugging Face (fatmur/dynamicworld-expert).
Only the 6 bands used by the app are kept. Places near the OSCD test cities and the own locations are removed from training.
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import requests
from rasterio.io import MemoryFile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))
from atom import watchlist  # noqa: E402
from land_cover_data import EXCLUDED, distance  # noqa: E402

D = ROOT / "data/training/dw"
URL = "https://huggingface.co/datasets/fatmur/dynamicworld-expert/resolve/main/processed/"
BAND = [1, 2, 3, 7, 8, 9]  # B02 B03 B04 B08 B11 B12
SESSION = requests.Session()


def fetch(path: str) -> bytes:
    for i in range(5):
        try:
            r = SESSION.get(URL + path, timeout=120)
            if r.status_code == 200:
                return r.content
            if r.status_code == 429:
                time.sleep(20 * (i + 1))
        except requests.RequestException:
            pass
        time.sleep(2 * (i + 1))
    raise RuntimeError(path)


def load(z) -> int:
    part = z.label_path.split("/")[0]
    target = D / part / f"{z.scene_id}.npz"
    if target.exists():
        return 1
    try:
        with MemoryFile(fetch(z.image_path)) as m, m.open() as s:
            raw = s.read(BAND).astype(np.float32)
        with MemoryFile(fetch(z.label_path)) as m, m.open() as s:
            target = s.read(1)
        with MemoryFile(fetch(z.scl_path)) as m, m.open() as s:
            scl = s.read(1)
        b = np.where(raw == 0, np.nan, raw * float(z.band_scales[0]) + float(z.band_offsets[0])).astype(np.float16)
        np.savez(target, image=b, target=target, scl=scl, lat=z.lat, lon=z.lon)
        return 1
    except Exception as e:
        print("ERROR", z.scene_id, repr(e)[:80], flush=True)
        return 0


if __name__ == "__main__":
    log = pd.read_parquet(D / "ingest_log.parquet").dropna(subset=["image_path"])
    place = pd.read_parquet(D / "label.parquet")[["label_path", "lat", "lon", "Built_Area"]].dropna(subset=["label_path"])
    df = log.merge(place, on="label_path")
    excluded = EXCLUDED + [(o["lat"], o["lon"]) for o in watchlist.load_places()]
    near = df.apply(lambda r: min(distance((r.lat, r.lon), t) for t in excluded) < 60, axis=1)
    df = df[~(near & df.label_path.str.startswith("train"))]
    for t in ("train", "val", "test"):
        (D / t).mkdir(exist_ok=True)
    # test data first, then training images with built-up land, then the rest
    df["rank"] = np.where(~df.label_path.str.startswith("train"), 0, np.where(df.Built_Area > 0.01, 1, 2))
    df = df.sort_values("rank")
    t0, n = time.time(), 0
    with ThreadPoolExecutor(12) as p:
        for i, ok in enumerate(p.map(load, df.itertuples()), 1):
            n += ok
            if i % 200 == 0:
                print(i, len(df), f"{time.time() - t0:.0f}s", flush=True)
    print("done", n, "since", len(df))
