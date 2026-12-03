"""Dynamic World Expert laden: rund 4.400 Sentinel-2-Ausschnitte, in denen Fachleute die Landbedeckung von Hand eingezeichnet haben.

Quelle: Tait et al. 2021 (CC BY 4.0), aufbereitet bei Hugging Face (fatmur/dynamicworld-expert).
Behalten werden nur die 6 Bänder, die die App nutzt. Orte nahe den OSCD-Teststädten und den eigenen Orten fliegen aus dem Training.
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

WURZEL = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WURZEL))
sys.path.insert(0, str(WURZEL / "training"))
from atom import watchlist  # noqa: E402
from landbedeckung_daten import TABU, abstand  # noqa: E402

D = WURZEL / "daten/training/dw"
URL = "https://huggingface.co/datasets/fatmur/dynamicworld-expert/resolve/main/processed/"
BAND = [1, 2, 3, 7, 8, 9]  # B02 B03 B04 B08 B11 B12
SITZUNG = requests.Session()


def holen(pfad: str) -> bytes:
    for i in range(5):
        try:
            r = SITZUNG.get(URL + pfad, timeout=120)
            if r.status_code == 200:
                return r.content
            if r.status_code == 429:
                time.sleep(20 * (i + 1))
        except requests.RequestException:
            pass
        time.sleep(2 * (i + 1))
    raise RuntimeError(pfad)


def laden(z) -> int:
    teil = z.label_path.split("/")[0]
    ziel = D / teil / f"{z.scene_id}.npz"
    if ziel.exists():
        return 1
    try:
        with MemoryFile(holen(z.image_path)) as m, m.open() as s:
            roh = s.read(BAND).astype(np.float32)
        with MemoryFile(holen(z.label_path)) as m, m.open() as s:
            soll = s.read(1)
        with MemoryFile(holen(z.scl_path)) as m, m.open() as s:
            scl = s.read(1)
        b = np.where(roh == 0, np.nan, roh * float(z.band_scales[0]) + float(z.band_offsets[0])).astype(np.float16)
        np.savez(ziel, bild=b, soll=soll, scl=scl, lat=z.lat, lon=z.lon)
        return 1
    except Exception as e:
        print("FEHLER", z.scene_id, repr(e)[:80], flush=True)
        return 0


if __name__ == "__main__":
    log = pd.read_parquet(D / "ingest_log.parquet").dropna(subset=["image_path"])
    ort = pd.read_parquet(D / "label.parquet")[["label_path", "lat", "lon", "Built_Area"]].dropna(subset=["label_path"])
    df = log.merge(ort, on="label_path")
    tabu = TABU + [(o["lat"], o["lon"]) for o in watchlist.lade_orte()]
    nah = df.apply(lambda r: min(abstand((r.lat, r.lon), t) for t in tabu) < 60, axis=1)
    df = df[~(nah & df.label_path.str.startswith("train"))]
    for t in ("train", "val", "test"):
        (D / t).mkdir(exist_ok=True)
    # Prüfdaten zuerst, dann Trainingsbilder mit Bebauung, dann der Rest
    df["rang"] = np.where(~df.label_path.str.startswith("train"), 0, np.where(df.Built_Area > 0.01, 1, 2))
    df = df.sort_values("rang")
    t0, n = time.time(), 0
    with ThreadPoolExecutor(12) as p:
        for i, ok in enumerate(p.map(laden, df.itertuples()), 1):
            n += ok
            if i % 200 == 0:
                print(i, len(df), f"{time.time() - t0:.0f}s", flush=True)
    print("fertig", n, "von", len(df))
