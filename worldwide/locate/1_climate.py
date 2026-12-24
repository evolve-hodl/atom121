"""Site search, step 1b: hot and icy days from ERA5 at 0.25 degrees (public copy of Google, no account).

    python worldwide/locate/1_climate.py <folder>

Every fifth day of 2015 to 2024, eight times a day: 5,840 maps, about 14 GB are streamed and only the counts are kept.
"""
import concurrent.futures as c
import datetime as dt
import sys
import time
import urllib.request
from pathlib import Path

import blosc
import numpy as np

U = "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3/2m_temperature/%d.0.0"
DAYS = [dt.datetime(2015, 1, 3) + dt.timedelta(5 * i) for i in range(730)]


def hour(i):
    for k in range(5):
        try:
            return np.frombuffer(blosc.decompress(urllib.request.urlopen(U % i, timeout=60).read()), "<f4").reshape(721, 1440)
        except Exception as e:
            problem = e
            time.sleep(1 + k)
    raise problem


def day(d):
    first = int((d - dt.datetime(1900, 1, 1)).total_seconds() // 3600)
    a = np.stack([hour(first + h) for h in range(0, 24, 3)]) - 273.15
    return a.max(0)


hot, ice = np.zeros((721, 1440)), np.zeros((721, 1440))
with c.ThreadPoolExecutor(24) as pool:
    for warmest in pool.map(day, DAYS):
        assert np.isfinite(warmest).all()
        hot += warmest >= 35
        ice += warmest < 0
np.savez_compressed(Path(sys.argv[1]) / "climate.npz", hot=hot / len(DAYS) * 365.25, ice=ice / len(DAYS) * 365.25)
