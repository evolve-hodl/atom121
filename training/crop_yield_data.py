"""Load all data for the crop analysis (regions from config/crops.yaml plus the states for the yield model).

Can be interrupted: every finished series is in data/cache/cropland/ and is skipped next time.
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

W = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(W))
from atom.analysis import crop_yield  # noqa: E402
from atom.sources import cropland  # noqa: E402


def safe(name, f, *a):
    for i in range(3):
        try:
            f(*a)
            return f"{name}: ok"
        except Exception as e:
            failed = repr(e)[:150]
            time.sleep(5 * (i + 1))
    return f"{name}: ERROR {failed}"


if __name__ == "__main__":
    jobs = []
    for r in yaml.safe_load((W / "config/crops.yaml").read_text())["regions"]:
        n = cropland.province_number(r["country"], r["search"]) if r.get("search") else r["province"]
        jobs += [(f"Plants {r['name']}", cropland.plants, r["country"], n, r["crop"]), (f"Weather {r['name']}", cropland.weather, *r["point"])]
    for k, m in crop_yield.MARKETS.items():
        for st, s in m["states"].items():
            jobs.append((f"Plants {k} {st}", cropland.plants, m["country"], s[0], m["mask"]))
            jobs += [(f"Weather {k} {st}", cropland.weather, *p) for p in crop_yield.points(s)]
    jobs = list({j[1:]: j for j in jobs}.values())
    print(len(jobs), "series", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(5) as p:
        for i, z in enumerate(p.map(lambda j: safe(*j), jobs), 1):
            if "ERROR" in z or i % 25 == 0:
                print(i, f"{time.time() - t0:.0f}s", z, flush=True)
    for k in ("corn", "soy"):
        print(k, len(cropland.usda(k)))
    print("ibge", len(cropland.ibge()), "done")
