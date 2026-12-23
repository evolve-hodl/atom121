"""Reads the building answers of the training windows of world_change_data.py once more, this time without holes.

  world_change_buildings.py names out.npz      names: a folder with the windows, or a text file with one window per line ("lat_lon.npz")

Why: Google's building map comes in many files, and a window is often spread over several of them. The windows built until 23 December 2026 only read
one file each. Almost a fifth of the building answers was missing for that reason, in 110 windows all of them. The answers that were there are right.
world_change_training.py uses the complete ones if the result is at data/training/world_change/buildings.npz, so the windows do not have to be
built again. Windows built from now on are complete anyway (building_map() in world_test.py).

No graphics card, a few minutes. Stops and goes on: finished windows are kept in out.npz.

out.npz: names, building (256 x 256 per window: 1 = new building, 0 = none, 255 = unknown). All 255 where the map has nothing.
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import new_buildings_data as nbd  # noqa: E402
import world_test as wt  # noqa: E402

YEARS = (2018, 2023)
THREADS = 24


def answer(name: str) -> np.ndarray:
    lat, lon = map(float, name.removesuffix(".npz").split("_"))
    b = nbd.retry(lambda: wt.open_buildings(lat, lon, YEARS))
    return b["building"] if b else np.full((wt.SIZE, wt.SIZE), 255, np.uint8)


def main():
    source, out = Path(sys.argv[1]), Path(sys.argv[2])
    names = sorted(p.name for p in source.glob("*.npz")) if source.is_dir() else [line.split()[0] for line in source.read_text().splitlines() if line.strip()]
    done = {}
    if out.exists():
        with np.load(out) as d:
            done = dict(zip(map(str, d["names"]), d["building"]))

    def keep():
        tmp = out.with_suffix(".part.npz")
        np.savez_compressed(tmp, names=list(done), building=np.stack(list(done.values())))
        tmp.replace(out)
    todo, t0 = [n for n in names if n not in done], time.time()
    with ThreadPoolExecutor(THREADS) as pool:
        running, failed = {pool.submit(answer, n): n for n in todo}, []
        for i, f in enumerate(as_completed(running), 1):
            if f.exception():  # stays out of the file, so that a failed download does not count as "unknown"
                failed.append(running[f])
            else:
                done[running[f]] = f.result()
            if i % 500 == 0:
                keep()
                print(f"{i}/{len(todo)} windows after {(time.time() - t0) / 60:.1f} min", flush=True)
    keep()
    known = np.array([(b != 255).mean() for b in done.values()])
    print(f"{len(done)} windows, {(known > 0).sum()} with building answers, there {known[known > 0].mean():.0%} of the pixels are known, {sum((b == 1).sum() for b in done.values())} pixels are new buildings")
    if failed:
        sys.exit(f"{len(failed)} windows could not be read, start again to get them: {failed[:5]}")


if __name__ == "__main__":
    main()
