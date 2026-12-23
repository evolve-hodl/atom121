"""Folders, constants and small helpers that all steps share.

Every step reads and writes in one working folder (about 2 GB when all steps are done). Set ATOM_DISCOVER_BUILD to move it.
"""
import concurrent.futures as cf
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
START = os.getcwd()  # where the script was called, for paths given on the command line
BUILD = Path(os.environ.get("ATOM_DISCOVER_BUILD", REPO / "data" / "discover_build")).resolve()
for folder in ("scan", "sources/gem", "geo", "pics", "sheets", "zoom"):
    (BUILD / folder).mkdir(parents=True, exist_ok=True)
os.chdir(BUILD)

YEARS = list(range(2018, 2026))
FIRST, LAST = YEARS[0], YEARS[-1]
CHANGE = [f"y{y}" for y in YEARS[1:]]  # km² that changed in each year
CLASSES = "water trees flood crops built bare snow range".split()  # in the order in which scan.py counts them
FAMILIES = ["built", "water", "waterloss", "farmland", "trees", "bare", "builtloss"]  # directions of change, see families() in scan.py
BANDS = "CDEFGHJKLMNPQRSTUVWX"  # latitude bands of the UTM grid, 8 degrees each, from 80 degrees south
EARTH = 6371.0

# reading parts of files over the network: no directory listings, requests side by side, try again after errors
NET = dict(
    GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
    GDAL_HTTP_MULTIPLEX="YES",
    GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
    GDAL_HTTP_MAX_RETRY="6",
    GDAL_HTTP_RETRY_DELAY="1",
    GDAL_HTTP_TIMEOUT="60",
    VSI_CACHE="FALSE",
)


def again(read, times=5, wait=1.0):
    """Runs read() until it works, at most so many times. Single requests out of a million fail."""
    for k in range(times):
        try:
            return read()
        except Exception as e:
            error = e
            time.sleep(wait * (1 + k))
    raise error


def in_processes(work, parts, processes, tasks=8, tries=10):
    """Runs work(part) for all parts side by side and gives the results as they come. What failed is tried again at the end, also when a
    process died, which mostly means that the memory was full. Each process ends after so many tasks to give its memory back."""
    left = dict(enumerate(parts))
    for attempt in range(tries):
        try:
            with cf.ProcessPoolExecutor(processes, mp_context=mp.get_context("spawn"), max_tasks_per_child=tasks) as pool:
                jobs = {pool.submit(work, part): k for k, part in left.items()}
                for job in cf.as_completed(jobs):
                    try:
                        result = job.result()
                    except cf.process.BrokenProcessPool:
                        raise
                    except Exception as e:
                        print("error, will be tried again:", repr(e)[:300], flush=True)
                        continue
                    del left[jobs[job]]
                    yield result
        except cf.process.BrokenProcessPool:
            print("a process died, starting again with the rest", flush=True)
        if not left:
            return
    print(len(left), "parts could not be done", flush=True)


def xyz(lat, lon):
    """Points on the unit sphere, for searching neighbours."""
    a, o = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    return np.c_[np.cos(a) * np.cos(o), np.cos(a) * np.sin(o), np.sin(a)]


def write_parquet(frame, path):
    """A run that stops half way must not leave a broken file."""
    frame.to_parquet(f"{path}.part")
    os.replace(f"{path}.part", path)
