"""Simple file cache, so that images are only downloaded once.

Files are stored in data/cache/. The folder can be deleted at any time.
"""
from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

CACHE_FOLDER = Path(__file__).resolve().parent.parent / "data" / "cache"


def slug(*parts) -> str:
    text = "_".join(str(t) for t in parts)
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", text)


def _path(section: str, key: str, suffix: str) -> Path:
    folder = CACHE_FOLDER / section
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{key}.{suffix}"


def load_image(key: str) -> dict | None:
    path = _path("images", key, "npz")
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as d:
        meta = json.loads(str(d["meta"]))
        if meta.get("empty"):
            # Older entries lack "checked": they may stand for a failed download, so they are tried once more
            return {"empty": True} if meta.get("checked") else None
        bands = {k[2:]: d[k] for k in d.files if k.startswith("b_")}
    return {"bands": bands, "meta": meta}


def save_image(key: str, image: dict | None) -> None:
    path = _path("images", key, "npz")
    if image is None:  # remember that there is nothing for this year
        np.savez_compressed(path, meta=json.dumps({"empty": True, "checked": True}))
        return
    arrays = {f"b_{k}": v.astype(np.float32) for k, v in image["bands"].items()}
    np.savez_compressed(path, meta=json.dumps(image["meta"]), **arrays)


def refresh_image(key: str, image: dict, lat: float, lon: float) -> dict:
    """Add newly introduced bands to a stored image. Without internet it stays as it is."""
    from atom.sources import satellite
    try:
        if satellite.complement(image, lat, lon):
            save_image(key, image)
    except Exception as e:
        print(f"[cache] {key}: {e!r}")
    return image


def with_retries(f, *a, attempts: int = 4):
    """f(*a), tried again after an error, with a longer pause every time. The last error is passed on."""
    for v in range(attempts):
        try:
            return f(*a)
        except Exception:
            if v == attempts - 1:
                raise
            time.sleep(3 + 5 * v)


def collect(section: str, key: str, tasks: dict, parallel: int = 4, attempts: int = 4) -> dict:
    """Run many small requests and store every result immediately: {name: function without arguments} -> {name: result}.

    Network errors are retried. If one request fails for good, the others stay stored and only that one is missing next time.
    """
    d = load_json(section, key) or {}
    bare = {n: f for n, f in tasks.items() if n not in d}
    failed = None
    if bare:
        with ThreadPoolExecutor(parallel) as pool:
            for n, future in {n: pool.submit(with_retries, f, attempts=attempts) for n, f in bare.items()}.items():
                try:
                    d[n] = future.result()
                    save_json(section, key, d)
                except Exception as e:
                    failed = e
        if failed:
            raise RuntimeError(f"{section} {key}: {sum(n not in d for n in tasks)} of {len(tasks)} requests missing") from failed
    return {n: d[n] for n in tasks}


def load_json(section: str, key: str):
    path = _path(section, key, "json")
    return json.loads(path.read_text()) if path.exists() else None


def save_json(section: str, key: str, data) -> None:
    _path(section, key, "json").write_text(json.dumps(data, ensure_ascii=False, indent=1))
