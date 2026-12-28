"""Second test of new construction in the app: does it find large construction sites that people outlined, also on land that was built up before?

  construction_sites_test.py IMAGES TEST             the trees alone, result goes into models/new_construction_combined.json as "construction sites"
  construction_sites_test.py IMAGES TEST network     together with the worldwide network, into models/new_construction_network.json

IMAGES   folder with the windows of the test as world_change_data.py stores them (up to three images per year), and the land cover of 2018 as io2018
TEST     folder with windows.npz (names, country), outlines.npz (window, hectares, start, pixels of every outline) and evidence.npz (world_change_evidence.py)

412 sites of the IARPA SMART Heavy Construction Dataset (MIT licence) in Thailand, Colombia, Ecuador, Peru, Nigeria and Bolivia. These countries are reserved
in training/reserved_sites.json, nothing was ever trained or tuned there, and it should stay that way. A site is found if at least a third of its outline is
marked. Land outside the outlines was not searched completely by those people, so false patches cannot be counted here: that is what combined_test.py is for.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

W = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(W), str(W / "training")]
from atom import combined as c, construction_network, model  # noqa: E402
from place_scores import combined_layers, network_maps, seen  # noqa: E402
from world_change_layers import BUILT, load_evidence  # noqa: E402

FOUND = 1 / 3


def ask_trees(job) -> np.ndarray | None:
    path, evidence, _ = job
    c.THREADS = 1
    if path.exists():
        d = np.load(path)
        return c.probability(combined_layers(d, evidence), seen(d))


def shares(p: np.ndarray, threshold: float, path: Path, outlines) -> list[tuple[float, float]]:
    """For every outline of a window: share that is marked (NaN = hardly any image), share that was built up before."""
    p, built = p.ravel(), np.load(path)["io2018"].ravel() == BUILT
    return [((p[at][np.isfinite(p[at])] > threshold).mean() if np.isfinite(p[at]).mean() > 0.5 else np.nan, built[at].mean()) for at in outlines]


def summary(found: np.ndarray, window: np.ndarray) -> dict:
    """Share of the sites found, with the range that holds in 95 % of 1,000 random choices of windows."""
    z, rows = np.random.default_rng(0), [np.flatnonzero(window == w) for w in np.unique(window)]
    draws = [found[np.concatenate([rows[i] for i in z.integers(0, len(rows), len(rows))])].mean() for _ in range(1000)]
    return {"found": round(float(found.mean()), 3), "range": np.quantile(draws, [0.025, 0.975]).round(3).tolist(), "sites": len(found)}


def main():
    images, test, network = Path(sys.argv[1]), Path(sys.argv[2]), "network" in sys.argv[3:]
    path = model.FOLDER / f"{construction_network.NAME if network else c.NAME}.json"
    info, evidence = json.loads(path.read_text()), load_evidence(test / "evidence.npz")
    if network and "all data" not in info.get("thresholds", {}):
        sys.exit("The network has no say in the app, see construction_network_test.py. There is nothing to measure.")
    names, country = (np.load(test / "windows.npz")[k] for k in ("names", "country"))
    o = np.load(test / "outlines.npz")
    pixels = [o["pixels"][a:b] for a, b in zip(o["start"], o["start"][1:])]
    used = np.unique(o["window"])
    jobs = [(images / names[w], evidence.get(names[w]), [pixels[k] for k in np.flatnonzero(o["window"] == w)]) for w in used]
    rows, threshold = [], info["threshold"] if not network else info["thresholds"]["all data"]["together"]
    with ProcessPoolExecutor() as pool:
        for (image, e, outlines), p in zip(jobs, pool.map(ask_trees, jobs, chunksize=4)):
            if network and p is not None:
                p = construction_network.together(p, *network_maps(np.load(image), e), info["thresholds"]["all data"])
            rows += [(np.nan, np.nan)] * len(outlines) if p is None else shares(p, threshold, image, outlines)
    order = np.concatenate([np.flatnonzero(o["window"] == w) for w in used])
    window, hectares, (marked, built) = o["window"][order], o["hectares"][order], np.array(rows).T
    ok, found = np.isfinite(marked), marked >= FOUND
    groups = {"all": ok, "on land built up before": built >= 0.7, "on open land": built <= 0.3, "under 1 ha": hectares < 1, "1 to 3 ha": (hectares >= 1) & (hectares < 3), "over 3 ha": hectares >= 3,
              **{str(v): country[window] == v for v in np.unique(country)}}
    info["construction sites"] = {k: summary(found[ok & m], window[ok & m]) for k, m in groups.items()}
    path.write_text(json.dumps(info, indent=1))
    print(json.dumps(info["construction sites"], indent=1))


if __name__ == "__main__":
    main()
