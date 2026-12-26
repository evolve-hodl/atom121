"""Better answers for newly developed land in the training windows of world_change_data.py: only where the land cover map and the combined model agree.

  world_change_answers.py WINDOWS EVIDENCE.npz OUT.npz [SOLAR.npz] [OWN.npz]

WINDOWS   the folder with the windows
EVIDENCE  made for them by world_change_evidence.py
SOLAR     new solar parks in them, made by world_change_solar.py
OWN       finished answers for the windows that the combined model learned from (names, developed). It must not judge those itself, so each of them
          was judged by trees trained on the other windows only
Also needs the model of the app, models/new_construction_combined.npz (atom/combined.py). No graphics card, a few minutes.

Why: a large network learns the mistakes of its answers by heart. After 3,000 steps with the checked map it repeated 67 % of the map's wrong new land at
the 116 places checked by eye, and it found 25 % of the new land that the map misses. The combined model is too small to copy single mistakes (48 % and
42 %), so it can tell which answers are doubtful. Those are left out:

  at the places checked by eye            checked map    where both agree
  called new and really new               74 %           83 %
  really new, but called unchanged        43 %           13 %
  really new, left open                    8 %           42 %

Of the other windows, only one in forty lies within 4 km of one that the combined model learned from.
world_change_training.py uses the result with ATOM_ANSWERS=agreed, from data/training/world_change/developed.npz.

out.npz: names, developed (256 x 256 per window: 1 = built up, cleared or covered with solar panels, 0 = as it was, 255 = open, not learned from)
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

W = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(W), str(W / "training")]
from atom import combined as c  # noqa: E402
from place_scores import combined_layers, seen  # noqa: E402
from world_change_layers import agreed, check_answers, load_answers, load_evidence  # noqa: E402


def answer(job) -> np.ndarray:
    path, evidence, solar = job
    c.THREADS = 1  # every window has its own process already
    d = np.load(path)
    verdict = c.probability(combined_layers(d, evidence), seen(d))
    return agreed(check_answers(np.stack([d[k] for k in ("building", "developed", "cleared")]), evidence), verdict, solar)


def main():
    windows, evidence, out = sorted(Path(sys.argv[1]).glob("*.npz")), load_evidence(sys.argv[2]), Path(sys.argv[3])
    solar = load_answers(sys.argv[4], "solar") if len(sys.argv) > 4 else {}
    own = load_answers(sys.argv[5], "developed") if len(sys.argv) > 5 else {}
    windows = [p for p in windows if p.name not in own] + [p for p in windows if p.name in own]
    if not c.available():
        sys.exit(f"{c.model.FOLDER / c.NAME}.npz and .json are missing, this is the combined model of the app")
    start, found = time.time(), []
    with ProcessPoolExecutor() as pool:
        for y in pool.map(answer, [(p, evidence.get(p.name), solar.get(p.name)) for p in windows if p.name not in own], chunksize=8):
            found.append(y)
            if len(found) % 500 == 0:
                print(f"{len(found)}/{len(windows)} windows after {(time.time() - start) / 60:.1f} min", flush=True)
    found = np.stack(found + [own[p.name] for p in windows if p.name in own])
    np.savez_compressed(out, names=[p.name for p in windows], developed=found)
    print(f"{len(windows)} windows, {sum(p.name in own for p in windows)} of them with finished answers: {(found == 1).mean():.2%} of the land is new, {(found == 255).mean():.1%} is left open, {(found == 1).any((1, 2)).sum()} windows show something new")


if __name__ == "__main__":
    main()
