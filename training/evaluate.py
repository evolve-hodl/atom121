"""Measure accuracy: how well does a method find new construction that people marked in the image?"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from atom.analysis import indices  # noqa: E402

O = ROOT / "data/training/oscd"
TRAIN = "aguasclaras,bercy,bordeaux,nantes,paris,rennes,saclay_e,abudhabi,cupertino,pisa,beihai,hongkong,beirut,mumbai".split(",")
TEST = "brasilia,montpellier,norcia,rio,saclay_w,valencia,dubai,lasvegas,milano,chongqing".split(",")
BANDS = ["blue", "green", "red", "nir", "swir", "swir2"]


def load(name: str) -> dict | None:
    p = O / f"{name}.npz"
    if not p.exists():
        return None
    d = np.load(p)
    return {"mask": d["mask"], "b1": d["image1"].astype(np.float32), "b2": d["image2"].astype(np.float32), "scl1": d["scl1"], "scl2": d["scl2"]}


def valid(d: dict) -> np.ndarray:
    bad = [0, 1, 3, 8, 9, 10]
    return ~np.isin(d["scl1"], bad) & ~np.isin(d["scl2"], bad) & ~np.isnan(d["b1"]).any(0) & ~np.isnan(d["b2"]).any(0)


def numbers(tp: float, fp: float, fn: float) -> dict:
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-9)}


def assess(method_of, cities=TEST, single=True) -> dict:
    """method_of(data) -> mask. Only counts pixels that are cloud-free in both images."""
    s = np.zeros(3)
    for n in cities:
        d = load(n)
        if d is None:
            continue
        ok, target = valid(d), d["mask"]
        predicted = method_of(d) & ok
        z = np.array([(predicted & target).sum(), (predicted & ~target).sum(), (~predicted & target & ok).sum()], float)
        s += z
        if single:
            k = numbers(*z)
            print(f"  {n:12s} reported {predicted.mean():6.1%}  actually {target[ok].mean():6.1%}  precision {k['precision']:.2f}  recall {k['recall']:.2f}  F1 {k['f1']:.2f}")
    return numbers(*s)


def alt(ground="normal"):
    def f(d):
        a, b = (indices.classes(dict(zip(BANDS, np.where(valid(d), d[k], np.nan))), ground) for k in ("b1", "b2"))
        return a["valid"] & b["valid"] & b["built"] & ~a["built"]
    return f


if __name__ == "__main__":
    for ground in ("normal", "desert"):
        print("Previous method,", ground)
        print("  Total", {k: round(v, 3) for k, v in assess(alt(ground)).items()})
