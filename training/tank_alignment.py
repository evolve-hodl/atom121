"""Align every radar image with the map.

Umbra images are shifted by a few to a few dozen metres, depending on viewing angle and terrain height.
The script looks for the one shift per image at which the mapped tank outlines fit the image best:
bright edge on the rim, dark roof inside. Computed over all tanks at once (cross-correlation).
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import rasterio
from scipy.fft import irfft2, rfft2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tank_data as t  # noqa: E402

MAX = 90  # pixels, i.e. 54 m


def shift_px(image: np.ndarray, outlines: list[np.ndarray]) -> dict:
    g = cv2.GaussianBlur(image.astype(np.float32), (0, 0), 2.0)
    g -= cv2.GaussianBlur(g, (0, 0), 40)  # remove large-scale brightness
    pad_edges, inside = np.zeros(image.shape, np.float32), np.zeros(image.shape, np.float32)
    for u in outlines:
        p = [np.round(u).astype(np.int32)]
        cv2.fillPoly(inside, p, 1.0)
        cv2.polylines(pad_edges, p, True, 1.0, 4)
    inside[pad_edges > 0] = 0
    muster = pad_edges / max(pad_edges.sum(), 1) - inside / max(inside.sum(), 1)
    k = irfft2(rfft2(g) * np.conj(rfft2(muster)), s=g.shape)
    i = np.r_[-MAX:MAX + 1]
    panel = k[np.ix_(i, i)]
    y, x = np.unravel_index(panel.argmax(), panel.shape)
    second = panel.copy()
    second[max(0, y - 12):y + 13, max(0, x - 12):x + 13] = -np.inf
    return {"dx": int(i[x]), "dy": int(i[y]), "accuracy": float(panel.max() / panel.std()), "before": float(panel[MAX, MAX] / panel.std()), "second_best": float(second.max() / panel.std())}


if __name__ == "__main__":
    output = {}
    for p in sorted(t.Z.glob("*.tif")):
        with rasterio.open(p) as s:
            image, u = t.stretch(s.read(1)), t.tanks_raw(p.name.split("_")[0], s)
        u = [x for x in u if (x.min(0) > 100).all() and x[:, 0].max() < image.shape[1] - 100 and x[:, 1].max() < image.shape[0] - 100 and image[int(x[:, 1].mean()), int(x[:, 0].mean())] > 0]
        output[p.stem] = v = shift_px(image, u)
        print(p.stem, len(u), {k: round(w, 1) for k, w in v.items()}, flush=True)
    (t.Z / "alignment.json").write_text(json.dumps(output, indent=1))
