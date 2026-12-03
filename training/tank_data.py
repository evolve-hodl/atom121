"""Make training tiles for tank detection from Umbra radar images and OpenStreetMap outlines."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import rasterio
from rasterio.warp import transform

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from atom.tanks import stretch  # noqa: E402

Z = ROOT / "data/training/tanks"
TILE, STEP = 640, 480
MIN_DIAMETER = 12.0  # metres, smaller containers can hardly be told apart from pipes in the 0.6 m radar image
TRAIN, VAL, TEST = ["Antwerp", "Hamburg"], 0.15, ["Rotterdam", "Jebel"]


def tanks(port: str, image) -> list[np.ndarray]:
    """Outlines in pixel coordinates, with the position correction of this image (see tank_alignment.py)."""
    alignment = json.loads((Z / "alignment.json").read_text())[Path(image.name).stem]
    return [u + [alignment["dx"], alignment["dy"]] for u in tanks_raw(port, image)]


def tanks_raw(port: str, image) -> list[np.ndarray]:
    """Outlines as they should lie according to the map."""
    output = []
    for t in json.loads((Z / f"{port}_osm.json").read_text())["tanks"]:
        x, y = transform("EPSG:4326", image.crs, [p["lon"] for p in t["geometry"]], [p["lat"] for p in t["geometry"]])
        if ((max(x) - min(x)) + (max(y) - min(y))) / 2 >= MIN_DIAMETER:
            s, z = ~image.transform * (np.array(x), np.array(y))
            u = np.stack([s, z], 1)
            f, l = cv2.contourArea(u.astype(np.float32)), cv2.arcLength(u.astype(np.float32), True)
            if l and 4 * np.pi * f / l**2 > 0.82:  # only round containers, no basins and buildings
                output.append(u)
    return output


def in_tile(outlines, x0, y0, n=TILE):
    """Outlines that lie at least 60% inside the tile."""
    output = []
    for u in outlines:
        v = u - [x0, y0]
        if v.max(0).min() < 0 or v.min(0).max() > n:
            continue
        g = cv2.contourArea(v.astype(np.float32))
        w = np.clip(v, 0, n - 1)
        if g > 0 and cv2.contourArea(w.astype(np.float32)) > 0.6 * g:
            output.append(w)
    return output


if __name__ == "__main__":
    output = Z / "yolo"
    z = np.random.default_rng(3)
    num = {"train": [0, 0], "val": [0, 0]}
    for part in num:
        (output / f"images/{part}").mkdir(parents=True, exist_ok=True)
        (output / f"labels/{part}").mkdir(parents=True, exist_ok=True)
    for path in sorted(Z.glob("*.tif")):
        port = path.name.split("_")[0]
        if port not in TRAIN:
            continue
        with rasterio.open(path) as s:
            image, outlines = stretch(s.read(1)), tanks(port, s)
        for y0 in range(0, image.shape[0] - TILE, STEP):
            for x0 in range(0, image.shape[1] - TILE, STEP):
                k = image[y0:y0 + TILE, x0:x0 + TILE]
                if (k > 0).mean() < 0.9:
                    continue
                u = in_tile(outlines, x0, y0)
                if not u and z.random() > 0.12:  # keep some empty tiles, so that the model also learns to say no
                    continue
                # validation part by place, not by capture: a fixed strip of the port
                part = "val" if (y0 // STEP) % 7 == 3 else "train"
                name = f"{path.stem}_{y0}_{x0}"
                cv2.imwrite(str(output / f"images/{part}/{name}.png"), np.repeat(k[..., None], 3, 2))
                (output / f"labels/{part}/{name}.txt").write_text("\n".join("0 " + " ".join(f"{v:.5f}" for v in (w / TILE).ravel()) for w in u))
                num[part][0] += 1
                num[part][1] += len(u)
    (output / "data.yaml").write_text(f"path: {output}\ntrain: images/train\nval: images/val\nnames:\n  0: tank\n")
    print("tiles and tanks", num)
