"""Find oil tanks on Umbra radar images: YOLO segmentation, Mask R-CNN or both combined.

Combined means: YOLO says WHERE tanks are. Mask R-CNN draws the exact boundary inside these boxes.
The models are in models/ and are produced by training/.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch

MODELS = Path(__file__).resolve().parent.parent / "models"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
TILE, STEP = 640, 480


def stretch(a: np.ndarray) -> np.ndarray:
    """Radar brightness to 0 to 255: square root to reduce the large difference between bright and dark."""
    w = np.sqrt(a.astype(np.float32))
    high = np.percentile(w[a > 0], 99.5) if (a > 0).any() else 1
    return np.clip(w / max(high, 1) * 255, 0, 255).astype(np.uint8)


@lru_cache
def _yolo():
    from ultralytics import YOLO
    return YOLO(str(MODELS / "tanks_yolo.pt"))


@lru_cache
def _maskrcnn():
    from torchvision.models.detection import maskrcnn_resnet50_fpn_v2
    n = maskrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None, num_classes=2, min_size=TILE, max_size=TILE, box_detections_per_img=150)
    n.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(MODELS / "tanks_maskrcnn.pt", map_location="cpu").items()})
    return n.to(DEVICE).eval()


def _window_area(b: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.repeat(b[None].astype(np.float32) / 255, 3, 0)).to(DEVICE)


def _outline(mask: np.ndarray) -> np.ndarray | None:
    k, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    k = max(k, key=cv2.contourArea, default=None)
    return k[:, 0].astype(np.float32) if k is not None and cv2.contourArea(k) > 60 else None


def _yolo_tile(b, threshold):
    r = _yolo().predict(np.repeat(b[..., None], 3, 2), imgsz=TILE, conf=threshold, iou=0.5, device=DEVICE, verbose=False, max_det=200, retina_masks=True)[0]
    if r.masks is None:
        return []
    return [(float(c), k.cpu().numpy(), u.astype(np.float32)) for c, k, u in zip(r.boxes.conf, r.boxes.xyxy, r.masks.xy) if len(u) > 4]


def _mask_paste_in(m: torch.Tensor, k: np.ndarray) -> np.ndarray | None:
    """Bring the network's 28x28 mask to the real box size."""
    x0, y0, x1, y1 = k
    b, h = max(int(round(x1 - x0)), 1), max(int(round(y1 - y0)), 1)
    g = cv2.resize(m.cpu().numpy(), (b, h), interpolation=cv2.INTER_LINEAR) > 0.5
    u = _outline(np.pad(g, 1))
    return None if u is None else u - 1 + [x0, y0]


@torch.no_grad()
def _rcnn_tile(b, threshold):
    r = _maskrcnn()([_window_area(b)])[0]
    output = []
    for c, k, m in zip(r["scores"].cpu().numpy(), r["boxes"].cpu().numpy(), r["masks"][:, 0]):
        u = _outline((m > 0.5).cpu().numpy()) if c >= threshold else None
        if u is not None:
            output.append((float(c), k, u))
    return output


@torch.no_grad()
def _combined_tile(b, threshold):
    findings = _yolo_tile(b, threshold)
    if not findings:
        return []
    n = _maskrcnn()
    images, _ = n.transform([_window_area(b)])
    factor = images.image_sizes[0][0] / b.shape[0]
    box_list = torch.from_numpy(np.stack([f[1] for f in findings])).float().to(DEVICE)
    f = n.roi_heads.mask_roi_pool(n.backbone(images.tensors), [box_list * factor], images.image_sizes)
    m = n.roi_heads.mask_predictor(n.roi_heads.mask_head(f))[:, 1].sigmoid()
    # No usable outline from Mask R-CNN: keep the one from YOLO
    return [(c, k, (lambda u: alt if u is None else u)(_mask_paste_in(x, k))) for (c, k, alt), x in zip(findings, m)]


METHOD_OF = {"yolo": _yolo_tile, "maskrcnn": _rcnn_tile, "combined": _combined_tile}


def _overlap(a, b) -> float:
    """Intersection divided by the smaller of the two boxes."""
    w = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return w / max(min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])), 1e-6)


def find(image: np.ndarray, method_of: str = "combined", threshold: float = 0.4) -> list[dict]:
    """Search a whole image (already stretched, 0.6 m per pixel) tile by tile. Outlines in image pixels."""
    raw = []
    for y in range(0, max(image.shape[0] - TILE + STEP, 1), STEP):
        for x in range(0, max(image.shape[1] - TILE + STEP, 1), STEP):
            t = image[y:y + TILE, x:x + TILE]
            if (t > 0).mean() < 0.3:
                continue
            h, b = t.shape
            if (h, b) != (TILE, TILE):
                t = np.pad(t, ((0, TILE - h), (0, TILE - b)))
            for c, k, u in METHOD_OF[method_of](t, threshold):
                # Skip tanks cut off at the tile edge, the neighbouring tile sees them in full
                if (k[0] < 3 and x) or (k[1] < 3 and y) or (k[2] > TILE - 3 and x + TILE < image.shape[1]) or (k[3] > TILE - 3 and y + TILE < image.shape[0]):
                    continue
                raw.append((c, k + [x, y, x, y], u + [x, y]))
    fixed: list[dict] = []
    for c, k, u in sorted(raw, key=lambda f: -f[0]):
        if all(_overlap(k, f["box"]) < 0.5 for f in fixed):
            fixed.append({"confidence": c, "box": k, "outline": u})
    return fixed
