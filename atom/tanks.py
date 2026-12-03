"""Öltanks auf Umbra-Radarbildern finden: YOLO-Segmentierung, Mask R-CNN oder beides kombiniert.

Kombiniert heißt: YOLO sagt, WO Tanks sind. Mask R-CNN zeichnet in diesen Kästen die genaue Grenze.
Die Modelle liegen in modelle/ und werden mit training/ erzeugt.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch

MODELLE = Path(__file__).resolve().parent.parent / "modelle"
GERAET = "mps" if torch.backends.mps.is_available() else "cpu"
KACHEL, SCHRITT = 640, 480


def strecken(a: np.ndarray) -> np.ndarray:
    """Radarhelligkeit auf 0 bis 255: Wurzel gegen den großen Unterschied zwischen hell und dunkel."""
    w = np.sqrt(a.astype(np.float32))
    hoch = np.percentile(w[a > 0], 99.5) if (a > 0).any() else 1
    return np.clip(w / max(hoch, 1) * 255, 0, 255).astype(np.uint8)


@lru_cache
def _yolo():
    from ultralytics import YOLO
    return YOLO(str(MODELLE / "tanks_yolo.pt"))


@lru_cache
def _maskrcnn():
    from torchvision.models.detection import maskrcnn_resnet50_fpn_v2
    n = maskrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None, num_classes=2, min_size=KACHEL, max_size=KACHEL, box_detections_per_img=150)
    n.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(MODELLE / "tanks_maskrcnn.pt", map_location="cpu").items()})
    return n.to(GERAET).eval()


def _ausschnitt(b: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.repeat(b[None].astype(np.float32) / 255, 3, 0)).to(GERAET)


def _umriss(maske: np.ndarray) -> np.ndarray | None:
    k, _ = cv2.findContours(maske.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    k = max(k, key=cv2.contourArea, default=None)
    return k[:, 0].astype(np.float32) if k is not None and cv2.contourArea(k) > 60 else None


def _yolo_kachel(b, schwelle):
    r = _yolo().predict(np.repeat(b[..., None], 3, 2), imgsz=KACHEL, conf=schwelle, iou=0.5, device=GERAET, verbose=False, max_det=200, retina_masks=True)[0]
    if r.masks is None:
        return []
    return [(float(c), k.cpu().numpy(), u.astype(np.float32)) for c, k, u in zip(r.boxes.conf, r.boxes.xyxy, r.masks.xy) if len(u) > 4]


def _maske_einsetzen(m: torch.Tensor, k: np.ndarray) -> np.ndarray | None:
    """28x28-Maske des Netzes auf die echte Kastengröße bringen."""
    x0, y0, x1, y1 = k
    b, h = max(int(round(x1 - x0)), 1), max(int(round(y1 - y0)), 1)
    g = cv2.resize(m.cpu().numpy(), (b, h), interpolation=cv2.INTER_LINEAR) > 0.5
    u = _umriss(np.pad(g, 1))
    return None if u is None else u - 1 + [x0, y0]


@torch.no_grad()
def _rcnn_kachel(b, schwelle):
    r = _maskrcnn()([_ausschnitt(b)])[0]
    aus = []
    for c, k, m in zip(r["scores"].cpu().numpy(), r["boxes"].cpu().numpy(), r["masks"][:, 0]):
        u = _umriss((m > 0.5).cpu().numpy()) if c >= schwelle else None
        if u is not None:
            aus.append((float(c), k, u))
    return aus


@torch.no_grad()
def _kombi_kachel(b, schwelle):
    funde = _yolo_kachel(b, schwelle)
    if not funde:
        return []
    n = _maskrcnn()
    bilder, _ = n.transform([_ausschnitt(b)])
    faktor = bilder.image_sizes[0][0] / b.shape[0]
    kaesten = torch.from_numpy(np.stack([f[1] for f in funde])).float().to(GERAET)
    f = n.roi_heads.mask_roi_pool(n.backbone(bilder.tensors), [kaesten * faktor], bilder.image_sizes)
    m = n.roi_heads.mask_predictor(n.roi_heads.mask_head(f))[:, 1].sigmoid()
    # Kein brauchbarer Umriss von Mask R-CNN: den von YOLO behalten
    return [(c, k, (lambda u: alt if u is None else u)(_maske_einsetzen(x, k))) for (c, k, alt), x in zip(funde, m)]


VERFAHREN = {"yolo": _yolo_kachel, "maskrcnn": _rcnn_kachel, "kombiniert": _kombi_kachel}


def _ueberlappung(a, b) -> float:
    """Schnitt geteilt durch den kleineren der beiden Kästen."""
    w = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return w / max(min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])), 1e-6)


def finden(bild: np.ndarray, verfahren: str = "kombiniert", schwelle: float = 0.4) -> list[dict]:
    """Ganzes Bild (bereits gestreckt, 0,6 m pro Pixel) kachelweise absuchen. Umrisse in Bildpixeln."""
    roh = []
    for y in range(0, max(bild.shape[0] - KACHEL + SCHRITT, 1), SCHRITT):
        for x in range(0, max(bild.shape[1] - KACHEL + SCHRITT, 1), SCHRITT):
            t = bild[y:y + KACHEL, x:x + KACHEL]
            if (t > 0).mean() < 0.3:
                continue
            h, b = t.shape
            if (h, b) != (KACHEL, KACHEL):
                t = np.pad(t, ((0, KACHEL - h), (0, KACHEL - b)))
            for c, k, u in VERFAHREN[verfahren](t, schwelle):
                # Am Kachelrand abgeschnittene Tanks weglassen, die Nachbarkachel sieht sie ganz
                if (k[0] < 3 and x) or (k[1] < 3 and y) or (k[2] > KACHEL - 3 and x + KACHEL < bild.shape[1]) or (k[3] > KACHEL - 3 and y + KACHEL < bild.shape[0]):
                    continue
                roh.append((c, k + [x, y, x, y], u + [x, y]))
    fest: list[dict] = []
    for c, k, u in sorted(roh, key=lambda f: -f[0]):
        if all(_ueberlappung(k, f["kasten"]) < 0.5 for f in fest):
            fest.append({"sicherheit": c, "kasten": k, "umriss": u})
    return fest
