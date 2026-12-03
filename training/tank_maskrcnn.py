"""Fine-tune Mask R-CNN on the same radar tiles (start: pretrained on everyday photos)."""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

W = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(W / "training"))
from land_cover_training import STOP, checkpoint  # noqa: E402

Y = W / "data/training/tanks/yolo"
DEVICE = "mps"


def new_net(pretrained_net=True):
    n = maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained_net else None, weights_backbone=None,
                                 min_size=640, max_size=640, box_detections_per_img=150)
    n.roi_heads.box_predictor = FastRCNNPredictor(n.roi_heads.box_predictor.cls_score.in_features, 2)
    n.roi_heads.mask_predictor = MaskRCNNPredictor(n.roi_heads.mask_predictor.conv5_mask.in_channels, 256, 2)
    return n


def read(p: Path, z=None):
    b = cv2.imread(str(p), 0)
    masks, box_list = [], []
    for row in (Y / "labels" / p.parent.name / f"{p.stem}.txt").read_text().splitlines():
        u = (np.array(row.split()[1:], float).reshape(-1, 2) * 640).round().astype(np.int32)
        m = np.zeros(b.shape, np.uint8)
        cv2.fillPoly(m, [u], 1)
        masks.append(m)
    m = np.stack(masks) if masks else np.zeros((0, *b.shape), np.uint8)
    b = b.astype(np.float32) / 255
    if z is not None:
        k = z.integers(4)
        b, m = np.rot90(b, k), np.rot90(m, k, (1, 2))
        if z.random() < 0.5:
            b, m = b[:, ::-1], m[:, :, ::-1]
        b = np.clip(b * (1 + 0.3 * z.uniform(-1, 1)), 0, 1)
    good = []
    for i, x in enumerate(m):
        s, t = np.where(x.any(0))[0], np.where(x.any(1))[0]
        if len(s) and s[-1] - s[0] > 4 and t[-1] - t[0] > 4:
            box_list.append([s[0], t[0], s[-1] + 1, t[-1] + 1])
            good.append(i)
    return torch.from_numpy(np.repeat(b[None].copy(), 3, 0)), {"boxes": torch.tensor(box_list, dtype=torch.float32).reshape(-1, 4), "labels": torch.ones(len(good), dtype=torch.int64),
                                                              "masks": torch.from_numpy(m[good].copy())}


if __name__ == "__main__":
    steps, gr = int(sys.argv[1]) if len(sys.argv) > 1 else 5000, 3
    target = W / "data/training/runs/maskrcnn.pt"
    target.parent.mkdir(parents=True, exist_ok=True)
    images = sorted((Y / "images/train").glob("*.png"))
    net = new_net().to(DEVICE).train()
    opt = torch.optim.SGD([p for p in net.parameters() if p.requires_grad], 0.006, momentum=0.9, weight_decay=1e-4)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 0.006, steps, pct_start=0.08)
    start = 0
    if target.exists():
        d = torch.load(target, map_location="cpu")
        net.load_state_dict(d["net"])
        opt.load_state_dict(d["opt"])
        plan.load_state_dict(d["plan"])
        start = d["step"]
    t0, total = time.time(), []

    def fetch(i):
        z = np.random.default_rng(i)
        return [read(images[z.integers(len(images))], z) for _ in range(gr)]
    with ThreadPoolExecutor(4) as p:
        wait = [p.submit(fetch, start + i) for i in range(8)]
        for i in range(start + 1, steps + 1):
            part = wait.pop(0).result()
            wait.append(p.submit(fetch, i + 8))
            v = net([b.to(DEVICE) for b, _ in part], [{k: w.to(DEVICE) for k, w in s.items()} for _, s in part])
            g = sum(v.values())
            opt.zero_grad()
            g.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            plan.step()
            total.append(g.item())
            if i % 250 == 0 or i == 20:
                print(i, f"{time.time() - t0:.0f}s loss {np.mean(total[-250:]):.3f}", {k: round(w.item(), 3) for k, w in v.items()}, flush=True)
            halt = STOP.exists()
            if i % 200 == 0 or i == steps or halt:
                checkpoint(target, net, opt, plan, i)
            if halt:
                print("stopped at", i, flush=True)
                sys.exit(3)
    torch.save({k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in net.state_dict().items()}, W / "models/tanks_maskrcnn.pt")
