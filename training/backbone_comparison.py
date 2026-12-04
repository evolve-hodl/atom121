"""Which foundation model is suitable as a universal backbone?   backbone_comparison.py unet|terramind_tiny|terramind_small|prithvi_tiny

Equal conditions for all: the same expert maps, the same number of steps, the same task (land cover, 6 classes).
Selection uses the validation part. The official test part (399 places) is measured exactly once per model at the end.
Only data that permits commercial use is used for training (Dynamic World Expert, CC BY 4.0). The U-Net is the reference: same structure as
the current app model, but without ImageNet starting weights, so it learns from zero.
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

W = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(W / "training"))
from land_cover_training import DW, DEVICE, STOP, evaluate, read_dw, checkpoint  # noqa: E402

N, GR, STEPS = 224, 12, int(sys.argv[2]) if __name__ == "__main__" and len(sys.argv) > 2 else 3000
BANDS = ["BLUE", "GREEN", "RED", "NIR_BROAD", "SWIR_1", "SWIR_2"]


class DecoderHead(nn.Module):
    """Turns the backbone's coarse features (1 value per 16x16 pixels) back into a sharp map.

    Four levels of the backbone plus a small convolution branch directly on the image for fine edges.
    """

    def __init__(self, backbone, width_px, layers, classes=6, factor=1.0):
        super().__init__()
        self.backbone, self.layers = backbone, layers
        self.register_buffer("factor", torch.tensor(factor))
        self.proj_in = nn.ModuleList([nn.Conv2d(width_px, 96, 1) for _ in layers])

        def block(a, b, s=1):
            return nn.Sequential(nn.Conv2d(a, b, 3, s, 1), nn.GroupNorm(8, b), nn.GELU(), nn.Conv2d(b, b, 3, 1, 1), nn.GroupNorm(8, b), nn.GELU())
        self.fine1, self.fine2, self.fine4, self.fine8 = block(6, 32), block(32, 48, 2), block(48, 64, 2), block(64, 96, 2)
        self.mix = block(96 * len(layers), 128)
        self.up8, self.up4, self.up2, self.up1 = block(128 + 96, 96), block(96 + 64, 64), block(64 + 48, 48), block(48 + 32, 32)
        self.output = nn.Conv2d(32, classes, 1)

    def forward(self, x):
        o = self.backbone(x)
        h = x.shape[-1] // 16
        g = []
        for i, e in zip(self.layers, self.proj_in):
            t = o[i]
            t = t[:, -h * h:]  # drop the extra token in front, if there is one
            g.append(e(t.transpose(1, 2).reshape(x.shape[0], -1, h, h)))
        a = self.fine1(x)
        b = self.fine2(a)
        c = self.fine4(b)
        d = self.fine8(c)

        def high(v, target):
            return torch.cat([F.interpolate(v, size=target.shape[-2:], mode="bilinear"), target], 1)
        v = self.mix(torch.cat(g, 1))
        return self.output(self.up1(high(self.up2(high(self.up4(high(self.up8(high(v, d)), c)), b)), a)))


def construct(name):
    """Returns the network and (mean, standard deviation) in reflectance."""
    if name == "unet":
        import segmentation_models_pytorch as smp
        return smp.Unet("resnet18", encoder_weights=None, in_channels=6, classes=6, decoder_channels=(128, 96, 64, 48, 32)), ([0.18] * 6, [0.15] * 6)
    from terratorch.registry import BACKBONE_REGISTRY
    if name.startswith("terramind"):
        from terratorch.models.backbones.terramind.model import terramind_register as r
        k = BACKBONE_REGISTRY.build(f"terratorch_{name.replace('_', '_v1_')}", pretrained=True, modalities=["S2L2A"], bands={"S2L2A": BANDS})
        s = official_stats(r)
        return DecoderHead(k, k.out_channels[0], [2, 5, 8, 11]), s
    from terratorch.models.backbones import prithvi_vit as p
    k = BACKBONE_REGISTRY.build("terratorch_prithvi_eo_v2_tiny_tl", pretrained=True, num_frames=1, bands=["BLUE", "GREEN", "RED", "NIR_NARROW", "SWIR_1", "SWIR_2"])
    return DecoderHead(k, k.out_channels[0], [2, 5, 8, 11]), ([v / 1e4 for v in p.PRITHVI_V2_MEAN], [v / 1e4 for v in p.PRITHVI_V2_STD])


def official_stats(r):
    """Mean and standard deviation used to pretrain TerraMind, for our 6 of the 12 bands."""
    b = [1, 2, 3, 7, 10, 11]  # B02 B03 B04 B08 B11 B12 in the order B01 to B12 (without B10)
    return tuple([d["untok_sen2l2a@224"][i] / 1e4 for i in b] for d in (r.v1_pretraining_mean, r.v1_pretraining_std))


def prepare(b, m, s):
    return np.nan_to_num((np.clip(b.astype(np.float32), -0.05, 1.2) - m) / s, nan=0.0)


def matrix(net, samples, m, s):
    """Whole 510x510 map from overlapping 224 tiles, so that all models are tested in the same way."""
    k = np.zeros((6, 6))
    net.eval()
    start = [0, 143, 286]
    with torch.no_grad():
        for b, target in samples:
            x = prepare(b, m, s)
            p = np.zeros((6, *target.shape), np.float32)
            t = torch.from_numpy(np.stack([x[:, i:i + N, j:j + N] for i in start for j in start])).to(DEVICE)
            o = net(t).softmax(1).cpu().numpy()
            for (i, j), v in zip([(i, j) for i in start for j in start], o):
                p[:, i:i + N, j:j + N] += v
            predicted, ok = p.argmax(0), target != 255
            k += np.bincount(target[ok].astype(int) * 6 + predicted[ok], minlength=36).reshape(6, 6)
    net.train()
    return k


if __name__ == "__main__":
    name = sys.argv[1]
    torch.manual_seed(0)
    net, (m, s) = construct(name)
    m, s = (np.array(v, np.float32)[:, None, None] for v in (m, s))
    net = net.to(DEVICE).train()
    backbone = [p for n, p in net.named_parameters() if n.startswith("backbone.")]
    rest = [p for n, p in net.named_parameters() if not n.startswith("backbone.")]
    groups = [{"params": rest, "lr": 6e-4}] + ([{"params": backbone, "lr": 8e-5}] if backbone else [])
    opt = torch.optim.AdamW(groups, weight_decay=0.02)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, [g["lr"] for g in groups], STEPS, pct_start=0.1)
    print(name, f"{sum(p.numel() for p in net.parameters()) / 1e6:.1f} M parameters, of which backbone {sum(p.numel() for p in backbone) / 1e6:.1f}", flush=True)
    files = sorted((DW / "train").glob("*.npz"))
    val = [read_dw(p, "sentinel2") for p in sorted((DW / "val").glob("*.npz"))[::3]]
    as_of, start = W / f"data/training/runs/backbone_{name}.pt", 0
    if as_of.exists():
        d = torch.load(as_of, map_location="cpu")
        net.load_state_dict(d["net"])
        opt.load_state_dict(d["opt"])
        plan.load_state_dict(d["plan"])
        start = d["step"]
        print("resuming from", start, flush=True)

    def fetch(i):
        z = np.random.default_rng(i)
        X, Y = [], []
        for _ in range(GR):
            b, y = read_dw(files[z.integers(len(files))], "sentinel2")
            i0, j0, k = z.integers(0, 510 - N), z.integers(0, 510 - N), z.integers(4)
            b, y = np.rot90(b[:, i0:i0 + N, j0:j0 + N], k, (1, 2)), np.rot90(y[i0:i0 + N, j0:j0 + N], k)
            if z.random() < 0.5:
                b, y = b[:, :, ::-1], y[:, ::-1]
            b = b.astype(np.float32) * (1 + 0.1 * z.standard_normal() + 0.04 * z.standard_normal((6, 1, 1)))  # change the brightness slightly
            X.append(prepare(b, m, s))
            Y.append(y.copy())
        return torch.from_numpy(np.stack(X).astype(np.float32)), torch.from_numpy(np.stack(Y)).long()
    t0 = time.time()
    with ThreadPoolExecutor(5) as p:
        wait = [p.submit(fetch, start + i) for i in range(10)]
        for i in range(start + 1, STEPS + 1):
            x, y = (v.to(DEVICE) for v in wait.pop(0).result())
            wait.append(p.submit(fetch, i + 10))
            v = F.cross_entropy(net(x), y, ignore_index=255, label_smoothing=0.05)
            opt.zero_grad()
            v.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            plan.step()
            halt = STOP.exists()
            if i % 250 == 0 or halt:
                checkpoint(as_of, net, opt, plan, i)
            if halt:
                print("stopped at", i, flush=True)
                sys.exit(3)
            if i % 1000 == 0 or i == 50:
                print(f"{i} {time.time() - t0:.0f}s loss {v.item():.3f} validation ", evaluate(matrix(net, val, m, s)) if i > 50 else "", flush=True)
    check = evaluate(matrix(net, val, m, s))
    e = evaluate(matrix(net, (read_dw(q, "sentinel2") for q in sorted((DW / "test").glob("*.npz"))), m, s))
    print("TEST", name, e, flush=True)
    path = W / "models/backbone_comparison.json"
    every = json.loads(path.read_text()) if path.exists() else {}
    every[name] = {"parameters_m": round(sum(p.numel() for p in net.parameters()) / 1e6, 1), "steps": STEPS, "validation_correct": float(check["correct"]), "test": json.loads(json.dumps(e, default=float))}
    path.write_text(json.dumps(every, ensure_ascii=False, indent=1))
