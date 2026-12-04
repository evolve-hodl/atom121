"""Train the land cover model (U-Net with ResNet-18).  Usage: land_cover_training.py sentinel2|landsat

Input: 6 bands (blue, green, red, near infrared, 2x shortwave infrared). Output: probability per class and pixel.
Target: maps drawn by experts (Dynamic World Expert). Tested on the official test part (409 places, majority vote).
Landsat: the same images coarsened to 30 m, plus real Landsat images with ESA WorldCover as the target.
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
DW, WC = ROOT / "data/training/dw", ROOT / "data/training/land_cover"
CLASSES = ["Forest", "Grass and shrub", "Cropland", "Built-up", "Bare soil", "Water"]
DW_TO = np.full(256, 255, np.uint8)
DW_TO[[1, 2, 3, 4, 5, 6, 7, 8]] = [5, 0, 1, 1, 2, 1, 3, 4]
WC_TO = np.full(256, 255, np.uint8)
WC_TO[[10, 20, 30, 90, 95, 100, 40, 50, 60, 80]] = [0, 1, 1, 1, 1, 1, 2, 3, 4, 5]
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


STOP = ROOT / "data/training/runs/STOP"  # if this file exists, all runs save and stop


def checkpoint(path, net, opt, plan, step) -> None:
    """Write completely first, then rename. If the Mac shuts down in between, the old version stays intact."""
    tmp = path.with_suffix(".part")
    torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "plan": plan.state_dict(), "step": step}, tmp)
    tmp.replace(path)


def scale_reflectance(b: np.ndarray) -> np.ndarray:
    """Bring reflectance to roughly -1 to 3, gaps to 0."""
    return np.nan_to_num((np.clip(b.astype(np.float32), -0.05, 1.2) - 0.18) / 0.15, nan=0.0)


def read_dw(p, sensor):
    d = np.load(p)
    b, s = d["image"], DW_TO[d["target"]]
    s = np.where(np.isin(d["scl"], [0, 1, 3, 8, 9, 10]) | np.isnan(b[0]), 255, s).astype(np.uint8)
    if sensor == "landsat":  # combine 3x3 pixels: mean, target = value in the middle if the block is uniform
        b = np.nanmean(b.astype(np.float32).reshape(6, 170, 3, 170, 3), axis=(2, 4))
        bl = s.reshape(170, 3, 170, 3).transpose(0, 2, 1, 3).reshape(170, 170, 9)
        s = np.where((bl == bl[..., 4:5]).sum(-1) >= 6, bl[..., 4], 255).astype(np.uint8)
    return b, s


def read_wc(p, z, sensor):
    d = np.load(p)
    k = [k for k in d.files if k.startswith(sensor + "_") and k[-1].isdigit()]
    return d[k[z.integers(len(k))]], WC_TO[d[f"{sensor}_map"]]


def random_tweak(b: torch.Tensor) -> torch.Tensor:
    """Change brightness, haze and band differences slightly, so that other satellites and years work too."""
    n = b.shape[0]
    g = 1 + 0.12 * torch.randn(n, 1, 1, 1, device=b.device) + 0.05 * torch.randn(n, b.shape[1], 1, 1, device=b.device)
    v = 0.15 * torch.randn(n, 1, 1, 1, device=b.device) + 0.06 * torch.randn(n, b.shape[1], 1, 1, device=b.device)
    return b * g + v + 0.03 * torch.randn_like(b)


def window_area(b, s, n, z):
    i, j = (z.integers(0, s.shape[0] - n + 1) for _ in range(2))
    b, s = scale_reflectance(b[:, i:i + n, j:j + n]), s[i:i + n, j:j + n]
    k = z.integers(4)
    b, s = np.rot90(b, k, (1, 2)), np.rot90(s, k)
    return (b[:, :, ::-1].copy(), s[:, ::-1].copy()) if z.random() < 0.5 else (b.copy(), s.copy())


def matrix(net, samples) -> np.ndarray:
    m = np.zeros((6, 6))
    net.eval()
    with torch.no_grad():
        for b, s in samples:
            x = torch.from_numpy(scale_reflectance(b))[None]
            h, w = (-x.shape[2]) % 32, (-x.shape[3]) % 32
            predicted = net(F.pad(x, (0, w, 0, h), mode="reflect").to(DEVICE))[0, :, :x.shape[2], :x.shape[3]].argmax(0).cpu().numpy()
            ok = s != 255
            m += np.bincount(s[ok].astype(int) * 6 + predicted[ok], minlength=36).reshape(6, 6)
    net.train()
    return m


def evaluate(m) -> dict:
    tp = np.diag(m)
    return {"correct": round(tp.sum() / m.sum(), 3), "f1": dict(zip(CLASSES, np.round(2 * tp / (m.sum(0) + m.sum(1)), 3).tolist())),
            "built_precision": round(tp[3] / m[:, 3].sum(), 3), "built_recall": round(tp[3] / m[3].sum(), 3)}


def new_net(load_weights="imagenet"):
    return smp.Unet("resnet18", encoder_weights=load_weights, in_channels=6, classes=6, decoder_channels=(128, 96, 64, 48, 32))


if __name__ == "__main__":
    sensor, steps = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 9000
    n, gr = (256, 16) if sensor == "sentinel2" else (128, 32)
    torch.manual_seed(0)
    files = sorted((DW / "train").glob("*.npz"))
    # draw images with built-up land and bare soil more often, they matter most for changes
    target = {p.name: np.bincount(DW_TO[np.load(p)["target"][::4, ::4].ravel()], minlength=256)[:6] for p in files}
    wgt = np.array([1.0 + 3 * (target[p.name][3] > 150) + 1.0 * (target[p.name][4] > 400) for p in files])
    wgt /= wgt.sum()
    wc = sorted(WC.glob("*.npz"))
    wc_check, wc = wc[::6], [p for i, p in enumerate(wc) if i % 6]
    val = [read_dw(p, sensor) for p in sorted((DW / "val").glob("*.npz"))[::3]]
    print(sensor, len(files), "expert maps,", len(wc), "places with WorldCover, validation", len(val), flush=True)

    def fetch(seeds):
        z = np.random.default_rng(seeds)
        x, y = [], []
        for _ in range(gr):
            b, s = read_wc(wc[z.integers(len(wc))], z, sensor) if z.random() < 0.4 else read_dw(files[z.choice(len(files), p=wgt)], sensor)
            b, s = window_area(b, s, n, z)
            x.append(b)
            y.append(s)
        return torch.from_numpy(np.stack(x)), torch.from_numpy(np.stack(y)).long()

    net = new_net()
    ahead_of, rate = ROOT / f"data/training/runs/{sensor}_v1.pt", 6e-4
    if ahead_of.exists():  # build on the first model, then a shorter and more careful training is enough
        net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(ahead_of, map_location="cpu").items()})
        rate = 3e-4
    net = net.to(DEVICE).train()
    opt = torch.optim.AdamW(net.parameters(), rate, weight_decay=1e-2)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, rate, steps, pct_start=0.1)
    class_weights = torch.tensor([1, 1.2, 1, 1.3, 1.5, 1.0], device=DEVICE)
    t0, start = time.time(), 0
    as_of = ROOT / f"data/training/runs/land_{sensor}.pt"  # checkpoint in case the Mac shuts down
    as_of.parent.mkdir(parents=True, exist_ok=True)
    if as_of.exists():
        d = torch.load(as_of, map_location="cpu")
        net.load_state_dict(d["net"])
        opt.load_state_dict(d["opt"])
        plan.load_state_dict(d["plan"])
        start = d["step"]
        print("resuming from", start, flush=True)
    with ThreadPoolExecutor(5) as p:
        wait = [p.submit(fetch, start + i) for i in range(10)]
        for i in range(start + 1, steps + 1):
            x, y = wait.pop(0).result()
            wait.append(p.submit(fetch, i + 10))
            x, y = random_tweak(x.to(DEVICE)), y.to(DEVICE)
            loss = F.cross_entropy(net(x), y, weight=class_weights, ignore_index=255, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            plan.step()
            halt = STOP.exists()
            if i % 250 == 0 or halt:
                checkpoint(as_of, net, opt, plan, i)
            if halt:
                print("stopped at", i, flush=True)
                sys.exit(3)
            if i % 1000 == 0 or i == 100:
                e = evaluate(matrix(net, val))
                print(f"{i} {time.time() - t0:.0f}s loss {loss.item():.3f}", e, flush=True)
    (ROOT / "models").mkdir(exist_ok=True)
    torch.save({k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in net.state_dict().items()}, ROOT / f"models/land_cover_{sensor}.pt")
    e = evaluate(matrix(net, (read_dw(q, sensor) for q in sorted((DW / "test").glob("*.npz")))))
    z = np.random.default_rng(1)
    f = evaluate(matrix(net, (read_wc(q, z, sensor) for q in wc_check)))
    print("TEST experts:", e, flush=True)
    print("TEST WorldCover, other places:", f, flush=True)
    import json
    path = ROOT / "models/land_cover.json"
    every = json.loads(path.read_text()) if path.exists() else {}
    every[sensor] = {"validation": "399 places, drawn by experts", **json.loads(json.dumps(e, default=float)), "worldcover": json.loads(json.dumps(f, default=float))}
    path.write_text(json.dumps(every, ensure_ascii=False, indent=1))
