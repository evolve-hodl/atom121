"""Find buildings, parking lots and other paved areas on aerial images with 1 m resolution.   buildings_training.py [steps] [hours]

Input: NAIP with 4 bands (red, green, blue, near infrared). Output: 7 classes per pixel, see CLASSES.
The network (U-Net with ResNet-34) starts from zero, so no ImageNet weights are involved. Training data: buildings_data.py.
Tested on Delaware, a state the model never sees. The best state is chosen on a part of the training states.
Start again with the same arguments to continue after a break.
"""
import copy
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F

from split import held_out

ROOT = Path(__file__).resolve().parent.parent
D, RUNS = ROOT / "data/training/buildings", ROOT / "data/training/runs"
CLASSES = ["Low vegetation", "Trees", "Bare soil", "Building", "Paved area", "Road", "Water"]
TO = np.full(256, 255, np.uint8)
TO[[2, 5]], TO[[3, 4, 10, 11, 12]], TO[6], TO[7], TO[8], TO[9], TO[1] = 0, 1, 2, 3, 4, 5, 6  # trees above roofs count as trees
N, BATCH, EVERY = 512, 12, 1000
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def new_net():
    return smp.Unet("resnet34", encoder_weights=None, in_channels=4, classes=len(CLASSES))


def prepare(x: np.ndarray) -> np.ndarray:
    """0 to 255 -> roughly -2 to 2. The app has to do the same."""
    return (x.astype(np.float32) - 120) / 60


def read(p):
    d = np.load(p)
    return d["image"], TO[d["label"]]


def sample(p, z):
    image, label = read(p)
    n = int(N * z.uniform(0.75, 1.5))  # other scales, because newer images have 0.3 to 0.6 m
    n = min(n, image.shape[1])
    i, j = z.integers(0, image.shape[1] - n + 1), z.integers(0, image.shape[2] - n + 1)
    x, y = image[:, i:i + n, j:j + n].transpose(1, 2, 0), label[i:i + n, j:j + n]
    if n != N:
        x, y = cv2.resize(x, (N, N), interpolation=cv2.INTER_AREA if n > N else cv2.INTER_LINEAR), cv2.resize(y, (N, N), interpolation=cv2.INTER_NEAREST)
    k = z.integers(4)
    x, y = np.rot90(x, k), np.rot90(y, k)
    if z.random() < 0.5:
        x, y = x[:, ::-1], y[:, ::-1]
    x = x.astype(np.float32) / 255
    # cameras, seasons and processing differ a lot between states and years
    x = np.clip(x, 0, 1) ** z.uniform(0.6, 1.6)
    x = (x - 0.5) * z.uniform(0.7, 1.4) + 0.5 + z.uniform(-0.12, 0.12) + z.normal(0, 0.04, 4).astype(np.float32)
    if z.random() < 0.3:
        x = cv2.GaussianBlur(x, (0, 0), z.uniform(0.4, 1.2))
    x = np.clip(x + z.normal(0, 0.015, x.shape), 0, 1) * 255
    return prepare(x.transpose(2, 0, 1)), y.copy()


def matrix(net, paths) -> np.ndarray:
    n = len(CLASSES)
    m = np.zeros((n, n))
    net.eval()
    with torch.no_grad():
        for p in paths:
            image, y = read(p)
            o = net(torch.from_numpy(prepare(image))[None].to(DEVICE)).argmax(1)[0].cpu().numpy()
            ok = y != 255
            m += np.bincount(y[ok].astype(int) * n + o[ok], minlength=n * n).reshape(n, n)
    return m


def evaluate(m) -> dict:
    tp = np.diag(m)
    f1 = 2 * tp / np.maximum(m.sum(0) + m.sum(1), 1)
    return {"correct": round(float(tp.sum() / m.sum()), 3), "f1": {c: round(float(v), 3) for c, v in zip(CLASSES, f1)},
            "building_precision": round(float(tp[3] / max(m[:, 3].sum(), 1)), 3), "building_recall": round(float(tp[3] / max(m[3].sum(), 1)), 3)}


def score(e) -> float:
    return (e["f1"]["Building"] + e["f1"]["Paved area"]) / 2


def main():
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 30000
    hours = float(sys.argv[2]) if len(sys.argv) > 2 else 1e9
    t0 = time.time()
    torch.manual_seed(0)
    files = sorted((D / "train").glob("*.npz"))
    # whole map tiles go to validation, so that neighbouring windows never end up on both sides
    held = held_out(("_".join(p.name.split("_")[:2]) for p in files), 10)
    val = [p for p in files if "_".join(p.name.split("_")[:2]) in held][:150]
    files = [p for p in files if "_".join(p.name.split("_")[:2]) not in held]
    test = sorted((D / "test").glob("*.npz"))
    with ThreadPoolExecutor(8) as p:
        share = np.array(list(p.map(lambda q: np.isin(np.load(q)["label"][::8, ::8], [7, 8]).mean(), files)))
    wgt = 0.15 + np.sqrt(share)
    wgt /= wgt.sum()
    net = new_net().to(DEVICE).train()
    smooth = copy.deepcopy(net).eval()
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, steps, pct_start=0.1)
    amp = DEVICE == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    weight = torch.tensor([1, 1, 1.5, 2, 1.5, 1.5, 1.0], device=DEVICE)
    print(f"{DEVICE}: {len(files)} tiles for training, {len(val)} for validation, {len(test)} for the test, {steps} steps", flush=True)

    RUNS.mkdir(parents=True, exist_ok=True)
    as_of, best_path, start, best, history = RUNS / "buildings.pt", RUNS / "buildings_best.pt", 0, {"score": -1.0}, []
    if as_of.exists():
        d = torch.load(as_of, map_location="cpu", weights_only=False)
        if d["steps"] != steps:
            sys.exit(f"The checkpoint belongs to a run with {d['steps']} steps. Use the same number or delete {as_of}.")
        for part, key in ((net, "net"), (smooth, "smooth"), (opt, "opt"), (plan, "plan"), (scaler, "scaler")):
            part.load_state_dict(d[key])
        start, best, history = d["step"], d["best"], d["history"]
        print("resuming from", start, flush=True)

    def save(step):
        tmp = as_of.with_suffix(".part")
        torch.save({"net": net.state_dict(), "smooth": smooth.state_dict(), "opt": opt.state_dict(), "plan": plan.state_dict(), "scaler": scaler.state_dict(),
                    "step": step, "steps": steps, "best": best, "history": history}, tmp)
        tmp.replace(as_of)

    def fetch(i):
        z = np.random.default_rng(i)
        xy = [sample(files[z.choice(len(files), p=wgt)], z) for _ in range(BATCH)]
        return torch.from_numpy(np.stack([x for x, _ in xy]).astype(np.float32)), torch.from_numpy(np.stack([y for _, y in xy])).long()

    cv2.setNumThreads(0)
    with ThreadPoolExecutor(min(6, (os.cpu_count() or 4) + 1)) as pool:
        wait = [pool.submit(fetch, start + i + 1) for i in range(12)]
        for i in range(start + 1, steps + 1):
            x, y = (v.to(DEVICE, non_blocking=True) for v in wait.pop(0).result())
            wait.append(pool.submit(fetch, i + 12))
            with torch.autocast("cuda", torch.float16, enabled=amp):
                o = net(x)
            loss = F.cross_entropy(o.float(), y, weight=weight, ignore_index=255, label_smoothing=0.03)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            plan.step()
            with torch.no_grad():
                decay = min(0.999, i / (i + 100))
                for a, b in zip(smooth.state_dict().values(), net.state_dict().values()):
                    a.lerp_(b, 1 - decay) if a.is_floating_point() else a.copy_(b)
            late = time.time() - t0 > hours * 3600
            if i % 100 == 0:
                print(f"{i}/{steps}  {(time.time() - t0) / 60:.0f} min  loss {loss.item():.3f}", flush=True)
            if i % EVERY == 0 or i == steps:
                e = evaluate(matrix(smooth, val))
                history.append({"step": i, "building_f1": e["f1"]["Building"], "paved_f1": e["f1"]["Paved area"]})
                if score(e) > best["score"]:
                    best = {"step": i, "score": score(e)}
                    torch.save({k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in smooth.state_dict().items()}, best_path)
                print(f"   validation: buildings {e['f1']['Building']:.2f}, paved {e['f1']['Paved area']:.2f} (F1), best step {best['step']}", flush=True)
            if i % 500 == 0 or i == steps or late:
                save(i)
            if late and i < steps:
                for w in wait:
                    w.cancel()
                print("stopped at", i, "- run the same command again to continue", flush=True)
                sys.exit(3)

    smooth.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(best_path, map_location="cpu").items()})
    e = evaluate(matrix(smooth, test))
    (ROOT / "models").mkdir(exist_ok=True)
    torch.save(torch.load(best_path, map_location="cpu"), ROOT / "models/buildings_naip.pt")
    (ROOT / "models/buildings_naip.json").write_text(json.dumps({
        "network": "U-Net, ResNet-34, from zero", "classes": CLASSES, "steps": steps, "best_step": best["step"], "validation": f"{len(test)} tiles in Delaware, not used for training", **e,
        "history": history, "resolution_m": 1.0, "trained_on": os.environ.get("ATOM_TRAINED_ON", "own computer"),
        "data": "NAIP 2013/14 (USDA, public domain), Chesapeake Bay land cover 2013/14 (Chesapeake Conservancy, CDLA-Permissive 1.0)"}, indent=1))
    print("TEST", e, flush=True)


if __name__ == "__main__":
    main()
