"""Trains the network behind "See all buildings" (atom/all_buildings.py). Ran on Kaggle, so the weights are for non-commercial use only.

  python training/all_buildings_training.py --data FOLDER --out all_buildings [--steps 6000] [--hours 10.5] [--resume all_buildings_state.pt]

FOLDER holds one .npz per place of 2.88 km: s (4 averages of all, 8, 4 and 2 clear Sentinel-2 images of half a year, 4 bands, 288 x 288), n (how many images
each of them has), y (buildings at 2.5 m, 0 to 255, 1152 x 1152) and ok (where the answer is known). 383 places: 228 with answers from Google's yearly map,
102 from USA Structures, 53 from PLATEAU in Japan. None lies in the countries of reserved_sites.json, in New Zealand, or within 15 km of a reserved place.
The average of few images is used as often as that of many, so the network also works where it is mostly cloudy.
A run that stops after --hours goes on with --resume and ends with exactly the same weights.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from atom.all_buildings import network, prepared  # noqa: E402

CROP, BATCH = 48, 16   # pixels of 10 m, crops per step


def load(folder: Path) -> list[tuple]:
    places = []
    for path in sorted(folder.glob("*.npz")):
        with np.load(path, allow_pickle=False) as d:
            places.append((np.stack([prepared(s, n) for s, n in zip(d["s"], d["n"])]).astype(np.float16), d["y"], d["ok"]))
    return places


def crop(places: list[tuple], z: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    while True:
        s, y, ok = places[z.integers(len(places))]
        r, c = z.integers(0, s.shape[-1] - CROP + 1, 2)
        fine = np.s_[4 * r:4 * (r + CROP), 4 * c:4 * (c + CROP)]
        if ok[fine].mean() > 0.5:
            break
    x = s[z.integers(len(s))][:, r:r + CROP, c:c + CROP].astype(np.float32)
    x[:4] = x[:4] * z.uniform(0.8, 1.25) + z.normal(0, 0.15, (4, 1, 1))  # another light
    x, y, ok = (np.rot90(v, k, (-2, -1)) for k in [z.integers(4)] for v in (x, y[fine], ok[fine]))
    return (x[..., ::-1], y[:, ::-1], ok[:, ::-1]) if z.random() < 0.5 else (x, y, ok)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", default="all_buildings")
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--hours", type=float, default=10.5)
    p.add_argument("--resume")
    a = p.parse_args()
    torch.manual_seed(0)
    z, device = np.random.default_rng(0), "cuda" if torch.cuda.is_available() else "cpu"
    places, net = load(a.data), network().to(device)
    optimizer = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.02)
    plan = torch.optim.lr_scheduler.OneCycleLR(optimizer, 1e-3, total_steps=a.steps, pct_start=0.1)
    first, start, losses = 0, time.time(), []
    if a.resume:
        state = torch.load(a.resume, map_location=device, weights_only=False)
        for part, name in ((net, "net"), (optimizer, "optimizer"), (plan, "plan")):
            part.load_state_dict(state[name])
        z.bit_generator.state, first = state["random"], state["step"]

    def save(step):
        draft = f"{a.out}_state.part"
        torch.save({"net": net.state_dict(), "optimizer": optimizer.state_dict(), "plan": plan.state_dict(), "random": z.bit_generator.state, "step": step}, draft)
        os.replace(draft, f"{a.out}_state.pt")
    print(f"{len(places)} places, {device}, from step {first}", flush=True)
    for step in range(first, a.steps):
        x, y, ok = (torch.from_numpy(np.stack(v).astype(np.float32)).to(device) for v in zip(*(crop(places, z) for _ in range(BATCH))))
        answer = net(x)
        q, y = torch.sigmoid(answer), y / 255
        overlap = (2 * (q * y * ok).sum() + 1) / ((q * ok).sum() + (y * ok).sum() + 1)
        loss = (F.binary_cross_entropy_with_logits(answer, y, reduction="none") * ok).sum() / ok.sum() + 0.5 * (1 - overlap)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
        optimizer.step()
        plan.step()
        losses.append(loss.item())
        if step % 250 == 249:
            print(step + 1, f"loss {np.mean(losses[-250:]):.4f}, {(time.time() - start) / (step + 1 - first):.2f} s per step", flush=True)
        if step % 500 == 499:
            save(step + 1)
        if time.time() - start > a.hours * 3600:
            save(step + 1)
            print(f"time is up at step {step + 1}, go on with --resume", flush=True)
            return
    torch.save(net.state_dict(), f"{a.out}.pt")


if __name__ == "__main__":
    main()
