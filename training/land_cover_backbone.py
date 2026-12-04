"""Train the land cover model on top of a foundation model (TerraMind).   land_cover_backbone.py auto|terramind_tiny|terramind_small [steps] [hours]

auto    takes whichever TerraMind size did better on the validation part in backbone_comparison.py
hours   stop in time and keep a checkpoint. Start again with the same arguments to continue

Only data that permits commercial use goes in: Dynamic World Expert (CC BY 4.0), TerraMind weights (Apache 2.0).
The best state is chosen on the validation part. The official test part (399 places) is measured once at the end, in the same way
as for the current app model, so that both numbers can be compared.
The result is stored as models/land_cover_sentinel2_v2.pt and does not replace the app's model.
"""
import copy
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
from backbone_comparison import N, W, construct, matrix, prepare  # noqa: E402
from land_cover_training import DEVICE, DW, DW_TO, STOP, evaluate, read_dw  # noqa: E402
from atom.sources.satellite import _keep_bright_roofs  # noqa: E402

BATCH, EVERY = 16, 1000
RUNS = W / "data/training/runs"
COMPARISON = W / "models/backbone_comparison.json"


def choose() -> str:
    d = json.loads(COMPARISON.read_text())
    return max((k for k in d if k.startswith("terramind")), key=lambda k: d[k]["validation_correct"])


def read_train(p):
    """Like read_dw, but bright roofs that the old cloud mask took for clouds stay in (see atom/sources/satellite.py)."""
    d = np.load(p)
    b, scl = d["image"], d["scl"]
    masked = _keep_bright_roofs(np.isin(scl, [0, 1, 3, 8, 9, 10]), scl) | np.isnan(b[0])
    return b, np.where(masked, 255, DW_TO[d["target"]]).astype(np.uint8)


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "auto"
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 24000
    hours = float(sys.argv[3]) if len(sys.argv) > 3 else 1e9
    name = choose() if name == "auto" else name
    t0 = time.time()
    torch.manual_seed(0)
    net, (m, s) = construct(name)
    m, s = (np.array(v, np.float32)[:, None, None] for v in (m, s))
    net = net.to(DEVICE).train()
    backbone = [p for n, p in net.named_parameters() if n.startswith("backbone.")]
    rest = [p for n, p in net.named_parameters() if not n.startswith("backbone.")]
    rates = [6e-4, 8e-5]
    opt = torch.optim.AdamW([{"params": rest, "lr": rates[0]}, {"params": backbone, "lr": rates[1]}], weight_decay=0.02)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, rates, steps, pct_start=0.05)
    amp = DEVICE == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    smooth = copy.deepcopy(net).eval()  # moving average of the weights, usually a little better than the last state

    files = sorted((DW / "train").glob("*.npz"))
    val = [read_dw(p, "sentinel2") for p in sorted((DW / "val").glob("*.npz"))[::3]]
    # draw images with built-up land and bare soil more often, they matter most for changes
    with ThreadPoolExecutor(8) as p:
        counts = list(p.map(lambda q: np.bincount(DW_TO[np.load(q)["target"][::4, ::4].ravel()], minlength=256)[:6], files))
    wgt = np.array([1.0 + 3 * (c[3] > 150) + 1.0 * (c[4] > 400) for c in counts])
    wgt /= wgt.sum()
    print(f"{name} on {DEVICE}: {len(files)} training tiles, {len(val)} for validation, {steps} steps", flush=True)

    RUNS.mkdir(parents=True, exist_ok=True)
    as_of, start, best, history = RUNS / f"land_cover_{name}.pt", 0, {"correct": 0.0}, []
    if as_of.exists():
        d = torch.load(as_of, map_location="cpu", weights_only=False)
        if d["steps"] != steps:
            sys.exit(f"The checkpoint belongs to a run with {d['steps']} steps. Use the same number or delete {as_of}.")
        for part, key in ((net, "net"), (smooth, "smooth"), (opt, "opt"), (plan, "plan"), (scaler, "scaler")):
            part.load_state_dict(d[key])
        start, best, history = d["step"], d["best"], d["history"]
        print("resuming from", start, flush=True)
    best_path = RUNS / f"land_cover_{name}_best.pt"

    def save(step):
        tmp = as_of.with_suffix(".part")
        torch.save({"net": net.state_dict(), "smooth": smooth.state_dict(), "opt": opt.state_dict(), "plan": plan.state_dict(), "scaler": scaler.state_dict(),
                    "step": step, "steps": steps, "best": best, "history": history}, tmp)
        tmp.replace(as_of)

    def fetch(i):
        z = np.random.default_rng(i)
        X, Y = [], []
        for _ in range(BATCH):
            b, y = read_train(files[z.choice(len(files), p=wgt)])
            i0, j0, k = z.integers(0, 510 - N), z.integers(0, 510 - N), z.integers(4)
            b, y = np.rot90(b[:, i0:i0 + N, j0:j0 + N], k, (1, 2)), np.rot90(y[i0:i0 + N, j0:j0 + N], k)
            if z.random() < 0.5:
                b, y = b[:, :, ::-1], y[:, ::-1]
            # brightness, band differences and haze vary between satellites, years and processing versions
            b = b.astype(np.float32) * (1 + 0.1 * z.standard_normal() + 0.04 * z.standard_normal((6, 1, 1))) + 0.01 * z.standard_normal()
            X.append(prepare(b, m, s))
            Y.append(y.copy())
        return torch.from_numpy(np.stack(X).astype(np.float32)), torch.from_numpy(np.stack(Y)).long()

    weight = torch.tensor([1, 1.2, 1, 1.3, 1.5, 1.0], device=DEVICE)
    workers = min(6, (os.cpu_count() or 4) + 1)
    with ThreadPoolExecutor(workers) as p:
        wait = [p.submit(fetch, start + i + 1) for i in range(12)]
        for i in range(start + 1, steps + 1):
            x, y = (v.to(DEVICE, non_blocking=True) for v in wait.pop(0).result())
            wait.append(p.submit(fetch, i + 12))
            with torch.autocast("cuda", torch.float16, enabled=amp):
                loss = F.cross_entropy(net(x).float(), y, weight=weight, ignore_index=255, label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            plan.step()
            with torch.no_grad():
                decay = min(0.999, i / (i + 100))
                for a, b in zip(smooth.parameters(), net.parameters()):
                    a.lerp_(b, 1 - decay)
            late = time.time() - t0 > hours * 3600
            if i % 100 == 0:
                print(f"{i}/{steps}  {(time.time() - t0) / 60:.0f} min  loss {loss.item():.3f}", flush=True)
            if i % EVERY == 0 or i == steps:
                e = json.loads(json.dumps(evaluate(matrix(smooth, val, m, s)), default=float))
                smooth.eval()
                history.append({"step": i, "correct": e["correct"], "built_f1": e["f1"]["Built-up"]})
                if e["correct"] > best["correct"]:
                    best = {"step": i, **e}
                    torch.save({k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in smooth.state_dict().items()}, best_path)
                print(f"   validation: {e['correct']:.1%} correct, best {best['correct']:.1%} at step {best['step']}", flush=True)
            if i % 500 == 0 or i == steps or late or STOP.exists():
                save(i)
            if (late or STOP.exists()) and i < steps:
                for w in wait:
                    w.cancel()
                print("stopped at", i, "- run the same command again to continue", flush=True)
                sys.exit(3)

    smooth.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(best_path, map_location="cpu").items()})
    e = json.loads(json.dumps(evaluate(matrix(smooth, (read_dw(q, "sentinel2") for q in sorted((DW / "test").glob("*.npz"))), m, s)), default=float))
    (W / "models").mkdir(exist_ok=True)
    torch.save(torch.load(best_path, map_location="cpu"), W / "models/land_cover_sentinel2_v2.pt")
    (W / "models/land_cover_sentinel2_v2.json").write_text(json.dumps({
        "backbone": name, "steps": steps, "best_step": best["step"], "validation": "399 places, drawn by experts", **e, "history": history,
        "mean": m.ravel().tolist(), "std": s.ravel().tolist(), "trained_on": os.environ.get("ATOM_TRAINED_ON", "own computer"),
        "data": "Dynamic World Expert (CC BY 4.0)", "starting_weights": "TerraMind 1.0 (Apache 2.0)"}, indent=1))
    print("TEST", e, flush=True)
    print("Current app model for comparison: 79.7% correct", flush=True)


if __name__ == "__main__":
    main()
