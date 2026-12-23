"""Shared training loop: mixed precision, averaged weights, checkpoints, time limit. Used by built_use_training.py."""
import copy
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "data/training/runs"
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def half(state: dict) -> dict:
    return {k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in state.items()}


def full(state: dict) -> dict:
    return {k: v.float() if v.is_floating_point() else v for k, v in state.items()}


def restore(parts: dict, saved: dict) -> None:
    """Loads a checkpoint. A stage on the CPU saves an empty state of the loss scaler, which the scaler of a graphics card refuses.
    That one starts afresh instead, so the stages of one run may switch between CPU and graphics card."""
    for k, part in parts.items():
        if k != "scaler" or saved[k]:
            part.load_state_dict(saved[k])


def train(name, net, rates, fetch, loss_of, check, steps, hours=1e9, every=500):
    """Returns the best network and {"step", "score", "history"}.

    rates     learning rates, one per parameter group: [(parameters, rate), ...]
    fetch(i)  batch number i as a tuple of tensors, the last one is the target
    loss_of(output, target), check(net) -> {"score": higher is better, ...}
    Stops after `hours` with exit code 3. The next start with the same arguments continues from the checkpoint.
    """
    t0 = time.time()
    net = net.to(DEVICE).train()
    smooth = copy.deepcopy(net).eval()
    opt = torch.optim.AdamW([{"params": p, "lr": r} for p, r in rates], weight_decay=0.02)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, [r for _, r in rates], steps, pct_start=0.05)
    amp = DEVICE == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    parts = {"net": net, "smooth": smooth, "opt": opt, "plan": plan, "scaler": scaler}
    RUNS.mkdir(parents=True, exist_ok=True)
    path, best_path, start, best = RUNS / f"{name}.pt", RUNS / f"{name}_best.pt", 0, {"step": 0, "score": -1.0, "history": []}
    if path.exists():
        d = torch.load(path, map_location="cpu", weights_only=False)
        if d["steps"] != steps:
            sys.exit(f"The checkpoint belongs to a run with {d['steps']} steps. Use the same number or delete {path}.")
        restore(parts, d)
        start, best = d["step"], d["best"]
        print("resuming from", start, flush=True)

    def save(step):
        tmp = path.with_suffix(".part")
        torch.save({**{k: part.state_dict() for k, part in parts.items()}, "step": step, "steps": steps, "best": best}, tmp)
        tmp.replace(path)

    busy = 0.0  # time spent on the steps alone, without validation and saving
    with ThreadPoolExecutor(min(6, (os.cpu_count() or 4) + 1)) as pool:
        wait = [pool.submit(fetch, start + i + 1) for i in range(12)]
        for i in range(start + 1, steps + 1):
            t = time.time()
            *x, y = (v.to(DEVICE, non_blocking=True) for v in wait.pop(0).result())
            wait.append(pool.submit(fetch, i + 12))
            with torch.autocast("cuda", torch.float16, enabled=amp):
                o = net(*x)
            loss = loss_of(o.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            plan.step()
            with torch.no_grad():
                decay = min(0.998, i / (i + 100))
                for a, b in zip(smooth.state_dict().values(), net.state_dict().values()):
                    a.lerp_(b, 1 - decay) if a.is_floating_point() else a.copy_(b)
            busy += time.time() - t
            late = time.time() - t0 > hours * 3600
            if i % 100 == 0 or i == start + 20:  # the early line shows the speed, so that a slow machine needs no separate test
                print(f"{i}/{steps}  {(time.time() - t0) / 60:.0f} min  {busy / (i - start):.2f} s per step  loss {loss.item():.3f}", flush=True)
            if i % every == 0 or i == steps:
                smooth.eval()
                e = check(smooth)
                smooth.eval()
                best["history"].append({"step": i, **e})
                if e["score"] > best["score"]:
                    best |= {"step": i, "score": e["score"]}
                    torch.save(half(smooth.state_dict()), best_path)
                print("   validation:", "  ".join(f"{k} {v:.3f}" for k, v in e.items()), f"  best step {best['step']}", flush=True)
            if i % every == 0 or i == steps or late:
                save(i)
            if late and i < steps:
                for w in wait:
                    w.cancel()
                print("stopped at", i, "- run the same command again to continue", flush=True)
                sys.exit(3)
    smooth.load_state_dict(full(torch.load(best_path, map_location="cpu")))
    return smooth.eval(), best
