"""Turn models trained on TerraMind (land cover, built use, new buildings, worldwide network) into single files that the app can run with plain PyTorch,
without the terratorch package.

  .venv-train/bin/python training/export_for_app.py [NAME ...]     models/<name>.pt -> models/<name>.ts for every model it knows, or only for these

The exported network is checked against the original before it is stored. The app uses the worldwide network only after construction_network_test.py has
chosen its thresholds.
"""
import hashlib
import json
import sys
from pathlib import Path

import torch

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
from backbone_comparison import N, W, construct  # noqa: E402
from loop import full  # noqa: E402

NAMES = ["land_cover_sentinel2_v2", "built_use_sentinel2"]


def wanted(name: str) -> bool:
    return (W / f"models/{name}.pt").exists() and (not sys.argv[1:] or name in sys.argv[1:])


for name in filter(wanted, NAMES):
    path = W / f"models/{name}.pt"
    state = full(torch.load(path, map_location="cpu"))
    net, _ = construct("terramind_tiny")
    net.output = torch.nn.Conv2d(32, state["output.weight"].shape[0], 1)
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        x = torch.randn(2, 6, N, N)
        traced = torch.jit.trace(net, x, check_trace=False)
        y = torch.randn(5, 6, N, N)  # another batch size must work too
        difference = float((traced(y) - net(y)).abs().max())
    assert difference < 1e-3, difference
    traced.save(str(path.with_suffix(".ts")))
    print(name, f"exported, largest difference {difference:.1e}")

# New buildings (training 4): two inputs, six bands before and after plus five radar layers
path = W / "models/new_buildings_sentinel2.pt"
if wanted(path.stem):
    from new_buildings_training import new_net
    net, _, _ = new_net()
    net.load_state_dict(full(torch.load(path, map_location="cpu")))
    net.eval()
    with torch.no_grad():
        x, r = torch.randn(2, 12, N, N), torch.zeros(2, 5, N, N)
        traced = torch.jit.trace(net, (x, r), check_trace=False)
        y, q = torch.randn(3, 12, N, N), torch.randn(3, 5, N, N)
        difference = float((traced(y, q) - net(y, q)).abs().max())
    assert difference < 1e-3, difference
    traced.save(str(path.with_suffix(".ts")))
    print("new_buildings_sentinel2 exported, largest difference", f"{difference:.1e}")

# Worldwide network (training 6): twelve bands, and next to them five radar layers, light and evidence. The app has no radar, its layers stay 0
path = W / "models/world_change_light_evidence_agreed_sentinel2.pt"
if wanted(path.stem):
    from atom import construction_network
    from new_buildings_training import new_net
    from world_change_training import WorldChange
    info = json.loads(path.with_suffix(".json").read_text())
    assert tuple(info["extra_inputs"]) == ("light", "evidence"), info["extra_inputs"]
    land_cover, _, _ = new_net()
    net = WorldChange(land_cover.net, tuple(info["extra_inputs"]))
    net.load_state_dict(full(torch.load(path, map_location="cpu")))
    net.eval()
    with torch.no_grad():
        side = 5 + sum(construction_network.SIDE.values())
        traced = torch.jit.trace(net, (torch.randn(2, 12, N, N), torch.randn(2, side, N, N)), check_trace=False)
        y, q = torch.randn(3, 12, N, N), torch.randn(3, side, N, N)
        difference = float((traced(y, q) - net(y, q)).abs().max())
    assert difference < 1e-3, difference
    weights = hashlib.sha256(path.read_bytes()).hexdigest()[:16]  # in both files, so that the app never uses the thresholds of another training
    traced.save(str(W / f"models/{construction_network.NAME}.ts"), _extra_files={"weights": weights})
    target = W / f"models/{construction_network.NAME}.json"
    if not target.exists() or json.loads(target.read_text()).get("weights") != weights:  # else it already holds the thresholds and results of these weights
        target.write_text(json.dumps({"weights": weights} | {k: info[k] for k in ("mean", "std", "steps") if k in info}, indent=1))
    print(construction_network.NAME, "exported, largest difference", f"{difference:.1e}")
