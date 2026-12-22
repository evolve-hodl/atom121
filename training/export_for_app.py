"""Turn models trained on TerraMind (land cover, built use, new buildings) into single files that the app can run with plain PyTorch, without the terratorch package.

  .venv-train/bin/python training/export_for_app.py     models/<name>.pt -> models/<name>.ts for every model it knows

The exported network is checked against the original before it is stored.
"""
import sys
from pathlib import Path

import torch

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
from backbone_comparison import N, W, construct  # noqa: E402
from loop import full  # noqa: E402

NAMES = ["land_cover_sentinel2_v2", "built_use_sentinel2"]

for name in NAMES:
    path = W / f"models/{name}.pt"
    if not path.exists():
        continue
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
if path.exists():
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
