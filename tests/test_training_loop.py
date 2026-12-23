"""A run may switch between CPU and graphics card from one stage to the next.   python -m pytest tests

Needs PyTorch, otherwise it is skipped."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training"))


def parts(scaled: bool) -> dict:
    net = torch.nn.Linear(3, 1)
    return {"net": net, "opt": torch.optim.AdamW(net.parameters()), "scaler": torch.amp.GradScaler("cpu", enabled=scaled)}  # behaves like the one for cuda


@pytest.mark.parametrize("before, after", [(False, True), (True, False), (True, True), (False, False)])
def test_checkpoint_fits_the_other_device(before, after):
    from loop import restore
    old, new = parts(before), parts(after)
    if before:
        old["scaler"].load_state_dict({**old["scaler"].state_dict(), "scale": 1024.0})
    fresh = new["scaler"].state_dict()
    restore(new, {k: p.state_dict() for k, p in old.items()})
    assert torch.equal(new["net"].weight, old["net"].weight)
    assert new["scaler"].state_dict() == (old["scaler"].state_dict() if before and after else fresh)
