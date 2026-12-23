"""The faster first layer of the worldwide model must give the same result and learn the same.   python -m pytest tests

Needs PyTorch and the packages of the training, otherwise it is skipped."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("segmentation_models_pytorch")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training"))


def test_first_layer_with_the_difference_in_the_weights():
    from world_change_training import WorldChange
    torch.manual_seed(0)
    net = WorldChange(torch.nn.Identity(), ())
    layer = net.head[0][0]
    fa, fb, others = (torch.randn(2, n, 24, 24) for n in (32, 32, 44))
    plain, fast = layer(torch.cat([fa - fb, fa, fb, others], 1)), net.first(fa, fb, others)
    assert torch.allclose(plain, fast, atol=1e-5)
    for p in (layer.weight, layer.bias):
        a, b = (torch.autograd.grad((v ** 3).sum(), p, retain_graph=True)[0] for v in (plain, fast))
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-2)
