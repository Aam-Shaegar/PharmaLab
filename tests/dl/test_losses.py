import pytest
import torch

from pharmalab.dl.losses import get_loss_function


@pytest.mark.parametrize("name,expected", [("mse", 10.25 / 3), ("mae", 1.5), ("huber", 3.125 / 3)])
def test_known_loss_and_backward(name, expected):
    outputs = torch.tensor([[.5], [1.], [3.]], requires_grad=True)
    value = get_loss_function(name)(outputs, torch.zeros_like(outputs))
    assert value.item() == pytest.approx(expected, abs=1e-6)
    value.backward()
    assert torch.isfinite(outputs.grad).all() and outputs.grad.norm().item() > 0


@pytest.mark.parametrize("name,delta", [("cross_entropy", 1), ("huber", 0), ("huber", float("nan"))])
def test_invalid_loss(name, delta):
    with pytest.raises(ValueError):
        get_loss_function(name, delta)
