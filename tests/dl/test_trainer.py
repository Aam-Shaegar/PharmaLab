import numpy as np
import pytest
import torch
from torch import nn

from pharmalab.dl.dataset import MolecularDataset, create_dataloader
from pharmalab.dl.trainer import train_one_epoch, validate_one_epoch


def loader(y, batch_size=2):
    n = len(y)
    data = MolecularDataset(np.ones((n, 2)), np.asarray(y, dtype=np.float64), np.arange(n))
    return create_dataloader(data, batch_size, False, 42)


def linear():
    model = nn.Linear(2, 1)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.zero_()
    return model


def test_unequal_batch_sizes_use_sample_weights_and_do_not_drop_rows():
    model = linear()
    result = train_one_epoch(model, loader([1, 1, 4]), torch.optim.SGD(model.parameters(), lr=0.),
                             nn.MSELoss(), torch.device("cpu"), max_grad_norm=0.01)
    assert result["loss"] == pytest.approx(6)
    assert result["online_mae"] == pytest.approx(2)
    assert result["samples_processed"] == 3 and result["optimizer_steps"] == 2
    assert result["gradient_clip_count"] == 2
    assert result["max_gradient_norm"] > result["mean_gradient_norm"] > .01
    norm = torch.cat([p.grad.ravel() for p in model.parameters()]).norm()
    assert norm <= .010001


def test_optimizer_updates_weights_and_clears_gradients():
    model = linear()
    model.weight.grad = torch.full_like(model.weight, 10000.)
    opt = torch.optim.SGD(model.parameters(), lr=.1)
    result = train_one_epoch(model, loader([1]), opt, nn.MSELoss(), torch.device("cpu"))
    np.testing.assert_allclose(model.weight.detach().numpy(), [[.2, .2]])
    assert result["mean_gradient_norm"] == pytest.approx(2 * np.sqrt(3))


def test_validation_leaves_weights_and_gradients_unchanged_and_preserves_float64_labels():
    model = linear()
    y = [1.000000015, 1.000000016, 4.00000018]
    result = validate_one_epoch(model, loader(y), nn.MSELoss(), torch.device("cpu"))
    assert result["mae"] == np.mean(y)
    assert result["loss"] == pytest.approx(6)
    np.testing.assert_array_equal(result["row_ids"], [0, 1, 2])
    assert not model.training
    assert all(p.grad is None and torch.equal(p, torch.zeros_like(p)) for p in model.parameters())


def test_nonfinite_loss_stops_before_update():
    model = linear()
    def invalid(pred, target):
        return (pred * torch.nan).sum()
    with pytest.raises(FloatingPointError):
        train_one_epoch(model, loader([1, 2]), torch.optim.SGD(model.parameters(), lr=.1),
                        invalid, torch.device("cpu"))
    assert torch.all(model.weight == 0)


def test_nonfinite_gradient_stops_before_update():
    model = linear()
    def invalid(pred, target):
        return pred.sqrt().mean()
    with pytest.raises(RuntimeError):
        train_one_epoch(model, loader([1]), torch.optim.SGD(model.parameters(), lr=.1),
                        invalid, torch.device("cpu"))
    assert torch.all(model.weight == 0)


def test_broadcasting_is_rejected():
    model = nn.Linear(2, 2)
    with pytest.raises(ValueError, match="B, 1"):
        validate_one_epoch(model, loader([1, 2, 3]), nn.MSELoss(), torch.device("cpu"))
