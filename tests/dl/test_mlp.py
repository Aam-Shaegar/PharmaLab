import json

import pytest
import torch
from torch import nn

from pharmalab.dl.models.mlp import MolecularMLP
from pharmalab.schema import PROJECT_ROOT


@pytest.mark.parametrize("arch,expected", [("small", [3265, 133249, 134337]),
                                           ("medium", [12673, 272641, 274817]),
                                           ("large", [45825, 565761, 570113])])
@pytest.mark.parametrize("i,width", list(enumerate([17, 2048, 2065])))
def test_model_size_and_shapes(arch, expected, i, width):
    config = json.loads((PROJECT_ROOT / "configs/mlp.json").read_bytes())
    dims = config["architectures"][arch]
    model = MolecularMLP(width, dims)
    assert model(torch.ones((5, width))).shape == (5, 1)
    assert sum(param.numel() for param in model.parameters() if param.requires_grad) == expected[i]
    assert sum(isinstance(layer, nn.Dropout) for layer in model.hidden) == len(dims)
    assert all(torch.count_nonzero(module.bias).item() == 0 for module in model.modules() if isinstance(module, nn.Linear))


def test_output_has_unrestricted_sign():
    model = MolecularMLP(17, [4])
    with torch.no_grad():
        model.output.weight.zero_()
        model.output.bias.fill_(-3.0)
    assert model(torch.zeros((1, 17))).item() == -3.


def test_dropout_repeats_exactly_in_evaluation():
    model = MolecularMLP(17, [64, 32])
    x = torch.ones((32, 17))
    assert not torch.equal(model(x), model(x))
    model.eval()
    assert torch.equal(model(x), model(x))
