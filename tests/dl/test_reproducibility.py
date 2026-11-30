import random

import numpy as np
import pytest
import torch

from pharmalab.dl.reproducibility import set_global_seed
from pharmalab.dl.models.mlp import MolecularMLP


def test_generators_and_short_cpu_fit_match():
    def run():
        set_global_seed(42)
        a, b = random.random(), np.random.random()
        model = MolecularMLP(17, [8, 4])
        optimizer = torch.optim.AdamW(model.parameters())
        x, y = torch.rand(16, 17), torch.randn(16, 1)
        for _ in range(4):
            optimizer.zero_grad(set_to_none=True)
            loss = (model(x) - y).square().mean()
            loss.backward()
            optimizer.step()
        return a, b, list(model.state_dict().values())
    first, second = run(), run()
    assert first[:2] == second[:2]
    assert all(torch.equal(a, b) for a, b in zip(first[2], second[2], strict=True))


def test_invalid_seed():
    with pytest.raises(ValueError):
        set_global_seed(-1)
