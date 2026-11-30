import math

import torch
from torch import nn


class MolecularMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: list[int], dropout: float = 0.2):
        super().__init__()
        if not hidden_dims or any(type(d) is not int or d < 1 for d in [input_dim, *hidden_dims]):
            raise ValueError("Размерности входа и скрытых слоёв должны быть положительными целыми числами")
        if not math.isfinite(dropout) or not 0 <= dropout < 1:
            raise ValueError("Вероятность Dropout должна лежать в диапазоне [0, 1)")
        layers = []
        for width in hidden_dims:
            layers.extend((nn.Linear(input_dim, width), nn.ReLU(), nn.Dropout(dropout)))
            input_dim = width
        self.hidden = nn.Sequential(*layers)
        self.output = nn.Linear(input_dim, 1)
        self.initialize_weights()

    def initialize_weights(self) -> None:
        for module in self.hidden:
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")
                nn.init.zeros_(module.bias)
        nn.init.xavier_normal_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output(self.hidden(x))
