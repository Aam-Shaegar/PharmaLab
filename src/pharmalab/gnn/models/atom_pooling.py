from torch import nn

from .base import ConvolutionalRegressor


class AtomPoolingRegressor(ConvolutionalRegressor):
    architecture = "atom_pooling"
    inputs = "atoms"

    @staticmethod
    def make_operator(hidden_dim: int, edge_dim: int) -> nn.Linear:
        return nn.Linear(hidden_dim, hidden_dim)
