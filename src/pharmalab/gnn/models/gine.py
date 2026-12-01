from torch import nn
from torch_geometric.nn import GINEConv

from .base import ConvolutionalRegressor


class MolecularGINE(ConvolutionalRegressor):
    architecture = "gine"
    inputs = "bonds"

    @staticmethod
    def make_operator(hidden_dim: int, edge_dim: int) -> GINEConv:
        mlp = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
        return GINEConv(mlp, eps=0.0, train_eps=True, edge_dim=edge_dim)
