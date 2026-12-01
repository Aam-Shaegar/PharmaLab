from torch_geometric.nn import GCNConv

from .base import ConvolutionalRegressor


class MolecularGCN(ConvolutionalRegressor):
    architecture = "gcn"
    inputs = "topology"

    def __init__(
        self, node_dim: int = 52, hidden_dim: int = 128, num_layers: int = 3, dropout: float = 0.2,
        *, pooling: str = "mean_sum", residual: bool = True, ablation: str = "none",
    ):
        super().__init__(node_dim=node_dim, hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout,
                         pooling=pooling, residual=residual, ablation=ablation)

    @staticmethod
    def make_operator(hidden_dim: int, edge_dim: int) -> GCNConv:
        return GCNConv(hidden_dim, hidden_dim, cached=False, add_self_loops=True, normalize=True)
