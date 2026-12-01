from torch_geometric.nn import GATv2Conv

from .base import ConvolutionalRegressor


class MolecularGATv2(ConvolutionalRegressor):
    architecture = "gatv2"
    inputs = "bonds"

    @staticmethod
    def make_operator(hidden_dim: int, edge_dim: int) -> GATv2Conv:
        if hidden_dim % 4:
            raise ValueError("Размер скрытого представления должен делиться на четыре головы внимания")
        return GATv2Conv(
            hidden_dim, hidden_dim // 4, heads=4, concat=True, edge_dim=edge_dim, add_self_loops=True,
            fill_value=0.0, dropout=0.1, negative_slope=0.2,
        )
