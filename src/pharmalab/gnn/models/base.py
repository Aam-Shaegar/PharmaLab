import torch
from torch import Tensor, nn
from torch_geometric.data import Data

from ..atom_features import ATOM_STEREO_SLICE
from ..bond_features import BOND_STEREO_SLICE
from ..pooling import graph_readout


class ResidualBlock(nn.Module):
    def __init__(self, operator: nn.Module, inputs: str, hidden_dim: int, dropout: float, residual: bool):
        super().__init__()
        self.operator = operator
        self.inputs = inputs
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_dim)
        self.residual = residual

    def forward(self, h: Tensor, edge_index: Tensor, edge_attr: Tensor) -> Tensor:
        if self.inputs == "atoms":
            update = self.operator(h)
        elif self.inputs == "topology":
            update = self.operator(h, edge_index)
        else:
            update = self.operator(h, edge_index, edge_attr)
        update = self.dropout(torch.relu(update))
        return self.norm(h + update if self.residual else update)


class GraphEncoder(nn.Module):
    def __init__(
        self, node_dim: int, hidden_dim: int, blocks: list[nn.Module], depth: int, pooling: str, ablation: str
    ):
        super().__init__()
        if depth < 1:
            raise ValueError("Глубина графового энкодера должна быть положительной")
        if pooling not in ("mean_sum", "mean", "sum"):
            raise ValueError(f"Неизвестный способ объединения атомов: {pooling}")
        if ablation not in ("none", "no_edges", "no_stereo"):
            raise ValueError(f"Неизвестный способ исключения признаков: {ablation}")
        self.projection = nn.Linear(node_dim, hidden_dim)
        self.blocks = nn.ModuleList(blocks)
        self.depth = depth
        self.pooling = pooling
        self.ablation = ablation
        self.hidden_dim = hidden_dim
        self.output_dim = hidden_dim * (2 if pooling == "mean_sum" else 1)

    def layer_modules(self) -> tuple[tuple[nn.Module], ...]:
        if len(self.blocks) == 1:
            return ((self.blocks[0],),) * self.depth
        return tuple((block,) for block in self.blocks)

    def node_states(self, batch: Data) -> tuple[Tensor, ...]:
        x, edge_attr = batch.x, batch.edge_attr
        if self.ablation == "no_edges":
            edge_attr = torch.zeros_like(edge_attr)
        elif self.ablation == "no_stereo":
            x, edge_attr = x.clone(), edge_attr.clone()
            x[:, ATOM_STEREO_SLICE] = 0
            edge_attr[:, BOND_STEREO_SLICE] = 0
        h = torch.relu(self.projection(x))
        states = [h]
        for (block,) in self.layer_modules():
            h = block(h, batch.edge_index, edge_attr)
            states.append(h)
        return tuple(states)

    def forward(self, batch: Data) -> Tensor:
        h = self.node_states(batch)[-1]
        if batch.batch is None:
            indices = torch.zeros(h.size(0), dtype=torch.long, device=h.device)
            return graph_readout(h, indices, 1, self.pooling)
        return graph_readout(h, batch.batch, batch.num_graphs, self.pooling)


def regression_head(input_dim: int, hidden_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 1))


class GraphRegressor(nn.Module):
    architecture: str

    def __init__(self, encoder: GraphEncoder, head: nn.Module):
        super().__init__()
        self.encoder = encoder
        self.head = head

    def node_states(self, batch: Data) -> tuple[Tensor, ...]:
        return self.encoder.node_states(batch)

    def layer_modules(self) -> tuple[tuple[nn.Module], ...]:
        return self.encoder.layer_modules()

    def encode(self, batch: Data) -> Tensor:
        return self.encoder(batch)

    def forward(self, batch: Data) -> Tensor:
        return self.head(self.encode(batch))


class ConvolutionalRegressor(GraphRegressor):
    inputs: str

    def __init__(
        self, node_dim: int = 52, edge_dim: int = 14, hidden_dim: int = 128, num_layers: int = 3,
        dropout: float = 0.2, *, pooling: str = "mean_sum", residual: bool = True, ablation: str = "none",
    ):
        blocks = [
            ResidualBlock(self.make_operator(hidden_dim, edge_dim), self.inputs, hidden_dim, dropout, residual)
            for _ in range(num_layers)
        ]
        encoder = GraphEncoder(node_dim, hidden_dim, blocks, num_layers, pooling, ablation)
        super().__init__(encoder, regression_head(encoder.output_dim, hidden_dim, dropout))

    @staticmethod
    def make_operator(hidden_dim: int, edge_dim: int) -> nn.Module:
        raise NotImplementedError
