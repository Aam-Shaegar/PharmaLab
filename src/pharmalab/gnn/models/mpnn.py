import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..message_passing import aggregate_sum
from .base import GraphEncoder, GraphRegressor, regression_head


class RecurrentMessageBlock(nn.Module):
    def __init__(self, hidden_dim: int, edge_dim: int, dropout: float, residual: bool):
        super().__init__()
        self.message_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim + edge_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.cell = nn.GRUCell(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_dim)
        self.residual = residual

    def message(self, h: Tensor, edge_index: Tensor, edge_attr: Tensor) -> Tensor:
        sender = h.index_select(0, edge_index[0])
        receiver = h.index_select(0, edge_index[1])
        return self.message_mlp(torch.cat((sender, receiver, edge_attr), dim=1))

    def forward(self, h: Tensor, edge_index: Tensor, edge_attr: Tensor) -> Tensor:
        messages = self.message(h, edge_index, edge_attr)
        aggregated = self.dropout(aggregate_sum(messages, edge_index[1], h.size(0)))
        updated = self.cell(aggregated, h)
        if not self.residual:
            width = self.cell.hidden_size
            gate_input = F.linear(aggregated, self.cell.weight_ih[width:2 * width], self.cell.bias_ih[width:2 * width])
            gate_state = F.linear(h, self.cell.weight_hh[width:2 * width], self.cell.bias_hh[width:2 * width])
            updated = updated - torch.sigmoid(gate_input + gate_state) * h
        return self.norm(updated)


class MolecularMPNN(GraphRegressor):
    architecture = "mpnn"

    def __init__(
        self, node_dim: int = 52, edge_dim: int = 14, hidden_dim: int = 128, num_steps: int = 3,
        dropout: float = 0.2, *, pooling: str = "mean_sum", residual: bool = True, ablation: str = "none",
    ):
        block = RecurrentMessageBlock(hidden_dim, edge_dim, dropout, residual)
        encoder = GraphEncoder(node_dim, hidden_dim, [block], num_steps, pooling, ablation)
        super().__init__(encoder, regression_head(encoder.output_dim, hidden_dim, dropout))

    def message(self, h: Tensor, edge_index: Tensor, edge_attr: Tensor) -> Tensor:
        return self.encoder.blocks[0].message(h, edge_index, edge_attr)
