import torch
from torch import Tensor, nn
from torch_geometric.data import Data

from .base import GraphRegressor, regression_head


class HybridMolecularGNN(GraphRegressor):
    architecture = "hybrid"

    def __init__(
        self, graph_encoder: GraphRegressor, descriptor_dim: int = 17, descriptor_hidden_dim: int = 64,
        dropout: float = 0.2,
    ):
        encoder = graph_encoder.encoder
        head = regression_head(encoder.output_dim + descriptor_hidden_dim, encoder.hidden_dim, dropout)
        super().__init__(encoder, head)
        self.backbone = graph_encoder.architecture
        self.descriptor_encoder = nn.Sequential(nn.Linear(descriptor_dim, descriptor_hidden_dim), nn.ReLU(), nn.Dropout(dropout))

    def forward(self, batch: Data) -> Tensor:
        graph = self.encode(batch)
        descriptors = self.descriptor_encoder(batch.descriptors)
        return self.head(torch.cat((graph, descriptors), dim=1))
