import torch
from torch import Tensor, nn


def aggregate_sum(messages: Tensor, target_indices: Tensor, num_nodes: int) -> Tensor:
    result = messages.new_zeros((num_nodes, messages.size(1)))
    return result.index_add_(0, target_indices, messages)


def aggregate_mean(messages: Tensor, target_indices: Tensor, num_nodes: int) -> Tensor:
    sums = aggregate_sum(messages, target_indices, num_nodes)
    counts = torch.bincount(target_indices, minlength=num_nodes)
    return sums / counts.clamp_min(1).unsqueeze(1)


def gather_neighbor_messages(node_embeddings: Tensor, edge_index: Tensor) -> Tensor:
    return node_embeddings.index_select(0, edge_index[0])


class SimpleMessagePassing(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.self_projection = nn.Linear(input_dim, output_dim)
        self.neighbor_projection = nn.Linear(input_dim, output_dim, bias=False)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        messages = gather_neighbor_messages(x, edge_index)
        neighbors = aggregate_mean(messages, edge_index[1], x.size(0))
        return torch.relu(self.self_projection(x) + self.neighbor_projection(neighbors))
