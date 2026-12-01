import torch
from torch import Tensor
from torch_geometric.nn import global_add_pool, global_mean_pool

from .message_passing import aggregate_mean, aggregate_sum


def graph_readout(
    node_embeddings: Tensor, batch_indices: Tensor, num_graphs: int, mode: str = "mean_sum"
) -> Tensor:
    if mode == "mean":
        return global_mean_pool(node_embeddings, batch_indices, size=num_graphs)
    if mode == "sum":
        return global_add_pool(node_embeddings, batch_indices, size=num_graphs)
    if mode != "mean_sum":
        raise ValueError(f"Неизвестный способ объединения атомов: {mode}")
    mean = global_mean_pool(node_embeddings, batch_indices, size=num_graphs)
    total = global_add_pool(node_embeddings, batch_indices, size=num_graphs)
    return torch.cat((mean, total), dim=1)


def manual_graph_readout(node_embeddings: Tensor, batch_indices: Tensor, num_graphs: int) -> Tensor:
    mean = aggregate_mean(node_embeddings, batch_indices, num_graphs)
    total = aggregate_sum(node_embeddings, batch_indices, num_graphs)
    return torch.cat((mean, total), dim=1)
