import pytest
import torch
from torch_geometric.data import Batch

from pharmalab.gnn.models import build_model

from .model_inputs import ARCHITECTURES, graph_batch


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_node_equivariance_and_graph_invariance(architecture):
    batch = graph_batch()
    generator = torch.Generator().manual_seed(981)
    permutations = []
    reordered = []
    for graph in batch.to_data_list():
        order = torch.randperm(graph.num_nodes, generator=generator)
        permuted = graph.clone()
        permuted.x = graph.x[order]
        permuted.edge_index = order.argsort()[graph.edge_index]
        reordered.append(permuted)
        permutations.append(order)
    permuted_batch = Batch.from_data_list(reordered)
    model = build_model(architecture, hidden_dim=32).eval()
    rows = torch.cat([p + offset for p, offset in zip(permutations, batch.ptr[:-1], strict=True)])
    with torch.inference_mode():
        before = model.node_states(batch)
        after = model.node_states(permuted_batch)
        for original, permuted in zip(before, after, strict=True):
            torch.testing.assert_close(original[rows], permuted, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(model(batch), model(permuted_batch), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_edge_order_does_not_change_prediction(architecture):
    original = graph_batch()
    reordered = original.clone()
    order = torch.randperm(original.num_edges, generator=torch.Generator().manual_seed(142))
    reordered.edge_index = original.edge_index[:, order]
    reordered.edge_attr = original.edge_attr[order]
    model = build_model(architecture, hidden_dim=32).eval()
    with torch.inference_mode():
        torch.testing.assert_close(model(reordered), model(original), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_equivalent_smiles_and_batch_composition(architecture):
    batch = graph_batch(("CCO", "OCC", "C(C)O", "C", "c1ccccc1"))
    model = build_model(architecture, hidden_dim=32).eval()
    with torch.inference_mode():
        predictions = model(batch)
        torch.testing.assert_close(predictions[0].expand(3, 1), predictions[:3], atol=1e-5, rtol=1e-5)
        for index, graph in enumerate(batch.to_data_list()):
            torch.testing.assert_close(model(graph), predictions[index:index + 1], atol=1e-5, rtol=1e-5)
