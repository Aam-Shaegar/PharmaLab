import pytest
import torch
from torch.nn import functional as F
from torch_geometric.data import Batch

from pharmalab.gnn.bond_features import BOND_TYPES
from pharmalab.gnn.graph_builder import smiles_to_graph
from pharmalab.gnn.models import build_model


@pytest.mark.parametrize("architecture", ["gcn", "gine", "gatv2", "mpnn"])
def test_learning_two_targets_distinguished_only_by_edge_features(architecture):
    first = smiles_to_graph("CON")
    second = first.clone()
    second.edge_attr[:2, :len(BOND_TYPES)] = 0
    second.edge_attr[:2, BOND_TYPES.index("DOUBLE")] = 1
    assert torch.equal(first.x, second.x) and torch.equal(first.edge_index, second.edge_index)
    batch = Batch.from_data_list([first, second])
    targets = torch.tensor([[-1.], [1.]])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(38)
        model = build_model(architecture, depth=2, hidden_dim=32, dropout=0.).eval()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.)
        for _ in range(160):
            optimizer.zero_grad(set_to_none=True)
            predicted = model(batch)
            if architecture == "gcn":
                torch.testing.assert_close(predicted[0], predicted[1], rtol=0, atol=1e-6)
                assert (predicted - targets).abs().mean().item() >= .99999
                return
            if (predicted - targets).abs().max().item() < .05:
                return
            F.mse_loss(predicted, targets).backward()
            optimizer.step()
        pytest.fail(f"{architecture}: прогнозы {predicted.detach().flatten().tolist()} для целей −1 и +1")
