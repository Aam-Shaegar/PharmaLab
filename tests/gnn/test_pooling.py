import pytest
import torch

from pharmalab.gnn.pooling import graph_readout, manual_graph_readout


@pytest.mark.parametrize("num_graphs", (3, 4))
def test_pooled_mean_and_sum_match_manual_implementation(num_graphs):
    h = torch.arange(30, dtype=torch.float64).reshape(6, 5)
    groups = torch.tensor([2, 1, 0, 1, 2, 2])
    expected = torch.stack([h[groups == i].sum(dim=0) for i in range(num_graphs)])
    counts = groups.bincount(minlength=num_graphs).clamp_min(1).reshape(-1, 1)
    result = graph_readout(h, groups, num_graphs)
    torch.testing.assert_close(result, torch.cat([expected / counts, expected], dim=1))
    torch.testing.assert_close(result, manual_graph_readout(h, groups, num_graphs))
    torch.testing.assert_close(result[:, :5], graph_readout(h, groups, num_graphs, "mean"))
    torch.testing.assert_close(result[:, 5:], graph_readout(h, groups, num_graphs, "sum"))


def test_unknown_pooling_raises():
    with pytest.raises(ValueError):
        graph_readout(torch.ones(1, 1), torch.zeros(1, dtype=torch.long), 1, "median")
