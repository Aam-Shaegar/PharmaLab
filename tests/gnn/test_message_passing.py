import torch

from pharmalab.gnn.message_passing import SimpleMessagePassing, aggregate_mean, aggregate_sum, gather_neighbor_messages


def test_chain_sum_and_mean_with_isolated_atom():
    atoms = torch.tensor([[1., 2.], [3., 4.], [5., 6.], [7., 8.]])
    edges = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    messages = gather_neighbor_messages(atoms, edges)
    torch.testing.assert_close(messages, atoms[[0, 1, 1, 2]])
    torch.testing.assert_close(aggregate_sum(messages, edges[1], 4), torch.tensor([[3., 4.], [6., 8.], [3., 4.], [0., 0.]]))
    torch.testing.assert_close(aggregate_mean(messages, edges[1], 4), torch.tensor([[3., 4.], [3., 4.], [3., 4.], [0., 0.]]))


def test_message_passing_uses_neighbor_mean_and_self_for_isolated_atom():
    layer = SimpleMessagePassing(2, 2)
    with torch.no_grad():
        layer.self_projection.weight.copy_(torch.eye(2))
        layer.self_projection.bias.fill_(0.5)
        layer.neighbor_projection.weight.copy_(2 * torch.eye(2))
    x = torch.tensor([[1., 2.], [3., 4.], [5., 6.], [7., 8.]], requires_grad=True)
    edges = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    prediction = layer(x, edges)
    expected = x + 0.5 + torch.tensor([[6., 8.], [6., 8.], [6., 8.], [0., 0.]])
    torch.testing.assert_close(prediction, expected)
    torch.testing.assert_close(prediction, layer(x, edges[:, [2, 1, 3, 0]]))
    prediction.sum().backward()
    for parameter in layer.parameters():
        assert parameter.grad is not None
        assert torch.all(parameter.grad > 0)


def test_empty_neighborhoods_preserve_dtype_and_gradients():
    rows = torch.empty((0, 3), dtype=torch.float64, requires_grad=True)
    index = torch.empty(0, dtype=torch.int64)
    pooled = aggregate_mean(rows, index, 2)
    torch.testing.assert_close(pooled, torch.zeros((2, 3), dtype=torch.float64))
    pooled.sum().backward()
    assert rows.grad.shape == rows.shape
