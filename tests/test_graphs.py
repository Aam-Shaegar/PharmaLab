import numpy as np
import pytest

from pharmalab.graphs import build_adjacency_matrix, count_connected_components, get_node_degrees


@pytest.mark.parametrize(
    ("nodes", "edges", "degrees", "components"),
    [
        (0, [], [], 0),
        (1, [], [0], 1),
        (3, [(0, 1), (1, 2)], [1, 2, 1], 1),
        (4, [(0, 1), (1, 2), (1, 3)], [1, 3, 1, 1], 1),
        (6, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)], [2] * 6, 1),
        (2, [], [0, 0], 2),
        (5, [(0, 1), (1, 2), (1, 3)], [1, 3, 1, 1, 0], 2),
    ],
)
def test_simple_graph(nodes, edges, degrees, components):
    matrix = build_adjacency_matrix(nodes, edges)
    assert matrix.dtype == np.int32
    assert matrix.shape == (nodes, nodes)
    assert np.array_equal(matrix, matrix.T)
    assert not matrix.diagonal().any()
    assert get_node_degrees(matrix).tolist() == degrees
    assert sum(degrees) == 2 * len(edges)
    assert count_connected_components(matrix) == components


@pytest.mark.parametrize(
    ("nodes", "edges"),
    [(-1, []), (2, [(0, 0)]), (2, [(-1, 0)]), (2, [(0, 2)]),
     (3, [(1, 2), (2, 1)]), (2, [(0, 1.0)]), (2, [(True, 1)])],
)
def test_rejects_invalid_edges_and_node_counts(nodes, edges):
    with pytest.raises(ValueError):
        build_adjacency_matrix(nodes, edges)


@pytest.mark.parametrize("values", [[[0, 1]], [[1]], [[0, 1], [0, 0]], [[0, 2], [2, 0]]])
def test_traversal_rejects_invalid_matrix(values):
    matrix = np.array(values)
    for operation in (get_node_degrees, count_connected_components):
        with pytest.raises(ValueError):
            operation(matrix)
