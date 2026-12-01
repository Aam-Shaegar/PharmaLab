import pytest
import torch

from gnn.graph_builder import smiles_to_graph, validate_graph


@pytest.mark.parametrize(("smiles", "nodes", "edges"), [("C", 1, 0), ("CCO", 3, 4), ("CC(O)C", 4, 6),
    ("c1ccccc1", 6, 12), ("CC(=O)O", 4, 6), ("[Na+].[Cl-]", 2, 0), ("CC(=O)Oc1ccccc1C(=O)O", 13, 26)])
def test_graph_contract(smiles, nodes, edges):
    data = smiles_to_graph(smiles)
    assert data.x.shape == (nodes, 52) and data.x.dtype == torch.float32
    assert data.edge_index.shape == (2, edges) and data.edge_index.dtype == torch.long
    assert data.edge_attr.shape == (edges, 14) and data.edge_attr.dtype == torch.float32
    assert data.num_nodes == nodes
    assert set(data.keys()) == {"x", "num_nodes", "edge_index", "edge_attr"}
    for column in range(0, edges, 2):
        assert torch.equal(data.edge_index[:, column], data.edge_index[:, column + 1].flip(0))
        assert torch.equal(data.edge_attr[column], data.edge_attr[column + 1])


@pytest.mark.parametrize("value", [None, "C1CC", "", "*C"])
def test_invalid_graph_input(value):
    with pytest.raises(ValueError):
        smiles_to_graph(value)


@pytest.mark.parametrize("problem", ["reverse", "self", "index", "attr", "duplicate", "finite"])
def test_validate_graph_checks_edges(problem):
    graph = smiles_to_graph("CCO")
    if problem == "reverse":
        graph.edge_index[:, 0] = graph.edge_index[:, 1]
    if problem == "self":
        graph.edge_index[1, 0] = graph.edge_index[0, 0]
    if problem == "index":
        graph.edge_index[1, 0] = graph.num_nodes
    if problem == "attr":
        graph.edge_attr[0, 0] += 1
    if problem == "duplicate":
        graph.edge_index = graph.edge_index.repeat(1, 2)
        graph.edge_attr = graph.edge_attr.repeat(2, 1)
    if problem == "finite":
        graph.x[0, 0] = torch.nan
    with pytest.raises(ValueError):
        validate_graph(graph)
