import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from gnn.graph_builder import smiles_to_graph
from gnn.graph_store import GraphStore
from pharmalab.gnn.graph_build import build_graph_dataset, feature_schema
from pharmalab.split_files import sha256_path


def test_store_roundtrip(tmp_path):
    ids = np.array([14, 3, 92], dtype=np.int64)
    graphs = [smiles_to_graph(s) for s in ("CO", "[Na+].[Cl-]", "c1ccccc1")]
    path = tmp_path / "graphs.npz"
    GraphStore.from_graphs(ids, graphs).save(path)
    loaded = GraphStore.load(path)
    for row_id, graph in zip(ids, graphs, strict=True):
        recovered = loaded.graph(row_id)
        assert recovered.num_nodes == graph.num_nodes
        for key in ("x", "edge_index", "edge_attr"):
            assert torch.equal(graph[key], recovered[key])
    with np.load(path, allow_pickle=False) as arrays:
        assert set(arrays.files) == {"row_ids", "node_features", "edge_index", "edge_features", "node_ptr", "edge_ptr"}
        np.testing.assert_array_equal(arrays["node_ptr"], [0, 2, 4, 10])
        np.testing.assert_array_equal(arrays["edge_ptr"], [0, 2, 2, 14])


@pytest.mark.parametrize("problem", ["id", "shape", "cross_graph", "ptr", "reverse"])
def test_archive_rejects_malformed_graphs(tmp_path, problem):
    path = tmp_path / "graphs.npz"
    GraphStore.from_graphs(np.array([2, 4]), [smiles_to_graph("CC"), smiles_to_graph("C")]).save(path)
    with np.load(path) as archive:
        arrays = dict(archive)
    if problem == "id":
        arrays["row_ids"][:] = 0
    if problem == "shape":
        arrays["node_features"] = arrays["node_features"][:, :6]
    if problem == "cross_graph":
        arrays["edge_index"][0, 0] = 2
    if problem == "ptr":
        arrays["node_ptr"][1] = -1
    if problem == "reverse":
        arrays["edge_features"][1] = 0
    with pytest.raises(ValueError):
        GraphStore(**arrays)


def test_dataset_build_without_target_column(tmp_path):
    config = tmp_path / "configs/graph_features.json"
    config.parent.mkdir()
    config.write_text(json.dumps(feature_schema()))
    processed = tmp_path / "data/processed"
    processed.mkdir(parents=True)
    clean = processed / "clean_dataset.csv"
    pd.DataFrame({"row_id": [12, 24], "canonical_smiles": ["CCO", "[Li+].[Cl-]"]}).to_csv(clean, index=False)
    (processed / "cleaning_manifest.json").write_text(json.dumps({
        "kept_rows": 2, "output_sha256": {clean.name: sha256_path(clean)}}))
    manifest = build_graph_dataset(tmp_path)
    store = GraphStore.load(processed / "graphs.npz")
    assert manifest["graph_count"] == len(store.row_ids) == 2
    report = tmp_path / "reports/gnn/dataset"
    stats = json.loads((report / "graph_statistics.json").read_text())
    assert (stats["edgeless_graphs"], stats["multicomponent_graphs"]) == (1, 1)
    unexpected = pd.read_csv(report / "unknown_categories.csv").to_dict(orient="records")
    assert unexpected == [{"unit": "atom", "feature": "element", "raw_value": "Li", "count": 1}]
    assert sha256_path(processed / "graphs.npz") == manifest["graphs_sha256"]
    assert sha256_path(config) == manifest["graph_features_sha256"]
    assert (report / "nodes_histogram.png").stat().st_size > 1000
    with pytest.raises(ValueError, match="сумма"):
        GraphStore.load(processed / "graphs.npz", "bad")
