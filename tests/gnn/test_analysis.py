import json

import numpy as np
import pandas as pd
import pytest
import torch
from torch_geometric.data import Batch

from pharmalab.gnn.analysis import AnalysisInputs, final_folders
from pharmalab.gnn.analysis_depth import ablation_report, diagnose_layers, layer_geometry
from pharmalab.gnn.analysis_embeddings import project_representations
from pharmalab.gnn.analysis_explanations import input_times_gradient, select_examples
from pharmalab.gnn.graph_builder import smiles_to_graph
from pharmalab.gnn.models import build_model
from pharmalab.split_files import sha256_path


def test_neighbor_cosine_excludes_zero_norm_bonds_and_isolated_atoms():
    batch = Batch.from_data_list([smiles_to_graph("CCO"), smiles_to_graph("C")])
    h = torch.tensor([[1., 0.], [1., 0.], [0., 0.], [9., 7.]])
    stats = layer_geometry(h, batch)
    assert stats["valid_bonds"] == stats["zero_norm_bonds"] == 1
    assert stats["cosine_sum"] == pytest.approx(1.0)
    assert stats["distance_sum"] == pytest.approx(2 / 3)
    assert stats["molecules"] == 2 and stats["molecules_with_pairs"] == 1
    assert stats["variance_sum"] == pytest.approx(1 / 9)


def test_depth_diagnostic_uses_gradient_of_whole_fold():
    model = build_model("gine", depth=2, hidden_dim=8, dropout=0)
    graphs = [smiles_to_graph(s) for s in ("C", "CCC", "CCO")]
    for graph in graphs:
        graph.y = torch.tensor([[1.]])
    one = diagnose_layers(model, [Batch.from_data_list(graphs)])
    split = diagnose_layers(model, [Batch.from_data_list(graphs[:1]), Batch.from_data_list(graphs[1:])])
    for left, right in zip(one, split, strict=True):
        assert left["gradient_norm"] == pytest.approx(right["gradient_norm"], abs=1e-5)
        assert left["mean_neighbor_cosine"] == pytest.approx(right["mean_neighbor_cosine"], abs=1e-5)
        assert left["activation_gradient_norm"] == pytest.approx(right["activation_gradient_norm"], abs=1e-5)
        assert left["molecules_with_valid_bonds"] == 2
    assert all(p.grad is None for p in model.parameters())


def test_pca_training_axes_are_independent_of_validation():
    generator = np.random.default_rng(42)
    train = generator.normal(size=(28, 17))
    val = generator.normal(size=(12, 17))
    first, val_xy, ratio = project_representations(train, val, scale=True)
    again, other_xy, other_ratio = project_representations(train, val + 100., scale=True)
    np.testing.assert_array_equal(first, again)
    np.testing.assert_array_equal(ratio, other_ratio)
    assert not np.allclose(val_xy, other_xy)


def test_largest_errors_and_seeded_random_molecules_do_not_overlap():
    table = pd.DataFrame({"absolute_error": np.arange(60) / 10}, index=np.arange(100, 160))
    selection = select_examples(table)
    assert selection == select_examples(table.sample(frac=1., random_state=8))
    assert {idx for idx, kind in selection if kind == "largest_error"} == set(range(150, 160))
    assert len({idx for idx, _ in selection}) == 20
    assert len({idx for idx, kind in selection if kind == "random"}) == 10


def test_input_times_gradient_has_exact_atomwise_definition():
    class Linear(torch.nn.Module):
        def forward(self, batch):
            return 2 * batch.x[:, 0].sum() - 3 * batch.x[:, 1].sum()

    graph = smiles_to_graph("CCO")
    graph.x = torch.tensor([[1., 2.], [3., 1.], [7., 0.]])
    prediction, sensitivity = input_times_gradient(Linear(), graph)
    assert prediction == pytest.approx(13.)
    np.testing.assert_array_equal(sensitivity, [8, 9, 14])
    assert not graph.x.requires_grad


def cv_rows():
    rows = []
    for architecture, score in (("gcn", .7), ("gine", .6), ("gatv2", .9), ("mpnn", .8),
                                ("atom_pooling", .8), ("hybrid", .5)):
        for depth in (3, 5) if architecture not in ("atom_pooling", "hybrid") else (3,):
            for fold in range(3):
                rows.append(dict(architecture=architecture, depth=depth, fold=fold, variant="full", mae=score + depth / 10))
    for variant in ("no_edges", "no_stereo", "mean_only", "sum_only", "no_residual"):
        for fold in range(3):
            rows.append(dict(architecture="gine", depth=3, fold=fold, variant=variant, mae=.95))
    return pd.DataFrame(rows)


def test_ablation_is_paired_by_fold():
    cv = cv_rows().sample(frac=1., random_state=1)
    result = ablation_report(cv)
    assert len(result) == 21 and result[["variant", "fold"]].drop_duplicates().shape[0] == 21
    np.testing.assert_allclose(result[result.variant == "no_edges"].delta_mae, .05)
    with pytest.raises(ValueError):
        ablation_report(cv.drop(cv[cv.variant == "no_edges"].index[0]))


def test_final_folder_uses_cv_and_excludes_controls_for_pure_selection(tmp_path):
    for name in ("gcn", "mpnn", "gatv2", "gine", "hybrid", "atom_pooling"):
        path = tmp_path / name / "depth_3/final/metadata.json"
        path.parent.mkdir(parents=True)
        path.write_text("{}")
    folders, best = final_folders(tmp_path, cv_rows())
    assert len(folders) == 6 and best == "gine"


def test_saved_predictions_match_ids_truth_and_weights(tmp_path):
    ids, y = [2, 4], [1.01, 2.1]
    path = tmp_path / "predictions.csv"
    pd.DataFrame({"row_id": ids, "y_true": y, "y_pred": [1., 2.]}).to_csv(path, index=False)
    (tmp_path / "metadata.json").write_text(json.dumps({"output_sha256": {path.name: sha256_path(path)}}))
    result = AnalysisInputs.check_predictions(path, ids[::-1], y[::-1], [2., 1.])
    np.testing.assert_allclose(result.absolute_error, [.01, .1])
    with pytest.raises(ValueError):
        AnalysisInputs.check_predictions(path, ids, y, [2., 1.])
