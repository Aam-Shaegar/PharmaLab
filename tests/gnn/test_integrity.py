import json

import pytest

from pharmalab.gnn.integrity import verify_completed_folds, verify_graph_source
from pharmalab.split_files import sha256_path


def test_old_graphs_with_valid_own_manifest_rejected(tmp_path):
    processed = tmp_path / "data/processed"
    splits = processed / "splits/hybrid_scaffold"
    splits.mkdir(parents=True)
    (tmp_path / "configs").mkdir()
    schema = tmp_path / "configs/graph_features.json"
    schema.write_text("{}")
    archive = processed / "graphs.npz"
    archive.write_bytes(b"synthetic")
    (splits / "manifest.json").write_text(json.dumps({"dataset_sha256": "current", "total_rows": 2}))
    meta = {"dataset_sha256": "current", "graph_count": 2, "failed_graphs": 0,
            "graph_features_sha256": sha256_path(schema), "graphs_sha256": sha256_path(archive)}
    path = processed / "graph_manifest.json"
    path.write_text(json.dumps(meta))
    verify_graph_source(tmp_path)
    path.write_text(json.dumps({**meta, "dataset_sha256": "older"}))
    with pytest.raises(ValueError):
        verify_graph_source(tmp_path)


def test_tampered_cv_score_cannot_select_backbone(tmp_path):
    folder = tmp_path / "mpnn/depth_5/cv/fold_1"
    folder.mkdir(parents=True)
    names = ("metrics.json", "predictions.csv", "model.pt", "model_config.json")
    for name in names:
        (folder / name).write_bytes(b"reference")
    meta = {"training_scope": "cv_train_only", "test_evaluated": False,
            "output_sha256": {name: sha256_path(folder / name) for name in names}}
    (folder / "metadata.json").write_text(json.dumps(meta))
    verify_completed_folds(tmp_path)
    (folder / "metrics.json").write_text('{"mae": 0}')
    with pytest.raises(ValueError):
        verify_completed_folds(tmp_path)
