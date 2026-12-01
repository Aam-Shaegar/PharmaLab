import json
import subprocess
import sys

import joblib
import numpy as np
import pytest
import torch

from pharmalab.dl.preprocessing import fit_preprocessor
from pharmalab.gnn.graph_build import feature_schema
from pharmalab.gnn.inference import GraphPredictor
from pharmalab.gnn.models import build_model
from pharmalab.ml.development import features_from_smiles
from pharmalab.ml.prediction import predict_solubility
from pharmalab.schema import PROJECT_ROOT
from pharmalab.split_files import sha256_path


SMILES = ["CCO", "CC(=O)O", "[Na+].[Cl-]"]


def graph_artifact(folder, architecture):
    options = dict(architecture=architecture, hidden_dim=8, depth=2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = build_model(**options)
    scaler = None
    if architecture == "hybrid":
        scaler = fit_preprocessor(features_from_smiles(SMILES, "descriptors"), "descriptors")
        joblib.dump(scaler, folder / "scaler.joblib")
    torch.save(model.state_dict(), folder / "model.pt")
    (folder / "model_config.json").write_text(json.dumps(options))
    (folder / "graph_feature_schema.json").write_text(json.dumps(feature_schema()))
    hashes = {p.name: sha256_path(p) for p in folder.iterdir()}
    metadata = {"signature": {"config": {"cpu_threads": 1},
                              "provenance": {"graph_schema_sha256": hashes["graph_feature_schema.json"]}},
                "output_sha256": hashes}
    (folder / "metadata.json").write_text(json.dumps(metadata))
    return GraphPredictor(model, scaler), metadata


@pytest.mark.parametrize("architecture", ["gcn", "hybrid"])
def test_graph_predictions_from_artifact_directory_and_weight_file(tmp_path, architecture):
    reference, _ = graph_artifact(tmp_path, architecture)
    expected = reference.predict_smiles(SMILES)
    for artifact in (tmp_path, tmp_path / "model.pt"):
        result = predict_solubility(artifact, SMILES)
        assert result.dtype == np.float64 and result.shape == (3,)
        np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(reference.predict_smiles("OCC"), expected[:1], rtol=1e-5, atol=1e-5)
    with pytest.raises(ValueError, match="model.pt"):
        predict_solubility(tmp_path / "model_config.json", SMILES)


def test_graph_smiles_cli(tmp_path):
    reference, _ = graph_artifact(tmp_path, "gine")
    result = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "src/predict_solubility.py"), "--artifact", str(tmp_path), *SMILES],
        cwd=PROJECT_ROOT, capture_output=True, check=True, text=True,
    )
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    assert [r["smiles"] for r in rows] == SMILES
    np.testing.assert_allclose([r["predicted_logs"] for r in rows], reference.predict_smiles(SMILES), atol=1e-5)


@pytest.mark.parametrize("refresh_hashes", [False, True])
def test_graph_inference_rejects_modified_feature_schema(tmp_path, refresh_hashes):
    _, metadata = graph_artifact(tmp_path, "gcn")
    path = tmp_path / "graph_feature_schema.json"
    changed = feature_schema()
    changed["node_features"] = list(reversed(changed["node_features"]))
    path.write_text(json.dumps(changed))
    if refresh_hashes:
        metadata["signature"]["provenance"]["graph_schema_sha256"] = sha256_path(path)
        metadata["output_sha256"][path.name] = sha256_path(path)
        (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="Схема признаков" if refresh_hashes else "Контрольная сумма"):
        GraphPredictor.load(tmp_path)


def test_graph_inference_rejects_different_training_schema_hash_or_weights(tmp_path):
    _, metadata = graph_artifact(tmp_path, "gcn")
    original = metadata["signature"]["provenance"]["graph_schema_sha256"]
    metadata["signature"]["provenance"]["graph_schema_sha256"] = "0" * 64
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="Контрольная сумма схемы"):
        GraphPredictor.load(tmp_path)
    metadata["signature"]["provenance"]["graph_schema_sha256"] = original
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    (tmp_path / "model.pt").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Контрольная сумма"):
        GraphPredictor.load(tmp_path)
