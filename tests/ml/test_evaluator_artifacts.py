import json

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pharmalab.ml.artifacts import load_model, save_model
from pharmalab.ml.evaluator import benchmark_inference, calculate_residuals, evaluate_model
from pharmalab.split_files import sha256_path


def test_residuals_have_observation_minus_prediction_sign():
    np.testing.assert_array_equal(calculate_residuals([-3, -1], [-2, -2]), [-1, 1])


@pytest.mark.parametrize("actual,predicted", [([], []), ([1], [1, 2]), ([[1]], [1]), ([np.nan], [1]), ([1], [np.inf])])
def test_bad_predictions_are_rejected(actual, predicted):
    with pytest.raises(ValueError):
        calculate_residuals(actual, predicted)


def test_evaluator_checks_prediction_identity():
    X = np.array([[0], [1], [2]])
    y = np.array([4.0, 0, -4.0])
    model = LinearRegression().fit(X, y)
    output = evaluate_model(model, X, y, np.array([81, 5, 37]))
    assert output["metrics"]["mae"] < 1e-12
    np.testing.assert_array_equal(output["predictions"]["row_id"], [81, 5, 37])
    with pytest.raises(ValueError, match="row_id"):
        evaluate_model(model, X, y, np.array([81, 5, 81]))


def test_benchmark_times_transform_and_ready_features():
    X = np.arange(120, dtype=float).reshape(-1, 1)
    model = LinearRegression().fit(X, X.ravel())
    calls = []

    def transform(rows):
        calls.append(len(rows))
        return rows

    latency = benchmark_inference(model, X, transform=transform)
    assert calls.count(1) == 110 and calls.count(100) == 20
    assert 0 < latency["single_median_ms"] <= latency["single_p95_ms"]
    assert 0 < latency["batch_median_ms"] <= latency["batch_p95_ms"]
    assert latency["batch_size"] == 100


def test_persistence_round_trip_verifies_model_checksum(tmp_path):
    X = np.arange(24, dtype=float).reshape(8, 3)
    y = X[:, 1] * 2 - 5
    model = make_pipeline(StandardScaler(), LinearRegression()).fit(X, y)
    save_model(model, {"model_name": "linear_regression"}, tmp_path)
    info = json.loads((tmp_path / "metadata.json").read_bytes())
    path = tmp_path / "model.joblib"
    assert info["model_sha256"] == sha256_path(path)
    np.testing.assert_allclose(load_model(path).predict(X), model.predict(X))
    with path.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="сумма"):
        load_model(tmp_path)


def test_smiles_inference_reproduces_training_feature_contract(tmp_path):
    import pandas as pd

    from pharmalab.clean_features import build_feature_arrays
    from pharmalab.ml.development import features_from_smiles
    from pharmalab.ml.models.esol import build_esol_archive

    smiles = ["CCO", "C[C@H](O)F", "Oc1ccccc1", "CC(=O)[O-].[Na+]", "[13CH4]"]
    source = pd.DataFrame({"row_id": np.arange(len(smiles)), "canonical_smiles": smiles,
                           "Solubility": np.linspace(-1, 1, len(smiles))})
    clean, arrays, errors = build_feature_arrays(source)
    assert errors.empty
    path = tmp_path / "esol.npz"
    build_esol_archive(clean, path)
    with np.load(path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(features_from_smiles(smiles, "esol"), archive["X_esol"])
    np.testing.assert_allclose(features_from_smiles(smiles, "descriptors"), arrays["X_descriptors"], rtol=1e-7, atol=1e-8)
    np.testing.assert_array_equal(features_from_smiles(smiles, "morgan"), arrays["X_morgan"])
    combined = np.column_stack((arrays["X_descriptors"], arrays["X_morgan"]))
    np.testing.assert_allclose(features_from_smiles(smiles, "combined"), combined, rtol=1e-7, atol=1e-8)
    np.testing.assert_array_equal(features_from_smiles(smiles, "dummy"), np.zeros((len(smiles), 1)))
