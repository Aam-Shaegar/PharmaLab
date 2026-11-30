import numpy as np
import optuna
import pytest

from pharmalab.optimization import objectives


def demo():
    rng = np.random.default_rng(17)
    x = rng.normal(size=(24, 17))
    y = x[:, 0] - 2 * x[:, 1]
    ids = np.arange(24)
    folds = [(ids[ids % 3 != k], ids[ids % 3 == k]) for k in range(3)]
    return (x, y, ids), folds


def test_objective_is_mean_of_three_train_fold_maes(monkeypatch, tmp_path):
    arrays, folds = demo()
    class NoValidation:
        def training_arrays(self, features):
            assert features == "descriptors"
            return arrays
    monkeypatch.setattr(objectives, "ExperimentSource", NoValidation)
    trial = optuna.trial.FixedTrial({"alpha": .1})
    value = objectives.classical_objective(trial, "ridge", "descriptors", folds, predictions_dir=tmp_path)
    scores = trial.user_attrs["folds"]
    assert len(scores) == 3
    assert np.isclose(value, np.mean([f["mae"] for f in scores]))
    with np.load(tmp_path / "0.npz") as saved:
        np.testing.assert_array_equal(saved["row_ids"], arrays[2])
        np.testing.assert_array_equal(saved["cv_fold"], arrays[2] % 3)
        np.testing.assert_allclose(np.abs(saved["predicted_logs"] - arrays[1]).mean(), value)


def test_fold_coverage_treats_missing_ids_as_error():
    arrays, folds = demo()
    with pytest.raises(ValueError, match="покрытие"):
        objectives.evaluate_folds("ridge", "descriptors", {"alpha": 1.}, arrays, folds[:1], 42)


def test_neighbor_count_is_checked_before_fit():
    X, y, ids = demo()[0]
    with pytest.raises(ValueError, match="соседей"):
        objectives.fit_estimator("knn", "descriptors", {"n_neighbors": len(X)+1}, X, y, ids)


@pytest.mark.parametrize("activation", ["relu", "leaky_relu", "gelu"])
def test_hidden_activation_trainability_and_negative_outputs(activation):
    import torch
    from pharmalab.dl.models.mlp import MolecularMLP
    model = MolecularMLP(17, [12, 4], dropout=.1, activation=activation)
    modules = {"relu": torch.nn.ReLU, "leaky_relu": torch.nn.LeakyReLU, "gelu": torch.nn.GELU}
    assert isinstance(model.hidden[1], modules[activation])
    x = torch.randn(8, 17)
    y = model(x)
    y.mean().backward()
    assert y.shape == (8, 1)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_unknown_activation_is_rejected():
    from pharmalab.dl.models.mlp import MolecularMLP
    with pytest.raises(ValueError, match="активации"):
        MolecularMLP(17, [4], activation="unknown")


def test_diagnostic_epoch_callback_reports_actual_fold_score():
    arrays, folds = demo()
    x, y, ids = arrays
    t, v = folds[0]
    params = {"learning_rate": .001, "weight_decay": .001, "dropout": .1, "batch_size": 16,
              "activation": "gelu", "loss": "huber", "huber_delta": 1.}
    history = []
    _, result = objectives.fit_mlp("small", params, x[t], y[t], ids[t], validation=(x[v], y[v], ids[v]),
                                   epochs=3, epoch_callback=lambda record: history.append(record["validation_mae"]))
    assert np.isfinite(history).all() and len(history) == 3
    assert result["best_epoch"] == np.argmin(history) + 1


def test_persisted_previous_model_keeps_its_predictions(tmp_path):
    import json
    from pharmalab.ml.artifacts import load_model, save_model, write_json
    from pharmalab.ml.evaluator import prediction_table
    from pharmalab.optimization.tuning_report import _previous
    from pharmalab.split_files import sha256_path

    X, y, ids = demo()[0]
    previous = tmp_path / "previous"
    destination = tmp_path / "winner"
    destination.mkdir()
    model, _ = objectives.fit_estimator("ridge", "descriptors", {"alpha": .1}, X, y, ids)
    save_model(model, {"feature_count": 17, "feature_set": "descriptors"}, previous)
    table = prediction_table(ids, y, model.predict(X))
    table.assign(cv_fold=ids % 3).to_csv(previous / "oof_predictions.csv", index=False)
    table.to_csv(previous / "validation_predictions.csv", index=False)
    write_json(previous / "best_params.json", {"alpha": .1})
    write_json(previous / "metrics.json", {"cv_mae_mean": .2, "cv_mae_std": .05, "oof_mae": .2})
    meta = json.loads((previous / "metadata.json").read_bytes())
    meta["output_sha256"] = {p.name: sha256_path(p) for p in previous.iterdir() if p.name != "metadata.json"}
    write_json(previous / "metadata.json", meta)
    row = {"model_name": "ridge", "feature_set": "descriptors", "cv_rmse_mean": .4,
           "artifact_path": str(previous / "model.joblib")}
    _previous(row, destination, destination)
    np.testing.assert_allclose(load_model(destination / "model").predict(X), model.predict(X))
    assert (destination / "oof_predictions.csv").read_bytes() == (previous / "oof_predictions.csv").read_bytes()
    assert json.loads((destination / "best_params.json").read_bytes())["source"] == "previous"
