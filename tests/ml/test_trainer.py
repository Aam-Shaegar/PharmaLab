import json

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import ParameterGrid

from pharmalab.ml.cross_validation import build_cv_folds
from pharmalab.ml.development import DevelopmentData
from pharmalab.ml.metrics import mae
from pharmalab.ml.model_registry import get_parameter_grid
from pharmalab.ml.trainer import CandidateSearchError, generate_oof_predictions, run_experiment, train_model, tune_model
from pharmalab.schema import PROJECT_ROOT


@pytest.fixture
def config():
    return json.loads((PROJECT_ROOT / "configs" / "classical_models.json").read_bytes())


@pytest.fixture
def data():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(24, 17))
    y = X[:, 0] + X[:, 1] + rng.normal(size=len(X)) * 0.3
    ids = np.arange(len(X))
    groups = ids[:18] // 2
    folds = build_cv_folds(ids[:18], groups)
    return DevelopmentData("descriptors", X[:18], y[:18], ids[:18], np.full(18, "CCO"),
                           X[18:], y[18:], ids[18:], np.full(6, "CCO"), groups, folds)


def test_oof_matches_manually_held_out_means(data):
    model = DummyRegressor(strategy="mean")
    oof = generate_oof_predictions(model, data.X_train, data.y_train, data.folds)
    for training, held in data.folds:
        np.testing.assert_allclose(oof[held], np.mean(data.y_train[training]))


@pytest.mark.parametrize("defect", ["repeated", "missing", "in_fold", "out_of_bounds"])
def test_invalid_oof_coverage(data, defect):
    folds = list(data.folds)
    if defect == "repeated":
        folds.append(folds[0])
    elif defect == "missing":
        folds.pop()
    elif defect == "in_fold":
        folds[0] = (np.append(folds[0][0], folds[0][1][0]), folds[0][1])
    else:
        folds[0] = (folds[0][0], np.append(folds[0][1], len(data.y_train)))
    with pytest.raises(ValueError):
        generate_oof_predictions(DummyRegressor(), data.X_train, data.y_train, folds)


def test_grid_selects_group_fold_mae_and_refits_entire_train(config, data):
    search = tune_model("ridge", data.feature_set, data.X_train, data.y_train, data.groups, data.folds, config=config)
    by_alpha = {}
    for params in ParameterGrid(get_parameter_grid("ridge", config=config)):
        fold_errors = []
        for fit, valid in data.folds:
            model = train_model("ridge", data.feature_set, params, data.X_train[fit], data.y_train[fit], config=config)
            fold_errors.append(mae(data.y_train[valid], model.predict(data.X_train[valid])))
        by_alpha[params["alpha"]] = np.mean(fold_errors)
    alpha = min(by_alpha, key=by_alpha.get)
    assert search.best_params_ == {"model__alpha": alpha}
    assert -search.best_score_ == pytest.approx(by_alpha[alpha])
    np.testing.assert_allclose(search.best_estimator_.named_steps["preprocessor"].mean_, data.X_train.mean(axis=0))


def test_baseline_uses_first_combination(config, data):
    search = tune_model("ridge", data.feature_set, data.X_train, data.y_train, data.groups, data.folds,
                        config=config, mode="baseline")
    assert search.best_params_ == {"model__alpha": get_parameter_grid("ridge", config=config)["alpha"][0]}
    assert len(search.cv_results_["params"]) == 1


def test_bad_candidate_is_recorded_and_excluded(config, data):
    config["models"]["ridge"]["grid"]["alpha"] = [-1, 0.5]
    search = tune_model("ridge", data.feature_set, data.X_train, data.y_train, data.groups, data.folds, config=config)
    assert search.best_params_ == {"model__alpha": 0.5}
    assert search.failed_candidates_[0]["params"] == {"alpha": -1}
    assert search.failed_candidates_[0]["error"]


def test_unconverged_fit_is_logged_as_failure(config, data):
    config["models"]["lasso"]["params"].update(max_iter=1, tol=1e-14)
    config["models"]["lasso"]["grid"]["alpha"] = [1e-6]
    with pytest.raises(CandidateSearchError) as err:
        tune_model("lasso", data.feature_set, data.X_train, data.y_train, data.groups, data.folds, config=config)
    assert err.value.failures[0]["params"] == {"alpha": 1e-6}
    with pytest.raises(ConvergenceWarning):
        train_model("lasso", data.feature_set, {"alpha": 1e-6}, data.X_train, data.y_train, config=config)


def test_artifact_resume_checks_predictions_and_inputs(tmp_path, config, data):
    provenance = {key: key * 2 for key in ("dataset_sha256", "split_manifest_sha256", "cv_folds_sha256",
                                           "config_sha256", "git_commit")}
    provenance["library_versions"] = {"test": "1"}
    options = dict(config=config, provenance=provenance, output_dir=tmp_path / "pair", mode="baseline")
    result = run_experiment("ridge", data, **options)
    out = options["output_dir"]
    table = pd.read_csv(out / "validation_predictions.csv")
    assert np.array_equal(table.row_id, data.validation_ids)
    assert result["validation_mae"] == pytest.approx(table.absolute_error.mean())
    oof = pd.read_csv(out / "oof_predictions.csv")
    assert np.array_equal(oof.row_id, data.train_ids)
    assert set(oof.cv_fold) == {0, 1, 2}
    assert result["oof_mae"] == pytest.approx(oof.absolute_error.mean())
    assert result == run_experiment("ridge", data, **options, resume=True)
    with pytest.raises(FileExistsError):
        run_experiment("ridge", data, **options)
    with pytest.raises(ValueError, match="git_commit"):
        run_experiment("ridge", data, **{**options, "provenance": {**provenance, "git_commit": "other"}}, resume=True)
    (out / "validation_predictions.csv").write_text("row_id\n")
    with pytest.raises(ValueError, match="сумма"):
        run_experiment("ridge", data, **options, resume=True)


def test_failed_experiment_has_inspectable_error_without_success_manifest(tmp_path, config, data):
    config["models"]["ridge"]["grid"]["alpha"] = [-1]
    with pytest.raises(CandidateSearchError):
        run_experiment("ridge", data, config=config, provenance={"git_commit": "test"}, output_dir=tmp_path / "run")
    failed = json.loads((tmp_path / "run/failure.json").read_bytes())
    assert failed["model_name"] == "ridge" and failed["status"] == "failed"
    assert not (tmp_path / "run/metadata.json").exists()
    assert pd.read_csv(tmp_path / "run/failures.csv").iloc[0].error
