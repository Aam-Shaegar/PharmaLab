import joblib
import numpy as np
import pytest
from scipy import sparse
from sklearn.base import clone, is_regressor
from sklearn.model_selection import ParameterGrid

from pharmalab.ml.model_registry import experiment_matrix, get_model, get_parameter_grid, list_available_models
from pharmalab.ml.preprocessing import build_model_pipeline, build_preprocessor
from pharmalab.ml.runtime import call_with_model_runtime


@pytest.mark.parametrize("name", list_available_models())
def test_registered_estimators_support_regression_api(name):
    call_with_model_runtime(name, check_estimator_api, name)


def check_estimator_api(name):
    model = get_model(name, {})
    assert is_regressor(model)
    assert hasattr(clone(model), "predict")


def test_registry_has_exact_experiment_matrix_and_grids():
    expected = {"dummy_mean": 1, "dummy_median": 1, "esol_fixed_rdkit_approx": 1, "esol_refit": 1,
                "linear_regression": 1, "ridge": 4, "lasso": 3, "elastic_net": 6, "knn": 6, "svr": 6,
                "tanimoto_knn": 6, "random_forest": 8, "extra_trees": 8, "gradient_boosting": 8,
                "xgboost": 4, "catboost": 4, "lightgbm": 8}
    assert len(experiment_matrix()) == len(set(experiment_matrix())) == 41
    assert {m: len(ParameterGrid(get_parameter_grid(m))) for m in list_available_models()} == expected


def test_unknown_model_and_incompatible_feature_set_are_rejected():
    with pytest.raises(ValueError):
        get_model("gradient_descent", {})
    with pytest.raises(ValueError):
        get_parameter_grid("gradient_descent")
    with pytest.raises(ValueError):
        build_preprocessor("tanimoto_knn", "descriptors")


def test_configured_cpu_threads_seed_and_parameters():
    model = get_model("random_forest", {"max_depth": 16}, seed=77)
    assert model.get_params()["random_state"] == 77
    assert model.get_params()["n_jobs"] == 4
    assert model.get_params()["n_estimators"] == 300
    assert model.get_params()["max_depth"] == 16


def test_training_only_scaler_keeps_all_fingerprint_bits():
    rng = np.random.default_rng(42)
    bits = rng.integers(0, 2, size=(5, 2048))
    train = np.column_stack((np.full((5, 17), 3.), bits))
    val = np.column_stack((np.full((5, 17), 9.), bits))
    pipeline = build_model_pipeline(get_model("ridge", {}), "ridge", "combined")
    pipeline.fit(train, np.arange(5.))
    transformed = pipeline[:-1].transform(val)
    assert sparse.isspmatrix_csr(transformed)
    values = transformed.toarray()
    np.testing.assert_array_equal(values[:, :17], 6.)
    np.testing.assert_array_equal(values[:, 17:], bits)


@pytest.mark.parametrize("name", ["random_forest", "extra_trees", "catboost", "lightgbm", "gradient_boosting"])
def test_trees_keep_descriptors_and_morgan_unchanged(name):
    assert build_preprocessor(name, "combined") == "passthrough"


def test_repeated_ridge_fits_and_joblib_round_trip(tmp_path):
    rng = np.random.default_rng(43)
    x = rng.normal(size=(24, 17))
    y = rng.normal(size=24)
    model = build_model_pipeline(get_model("ridge", {"alpha": 10.}), "ridge", "descriptors")
    first = model.fit(x, y).predict(x)
    np.testing.assert_array_equal(clone(model).fit(x, y).predict(x), first)
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    np.testing.assert_array_equal(joblib.load(path).predict(x), first)


@pytest.mark.parametrize(("name", "rounds"), [
    ("xgboost", "n_estimators"), ("catboost", "iterations"), ("lightgbm", "n_estimators"),
])
def test_external_regressor_grid_search_and_serialization(tmp_path, name, rounds):
    call_with_model_runtime(name, check_external_grid_search, tmp_path, name, rounds)


def check_external_grid_search(tmp_path, name, rounds):
    from sklearn.model_selection import GridSearchCV, GroupKFold

    rng = np.random.default_rng(42)
    x = rng.normal(size=(90, 17))
    y = 2 * x[:, 0] + x[:, 1]
    groups = np.repeat(np.arange(9), 10)
    estimator = get_model(name, {rounds: 2})
    pipeline = build_model_pipeline(clone(estimator), name, "descriptors")
    search = GridSearchCV(pipeline, {f"model__{rounds}": [2, 4]}, cv=GroupKFold(3),
                          scoring="neg_mean_absolute_error", error_score="raise")
    search.fit(x, y, groups=groups)
    predictions = search.predict(x)
    assert np.isfinite(predictions).all()
    assert np.isfinite(search.cv_results_["mean_test_score"]).all()
    path = tmp_path / f"{name}.joblib"
    joblib.dump(search.best_estimator_, path)
    np.testing.assert_allclose(joblib.load(path).predict(x), predictions, rtol=1e-7, atol=1e-8)
