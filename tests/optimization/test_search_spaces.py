import numpy as np
import optuna
import pytest

from pharmalab.optimization.search_spaces import suggest_parameters
from pharmalab.optimization.tuner import create_study, run_optimization


@pytest.mark.parametrize("name", ["ridge", "lasso", "elastic_net", "knn", "svr", "tanimoto_knn", "random_forest",
                                  "extra_trees", "gradient_boosting", "xgboost", "catboost", "lightgbm",
                                  "mlp_small", "mlp_medium", "mlp_large"])
def test_search_spaces_reconstruct_trial(name):
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=42))
    trial = study.ask()
    params = suggest_parameters(trial, name)
    reconstructed = suggest_parameters(optuna.trial.FixedTrial(trial.params), name)
    assert params and params == reconstructed
    if name == "lightgbm":
        assert 8 <= params["num_leaves"] <= 2**params["max_depth"] and params["subsample_freq"] == 1
    if name == "catboost":
        assert params["bootstrap_type"] == "Bayesian"
    if name == "knn":
        assert params["metric"] == "minkowski" and params["p"] in (1, 2)


@pytest.mark.parametrize("loss", ["mse", "huber"])
def test_conditional_huber_delta(loss):
    params = dict(learning_rate=.001, weight_decay=.0001, dropout=.2, batch_size=64, activation="relu",
                  loss=loss, huber_delta=1.)
    actual = suggest_parameters(optuna.trial.FixedTrial(params), "mlp_small")
    assert ("huber_delta" in actual) == (loss == "huber")


def test_unknown_model():
    with pytest.raises(ValueError):
        suggest_parameters(optuna.trial.FixedTrial({}), "dummy_median")


def test_resuming_sqlite_obeys_total_budget(tmp_path):
    db = str(tmp_path / "studies.db")
    def score(trial):
        return (trial.suggest_float("alpha", .1, 1.) - .4)**2
    study = create_study("tiny", db, 42)
    run_optimization(study, score, 2)
    initial = [t.params for t in study.trials]
    revived = create_study("tiny", db, 42)
    result = run_optimization(revived, score, 3)
    assert initial == [t.params for t in revived.trials[:2]]
    assert len(revived.trials) == 3 and np.isclose(result["value"], min(t.value for t in revived.trials))
    assert len(study.trials) == 3
    with pytest.raises(ValueError):
        run_optimization(revived, score, 2)


def test_failed_trial_remains_visible(tmp_path):
    study = create_study("fail", str(tmp_path / "study.db"), 42)
    def fail(trial):
        raise ValueError("Invalid estimator")
    with pytest.raises(RuntimeError):
        run_optimization(study, fail, 1)
    assert study.trials[0].state == optuna.trial.TrialState.FAIL


def test_nonfatal_convergence_diagnostic_keeps_numeric_objective(tmp_path):
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    study = create_study("warning", str(tmp_path / "study.db"), 42)

    def objective(trial):
        trial.set_user_attr("folds", [{"fold": 0}])
        warnings.warn("solver limit", ConvergenceWarning)
        return 1.25

    with pytest.warns(ConvergenceWarning):
        run_optimization(study, objective, 1)
    assert study.best_value == 1.25
    assert study.best_trial.user_attrs["convergence_warnings"] == [{"fold": 1, "message": "solver limit"}]
