from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from pharmalab.optimization.explainability import (
    calculate_permutation_importance, check_additivity, explanation_rows, group_permutation_importance,
)


def test_permutation_measures_mae_increase_and_handles_selected_columns():
    X = np.random.default_rng(222).normal(size=(900, 3))
    y = X[:, 1] + 2 * X[:, 2]
    model = LinearRegression().fit(X, y)
    table = calculate_permutation_importance(model, X, y, ["a", "b", "c"], 4, columns=[0, 2]).set_index("feature")
    assert table.loc["a", "importance_mean"] < 1e-9
    assert table.loc["c", "importance_mean"] > 1.7
    assert table.loc["c", "baseline_mae"] < 1e-9


def test_group_permutation_uses_one_row_order():
    class Predictor:
        def predict(self, X):
            return X[:, 0] - X[:, 1]
    values = np.tile(np.arange(17)[:, None], (1, 2))
    result = group_permutation_importance(Predictor(), values, np.zeros(17), {"together": [0, 1]}, seed=3)
    assert result.importance_mean.item() == 0


def test_additivity_checked_in_original_units():
    exp = SimpleNamespace(base_values=np.array([1.]), values=np.array([[.2, .3]]))
    assert check_additivity(np.array([1.5]), exp).item() < 1e-12
    with pytest.raises(ValueError):
        check_additivity(np.array([1.502]), exp)


def test_local_explanations_include_largest_errors_across_validation():
    y = np.zeros(998)
    predicted = np.arange(998)
    all_rows, global_rows, random_rows, worst = explanation_rows(y, predicted, 200, 42)
    assert len(all_rows) <= 200 and len(set(global_rows)) == 190
    assert set(worst) == set(range(988, 998))
    assert not set(random_rows) & set(worst)
    assert set(global_rows) | set(random_rows) | set(worst) == set(all_rows)


def test_interventional_tree_shap_matches_real_model_predictions():
    import shap
    from sklearn.ensemble import ExtraTreesRegressor

    X = np.random.default_rng(1).uniform(0., 1., (64, 3))
    model = ExtraTreesRegressor(n_estimators=4, max_depth=3, random_state=5).fit(X[:48], X[:48, 0] - X[:48, 1])
    explain = shap.TreeExplainer(model, data=X[:16], feature_perturbation="interventional", model_output="raw")
    values = explain(X[48:])
    assert check_additivity(model.predict(X[48:]), values).max() < 1e-6
