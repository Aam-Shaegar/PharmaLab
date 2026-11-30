import numpy as np
import pytest
from sklearn import metrics

from pharmalab.ml.metrics import calculate_metrics, mae, mean_bias, median_absolute_error, r2_score, rmse


def test_reference_errors():
    y = np.array([-3., -2., -1.])
    pred = np.full(3, -2.)
    assert calculate_metrics(y, pred) == pytest.approx({
        "mae": 2 / 3, "rmse": np.sqrt(2 / 3), "r2": 0., "median_absolute_error": 1., "mean_bias": 0.,
    })


@pytest.mark.parametrize("function,reference", [(mae, metrics.mean_absolute_error), (rmse, metrics.root_mean_squared_error),
                                                (r2_score, metrics.r2_score), (median_absolute_error, metrics.median_absolute_error)])
def test_against_sklearn(function, reference):
    rng = np.random.default_rng(42)
    y, pred = rng.normal(size=(2, 43))
    assert function(y, pred) == pytest.approx(reference(y, pred))


@pytest.mark.parametrize("y,pred", [([], []), ([1], [1, 2]), ([[2]], [[2]]), ([np.nan], [2]), ([2], [np.inf])])
def test_invalid_observations(y, pred):
    with pytest.raises(ValueError):
        calculate_metrics(y, pred)


@pytest.mark.parametrize("y", [[1], [3, 3]])
def test_undefined_r2(y):
    assert calculate_metrics(y, np.ones(len(y)))["r2"] is None


def test_bias_sign_and_unsigned_arithmetic():
    y, pred = np.array([3, 1], dtype=np.uint8), np.array([1, 1], dtype=np.uint8)
    assert mean_bias(y, pred) == -1
    assert mean_bias(pred, y) == 1
