import joblib
import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from pharmalab.ml.models.tanimoto_knn import TanimotoKNNRegressor


def fingerprints(*rows):
    bits = np.zeros((len(rows), 2048), dtype=np.uint8)
    for i, active in enumerate(rows):
        bits[i, list(active)] = 1
    return bits


def test_tanimoto_weighted_top_k():
    bits = fingerprints([0, 1], [1], [7, 8])
    estimator = TanimotoKNNRegressor(2, 2)
    assert estimator.fit(bits, [2, 12, 9]) is estimator
    np.testing.assert_allclose(estimator.predict(bits[:1]), [(2 + 12 * .25) / 1.25])


def test_tanimoto_stable_input_order_resolves_ties():
    x = fingerprints([20], [20], [20])
    result = TanimotoKNNRegressor(2).fit(x, [1, 9, 17]).predict(x[:1])
    np.testing.assert_array_equal(result, [5])


def test_zero_power_includes_zero_similarity_selected_neighbors():
    x = fingerprints([1], [2], [3])
    estimator = TanimotoKNNRegressor(2, 0).fit(x, [1, 9, 2])
    np.testing.assert_array_equal(estimator.predict(x[:1]), [5])


@pytest.mark.parametrize("power", [0., 2.])
def test_tanimoto_zero_similarity_uses_train_median(power):
    x = fingerprints([1], [2], [5])
    model = TanimotoKNNRegressor(1, power).fit(x, [1, 800, -7])
    np.testing.assert_array_equal(model.predict(fingerprints([0])), [1])


def test_zero_vectors_and_dense_fingerprints():
    x = fingerprints([], range(2010), range(1100))
    model = TanimotoKNNRegressor(1).fit(x, [2, 1, 0])
    np.testing.assert_array_equal(model.predict(x), [2, 1, 0])


def test_clone_serialization_and_untrained_error(tmp_path):
    model = TanimotoKNNRegressor(1, 2)
    with pytest.raises(NotFittedError):
        model.predict(fingerprints([2]))
    x = fingerprints([1, 4], [2, 5])
    model.fit(x, [0., 3.])
    assert clone(model).get_params() == model.get_params()
    path = tmp_path / "tanimoto.joblib"
    joblib.dump(model, path)
    np.testing.assert_array_equal(joblib.load(path).predict(x), model.predict(x))


@pytest.mark.parametrize(("k", "power"), [(0, 1), (2, 1), (True, 1), (1, -1), (1, np.inf)])
def test_invalid_hyperparameters(k, power):
    with pytest.raises(ValueError):
        TanimotoKNNRegressor(k, power).fit(fingerprints([2]), [0])


@pytest.mark.parametrize("x", [np.zeros((1, 3)), np.full((1, 2048), -1)])
def test_nonbinary_or_wrong_width_rejected(x):
    with pytest.raises(ValueError):
        TanimotoKNNRegressor(1).fit(x, [0])
