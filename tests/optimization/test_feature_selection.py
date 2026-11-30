import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from pharmalab.optimization.feature_selection import FEATURES, MolecularFeatureSelector


def test_f0_preserves_all_bits_including_zero():
    a = np.zeros((5, 2048), dtype=np.uint8)
    s = MolecularFeatureSelector("morgan", remove_constant=False).fit(a)
    assert s.get_support().all()
    assert np.array_equal(a, s.transform(a))


def test_f1_detects_constant_columns_in_fit_only():
    X = np.zeros((4, 17))
    X[:, 0] = [1, 2, 3, 4]
    selector = MolecularFeatureSelector("descriptors").fit(X)
    altered = np.ones((4, 17))
    altered[:, 3] = [6, 5, 4, 3]
    assert selector.transform(altered).shape == (4, 1)
    assert selector.selected_feature_names_.tolist() == ["MolWt"]
    assert selector.removed_features_["MolLogP"] == "constant"


def test_spearman_detects_nonlinear_and_inverse_dependence_in_contract_order():
    x = np.random.default_rng(12).uniform(size=(45, 17))
    x[:, 1], x[:, 2] = x[:, 0] ** 3, -x[:, 0]
    s = MolecularFeatureSelector("descriptors", correlation_threshold=.95).fit(x)
    assert s.get_support()[:3].tolist() == [True, False, False]
    assert s.removed_features_["MolMR"] == "correlated_with_MolWt"


def test_selected_bits_are_counted_only_on_fit_rows():
    X = np.zeros((10, 2048), dtype=np.uint8)
    X[:5, 0] = 1
    X[:4, 1] = 1
    X[5:, 2] = 1
    s = MolecularFeatureSelector("morgan", min_fingerprint_occurrences=5).fit(X)
    assert s.get_support()[:3].tolist() == [True, False, True]
    assert s.removed_features_["morgan_1"] == "rare_fingerprint_bit"


def test_correlated_bits_are_preserved_and_mask_is_defensive():
    X = np.zeros((8, 2048), dtype=np.uint8)
    X[:4, :2] = 1
    s = MolecularFeatureSelector("morgan", correlation_threshold=.5).fit(X)
    s.get_support()[:] = False
    assert s.get_support().sum() == 2


def test_feature_frame_schema_order_checked_when_transforming():
    X = pd.DataFrame(np.eye(17), columns=FEATURES["descriptors"])
    s = MolecularFeatureSelector("descriptors").fit(X)
    with pytest.raises(ValueError):
        s.transform(X.iloc[:, ::-1])
    assert clone(s).get_params() == s.get_params()


def test_unfitted_input_is_rejected():
    with pytest.raises(NotFittedError):
        MolecularFeatureSelector("combined").transform(np.zeros((2, 2065)))
