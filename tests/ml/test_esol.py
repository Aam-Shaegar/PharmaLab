import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from pharmalab.ml.models.esol import (
    ESOL_FEATURE_NAMES, ESOLFixedRegressor, build_esol_archive, extract_esol_features, predict_esol_fixed,
)


@pytest.mark.parametrize(("smiles", "proportion"), [
    ("CCO", 0), ("c1ccccc1", 1), ("Oc1ccccc1", 6 / 7), ("[H][H]", 0),
])
def test_esol_feature_contract(smiles, proportion):
    features = extract_esol_features(smiles)
    assert ESOL_FEATURE_NAMES == ("MolLogP", "MolWt", "NumRotatableBonds", "AromaticProportion")
    assert features.shape == (4,) and features.dtype == np.float64 and np.isfinite(features).all()
    assert features[-1] == pytest.approx(proportion)


def test_esol_fixed_published_equation_and_fit_independence():
    x = np.array([[2., 100., 2., .5], [0., 0., 0., 0.]])
    expected = [0.16 - .63 * 2 - .0062 * 100 + .066 * 2 - .74 * .5, .16]
    np.testing.assert_allclose(predict_esol_fixed(x), expected)
    fixed = ESOLFixedRegressor()
    with pytest.raises(NotFittedError):
        fixed.predict(x)
    for targets in ([1., 9.], [80., 16.]):
        np.testing.assert_allclose(fixed.fit(x, targets).predict(x), expected)


@pytest.mark.parametrize("x", [np.zeros((4, 2)), np.full((1, 4), np.nan), np.array([1., 2., 3., 4.])])
def test_esol_input_validation(x):
    with pytest.raises(ValueError):
        predict_esol_fixed(x)


def test_esol_archive_tracks_hydrogen_and_aligns_sparse_ids(tmp_path):
    clean = pd.DataFrame({"row_id": [15, 2], "canonical_smiles": ["[H][H]", "CCO"]})
    path = tmp_path / "esol_features.npz"
    np.testing.assert_array_equal(build_esol_archive(clean, path), [15])
    with np.load(path, allow_pickle=False) as archive:
        assert set(archive) == {"row_ids", "X_esol"}
        np.testing.assert_array_equal(archive["row_ids"], [2, 15])
        np.testing.assert_allclose(archive["X_esol"], [extract_esol_features("CCO"), extract_esol_features("[H][H]")])
    notes = pd.read_csv(tmp_path / "esol_domain_exceptions.csv")
    assert notes.to_dict("records") == [{"row_id": 15, "reason": "no_heavy_atoms"}]
