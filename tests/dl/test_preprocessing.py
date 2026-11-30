import joblib
import numpy as np
import pytest

from pharmalab.dl.preprocessing import fit_preprocessor, transform_features


@pytest.mark.parametrize("feature_set", ["descriptors", "combined", "morgan"])
def test_preprocessor_fit_is_local_and_roundtrips(tmp_path, feature_set):
    rng = np.random.default_rng(42)
    values = rng.normal(size=(35, 17))
    values[:, 0] = 3
    values[30:, 1] += 10000
    bits = rng.integers(0, 2, size=(35, 2048), dtype=np.uint8)
    x = {"descriptors": values, "combined": np.column_stack([values, bits]), "morgan": bits}[feature_set]
    before = x.copy()
    transform = fit_preprocessor(x[:30], feature_set)
    joblib.dump(transform, tmp_path / "scale.joblib")
    out = transform_features(x, joblib.load(tmp_path / "scale.joblib"))
    assert out.dtype == np.float32 and out.flags.c_contiguous
    np.testing.assert_array_equal(x, before)
    if feature_set != "morgan":
        np.testing.assert_allclose(out[:30, 1:17].mean(axis=0, dtype=np.float64), 0, atol=1e-5)
        np.testing.assert_allclose(out[:30, 1:17].std(axis=0, dtype=np.float64), 1, atol=1e-5)
        assert np.all(out[:, 0] == 0) and np.all(out[30:, 1] > 100)
    if feature_set != "descriptors":
        np.testing.assert_array_equal(out[:, -2048:], bits)


@pytest.mark.parametrize("field,x", [("descriptors", np.ones((3, 16))), ("morgan", np.full((3, 2048), 2)),
                                     ("combined", np.full((1, 2065), np.inf)), ("missing", np.ones((1, 10)))])
def test_invalid_feature_matrix(field, x):
    with pytest.raises(ValueError):
        fit_preprocessor(x, field)


def test_missing_descriptor_scaler_rejected():
    from pharmalab.dl.preprocessing import FeaturePreprocessor

    with pytest.raises(ValueError):
        FeaturePreprocessor("descriptors", None)
