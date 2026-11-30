import numpy as np
import pytest

from pharmalab.ml.cross_validation import build_cv_folds, validate_cv_folds


def test_group_folds_are_exhaustive_disjoint_and_repeatable():
    rows = np.arange(30, 42)
    groups = np.repeat([3, 8, 2, 7], [5, 1, 2, 4])
    folds = build_cv_folds(rows, groups)
    repeated = build_cv_folds(rows, groups)
    assert len(folds) == 3
    for (a, b), (a2, b2) in zip(folds, repeated, strict=True):
        assert not set(groups[a]) & set(groups[b])
        np.testing.assert_array_equal(a, a2)
        np.testing.assert_array_equal(b, b2)
    np.testing.assert_array_equal(np.sort(np.concatenate([b for _, b in folds])), np.arange(12))


@pytest.mark.parametrize("folds", [
    [([1], [0, 2]), ([0], [1, 2])],
    [([0], [1, 2]), ([0], [1, 2])],
    [([1, 0], [1]), ([1], [0, 2])],
    [([1], [-1, 2]), ([0], [1, 2])],
])
def test_invalid_fold_layout(folds):
    with pytest.raises(ValueError):
        validate_cv_folds(folds, np.arange(3), np.array([0, 0, 1]))


def test_duplicate_ids_rejected():
    with pytest.raises(ValueError):
        build_cv_folds(np.zeros(4, dtype=int), np.arange(4))
