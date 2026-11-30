import numpy as np
import pytest

from pharmalab.optimization.learning_curves import nested_group_subsets


def test_nested_subsets_contain_whole_groups_only():
    groups = np.repeat(["a", "b", "c", "d", "e", "f"], [1, 2, 8, 3, 4, 2])
    train = np.flatnonzero(groups != "d")
    parts = nested_group_subsets(groups, train, [.2, .4, .6, .8, 1.])
    np.testing.assert_array_equal(parts[-1], train)
    for prev, part in zip(parts[:-1], parts[1:]):
        assert set(prev) < set(part)
    for part in parts:
        assert len(part) >= 1 and not set(part) - set(train)
        assert set(part) == set(train[np.isin(groups[train], groups[part])])


def test_seed_is_independent_of_input_order():
    ids = np.arange(46)
    args = [np.arange(46) // 4, ids, [.25, .5, 1.]]
    for a, b in zip(nested_group_subsets(*args, seed=12), nested_group_subsets(args[0], ids[::-1], args[2], seed=12)):
        np.testing.assert_equal(a, b)


@pytest.mark.parametrize("fractions", [[.4, .3], [0, .5], [.5, 1.1], [np.nan]])
def test_invalid_fractions_raise(fractions):
    with pytest.raises(ValueError):
        nested_group_subsets(["a", "b"], [0, 1], fractions)


def test_large_group_does_not_collapse_adjacent_fractions():
    groups = np.repeat(["a", "b", "c", "d", "e", "f"], [100, 1, 1, 1, 1, 1])
    for seed in range(6):
        parts = nested_group_subsets(groups, np.arange(len(groups)), [.2, .4, .6, .8, 1.], seed)
        for left, right in zip(parts, parts[1:]):
            assert set(groups[left]) < set(groups[right])
        assert len(parts[-1]) == len(groups)


def test_insufficient_groups_for_strict_nesting_raises():
    with pytest.raises(ValueError, match="структурная группа"):
        nested_group_subsets(["a", "a", "b", "b"], [0, 1, 2, 3], [.2, .6, 1.])
