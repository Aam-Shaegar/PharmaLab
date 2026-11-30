import numpy as np

from pharmalab.features import FEATURE_NAMES
from pharmalab.optimization.ablation import DESCRIPTOR_GROUPS, ablation_mask, build_ablation_configs
from pharmalab.optimization.feature_selection import FEATURES
from pharmalab.optimization.research import scale_selected


def test_groups_partition_17_descriptors():
    names = [n for group in DESCRIPTOR_GROUPS.values() for n in group]
    assert len(names) == 17 and set(names) == set(FEATURE_NAMES)


def test_static_dimensions_and_input_names():
    configs = build_ablation_configs()
    assert len(configs) == 10
    for case, width in zip(configs[:8], (17, 2048, 2065, 2060, 2064, 2061, 2064, 2059), strict=True):
        n = len(FEATURES[case["feature_set"]])
        mask, names, removed = ablation_mask(np.zeros((3, n)), case)
        assert len(names) == mask.sum() == width
        assert set(removed) == set(case.get("exclude", ()))


def test_scaling_after_selection_preserves_bits():
    X = np.array([[10., 0, 1], [20., 1, 1]])
    names = ["MolLogP", "morgan_1", "morgan_67"]
    train, held = scale_selected(X, np.array([[30., 1, 0]]), names)
    np.testing.assert_array_equal(train, [[-1., 0, 1], [1., 1, 1]])
    np.testing.assert_array_equal(held, [[3., 1, 0]])
    assert held.dtype == np.float32
