import hashlib
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from pharmalab.split import SPLIT_NAMES, grouped_random_split, scaffold_split


@pytest.fixture
def groups():
    rows = np.arange(400, dtype=np.int64)
    return pd.DataFrame({
        "row_id": 4 * rows + 1,
        "canonical_smiles": [f"molecule-{i}" for i in rows],
        "structural_group_id": rows // 8,
        "parent_group_id": rows // 2,
        "murcko_scaffold": (rows // 8).astype(str),
        "Solubility": np.sin(rows),
    })


@pytest.mark.parametrize("allocate", [scaffold_split, grouped_random_split])
def test_assignment_covers_rows_in_ratio_without_overlaps(groups, allocate):
    result = allocate(groups)
    np.testing.assert_array_equal(result["row_id"], groups["row_id"])
    assert result["split"].value_counts().to_dict() == {"train": 320, "validation": 40, "test": 40}
    selected = [result[result["split"] == part] for part in SPLIT_NAMES]
    for left, right in combinations(selected, 2):
        assert set(left["row_id"]).isdisjoint(right["row_id"])
        assert set(left["canonical_smiles"]).isdisjoint(right["canonical_smiles"])
        assert set(left["parent_group_id"]).isdisjoint(right["parent_group_id"])
        if allocate is scaffold_split:
            assert set(left["structural_group_id"]).isdisjoint(right["structural_group_id"])


@pytest.mark.parametrize("allocate", [scaffold_split, grouped_random_split])
def test_assignment_is_seeded_order_invariant_and_label_independent(groups, allocate):
    expected = allocate(groups, seed=31)
    other = groups.sample(frac=1, random_state=731).copy()
    other["Solubility"] = np.arange(len(other), dtype=float)
    pd.testing.assert_frame_equal(allocate(other, seed=31), expected)
    pd.testing.assert_frame_equal(allocate(groups.drop(columns="Solubility"), seed=31), expected)
    assert not expected.equals(allocate(groups, seed=32))


def test_reference_assignment_uses_only_parent_groups(groups):
    result = grouped_random_split(groups.assign(structural_group_id=1))
    assert result.groupby("parent_group_id")["split"].nunique().max() == 1
    assert result.groupby("structural_group_id")["split"].nunique().iloc[0] == 3


def test_greedy_allocation_reserves_groups_for_empty_splits():
    rows = pd.DataFrame({"row_id": [4, 7, 9, 10], "structural_group_id": [1, 1, 2, 3]})
    result = scaffold_split(rows, max_ratio_deviation=0.4)
    assert set(result.loc[result["structural_group_id"] == 1, "split"]) == {"train"}
    assert result["split"].value_counts().to_dict() == {"train": 2, "validation": 1, "test": 1}


def test_fixed_tie_order_is_train_validation_test():
    rows = pd.DataFrame({"row_id": [0, 1, 2], "structural_group_id": [0, 1, 2]})
    ordered = sorted(rows["row_id"], key=lambda key: hashlib.sha256(f"42:{key}".encode("ascii")).digest())
    result = scaffold_split(rows, 1/3, 1/3, 1/3)
    assert result.set_index("row_id").loc[ordered, "split"].tolist() == list(SPLIT_NAMES)


@pytest.mark.parametrize("allocate", [scaffold_split, grouped_random_split])
def test_fewer_than_three_groups_is_an_error(groups, allocate):
    with pytest.raises(ValueError, match="три группы"):
        allocate(groups.iloc[:4])


def test_out_of_tolerance_group_sizes_do_not_silently_split_groups(groups):
    groups["structural_group_id"] = [0] * 360 + [1] * 20 + [2] * 20
    with pytest.raises(ValueError, match="крупнейшей группы — 360"):
        scaffold_split(groups)


@pytest.mark.parametrize("params", [
    {"train_ratio": 0.9}, {"train_ratio": True}, {"validation_ratio": np.nan}, {"test_ratio": 0.},
    {"seed": -1}, {"seed": True}, {"max_ratio_deviation": -0.01},
])
def test_invalid_parameters(groups, params):
    with pytest.raises(ValueError):
        scaffold_split(groups, **params)


def test_duplicate_rows_and_missing_group_ids_are_errors(groups):
    with pytest.raises(ValueError, match="row_id"):
        grouped_random_split(pd.concat([groups, groups.iloc[:1]]))
    with pytest.raises(ValueError, match="parent_group_id"):
        grouped_random_split(groups.assign(parent_group_id=pd.NA))
