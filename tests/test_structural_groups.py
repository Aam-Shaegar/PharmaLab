import hashlib

import pandas as pd
import pytest
from rdkit import DataStructs

from pharmalab.structural_groups import (
    ScaffoldMetadataError, build_scaffold_metadata, build_structural_groups,
    cluster_acyclic_molecules, group_scaffold_metadata, grouping_fingerprint,
)


_CONFIG = {"acyclic_similarity_threshold": 0.8}


def structures(smiles, ids):
    return pd.DataFrame({"canonical_smiles": smiles, "row_id": ids})


def test_benzene_substituents_share_the_smallest_group_id():
    rows = structures(["Cc1ccccc1", "Oc1ccccc1", "c1ccccc1"], [23, 41, 7])
    groups = build_structural_groups(rows, _CONFIG)
    assert groups["structural_group_id"].tolist() == [7, 7, 7]
    assert groups["parent_group_id"].tolist() == [7, 23, 41]


def test_generic_only_and_empty_scaffolds_keep_distinct_groups():
    rows = structures(["C", "CCO", "c1ccccc1", "n1ccccc1"], [10, 20, 30, 40])
    groups = build_structural_groups(rows, _CONFIG)
    assert groups["structural_group_id"].tolist() == [10, 20, 30, 40]


def test_parent_and_raw_scaffolds_link_across_components():
    rows = structures(["c1ccccc1.c1ncccc1", "c1ccncc1", "Oc1ccncc1", "c1ccccc1"], [20, 10, 8, 5])
    groups = build_structural_groups(rows, _CONFIG).set_index("row_id")
    parent = groups.at[20, "grouping_parent"]
    representative = 10 if parent == "c1ccncc1" else 5
    assert groups.at[20, "structural_group_id"] == groups.at[representative, "structural_group_id"]
    assert groups.at[10, "structural_group_id"] == groups.at[8, "structural_group_id"]


def test_parent_scaffold_links_distinct_parents_and_distinct_source_scaffolds():
    rows = structures(["Cc1ccccc1.c1ccncc1", "Oc1ccccc1"], [19, 7])
    groups = build_structural_groups(rows, _CONFIG)
    assert groups["grouping_parent"].nunique() == groups["murcko_scaffold"].nunique() == 2
    assert groups["parent_scaffold"].tolist() == ["c1ccccc1", "c1ccccc1"]
    assert groups["structural_group_id"].tolist() == [7, 7]


def test_source_order_and_target_values_do_not_affect_group_ids():
    rows = structures(["CC(=O)O", "CC(=O)[O-].[Na+]", "C1CCCCC1", "CCC"], [91, 7, 30, 22])
    first = build_structural_groups(rows.assign(Solubility=[1, 2, 3, 4]), _CONFIG)
    second = build_structural_groups(rows.iloc[::-1].assign(Solubility=999), _CONFIG)
    pd.testing.assert_frame_equal(first, second)
    assert first["parent_group_id"].tolist() == [7, 22, 30, 7]


def test_acyclic_similarity_includes_the_exact_threshold():
    parents = ["CCCCC(C)C", "CCCCCC(C)C"]
    fp = [grouping_fingerprint(s) for s in parents]
    boundary = DataStructs.TanimotoSimilarity(*fp)
    assert boundary == 0.8
    rows = structures(parents, [70, 3]).assign(grouping_parent=parents, parent_is_acyclic=True)
    assert cluster_acyclic_molecules(rows, boundary) == [[3, 70]]
    assert cluster_acyclic_molecules(rows, boundary + 1e-8) == [[3], [70]]


def test_similarity_chain_is_a_single_component():
    parents = ["CCC", "CCCC", "CCCCC"]
    a, b, c = [grouping_fingerprint(s) for s in parents]
    threshold = min(DataStructs.TanimotoSimilarity(a, b), DataStructs.TanimotoSimilarity(b, c))
    assert DataStructs.TanimotoSimilarity(a, c) < threshold
    rows = structures(parents, [22, 3, 8]).assign(grouping_parent=parents, parent_is_acyclic=True)
    assert cluster_acyclic_molecules(rows, threshold) == [[3, 8, 22]]


def test_structure_error_has_the_source_identifier():
    with pytest.raises(ScaffoldMetadataError) as error:
        build_scaffold_metadata(structures(["C1CC"], [15]))
    assert error.value.row_id == 15 and error.value.smiles == "C1CC"


@pytest.mark.parametrize("threshold", [-0.01, 1.01, float("nan"), True])
def test_invalid_threshold_raises_value_error(threshold):
    with pytest.raises(ValueError):
        cluster_acyclic_molecules(pd.DataFrame(), threshold)


@pytest.mark.parametrize("change", [
    {"group_by_parent": False}, {"similarity_fingerprint_include_chirality": True},
    {"similarity_fingerprint_radius": 3}, {"canonicalize_parent_tautomers": False},
])
def test_incompatible_grouping_policy_is_rejected(change):
    with pytest.raises(ValueError):
        build_structural_groups(structures(["C"], [2]), {**_CONFIG, **change})


def exception_policy(smiles):
    digest = hashlib.sha256(smiles.encode()).hexdigest()
    return {**_CONFIG, "split_version": "1.1",
            "singleton_exceptions": [{"row_id": 10, "id": "example", "canonical_smiles_sha256": digest}]}


def test_registered_cyclic_singleton_retains_unknown_parent(tmp_path):
    source = structures(["Cc1ccccc1", "CCC"], [10, 73]).assign(ID=["example", "other"])
    config = exception_policy(source.loc[0, "canonical_smiles"])
    groups = build_structural_groups(source, config)
    special = groups.iloc[0]
    assert special["parent_status"] == "unresolved_singleton"
    assert special["structural_group_id"] == special["parent_group_id"] == 10
    assert special["grouping_parent"] == special["parent_scaffold"] == ""
    assert pd.isna(special["parent_tautomer_count"]) and pd.isna(special["parent_top_tautomer_invalid"])
    assert groups.iloc[1]["parent_status"] == "completed"
    proof = groups.attrs["singleton_evidence"][0]
    assert proof["parent_graph_atoms"] == 7 and proof["parent_core_atoms"] == 6
    assert proof["compared_rows"] == 1
    assert proof["source_scaffold_matches"] == proof["parent_graph_matches"] == proof["parent_core_matches"] == 0
    path = tmp_path / "metadata.csv"
    groups.to_csv(path, index=False)
    loaded = group_scaffold_metadata(pd.read_csv(path, keep_default_na=False), config)
    pd.testing.assert_frame_equal(groups, loaded)
    assert loaded.attrs == groups.attrs


@pytest.mark.parametrize(("other", "expected"), [
    ("CCCCCCCCCC.c1ccccc1", "исходный каркас 1, родительский граф 0, циклическое ядро 0"),
    ("NC1CCCCC1", "исходный каркас 0, родительский граф 1, циклическое ядро 1"),
    ("CCC1CCCCC1", "исходный каркас 0, родительский граф 0, циклическое ядро 1"),
])
def test_singleton_proof_rejects_each_possible_link(other, expected):
    source = structures(["Cc1ccccc1", other], [10, 73]).assign(ID=["example", "other"])
    config = exception_policy(source.loc[0, "canonical_smiles"])
    with pytest.raises(ValueError, match=expected):
        build_structural_groups(source, config)


@pytest.mark.parametrize("source", [
    structures(["Cc1ccccc1"], [11]).assign(ID="example"),
    structures(["Cc1ccccc1"], [10]).assign(ID="wrong"),
    structures(["Oc1ccccc1"], [10]).assign(ID="example"),
])
def test_registered_identity_must_match_source_before_processing(source):
    with pytest.raises(ValueError):
        build_scaffold_metadata(source, exception_policy("Cc1ccccc1"))
