import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from pharmalab import split_report
from pharmalab.features import extract_features
from pharmalab.fingerprints import extract_fingerprint
from pharmalab.split_audit import (
    calculate_nearest_neighbor_similarity,
    calculate_scaffold_overlap,
    generate_split_report,
    validate_split,
)


@pytest.fixture
def metadata():
    rows = [
        (37, "c1ccccc1", "c1ccccc1", 21), (21, "Cc1ccccc1", "c1ccccc1", 21),
        (48, "CCC", "", 48), (82, "c1ccncc1", "c1ccncc1", 82), (41, "CCO", "", 41),
        (9, "C1CCCCC1", "C1CCCCC1", 9), (74, "CS", "", 74),
    ]
    data = pd.DataFrame(rows, columns=["row_id", "canonical_smiles", "murcko_scaffold", "structural_group_id"])
    data["parent_group_id"] = data["row_id"]
    data["grouping_parent"] = data["canonical_smiles"]
    data["parent_scaffold"] = data["murcko_scaffold"]
    data["is_acyclic"] = data["parent_is_acyclic"] = data["murcko_scaffold"].eq("")
    data["generic_scaffold"] = np.where(data["is_acyclic"], "", "C1CCCCC1")
    return data


@pytest.fixture
def assignments(metadata):
    return metadata[["row_id"]].assign(split=["train", "train", "train", "validation", "validation", "test", "test"])


def test_reports_every_partition_pair_and_ignores_empty_scaffolds(metadata, assignments):
    audit = generate_split_report(assignments, metadata)
    assert {(p["left"], p["right"]) for p in audit["pairs"]} == {
        ("train", "validation"), ("train", "test"), ("validation", "test"),
    }
    assert audit["generic_scaffold_overlap"] == 3
    assert all(audit[k] == 0 for k in ("scaffold_overlap", "row_overlap", "parent_overlap",
                                        "parent_scaffold_overlap", "structural_group_overlap", "acyclic_pair_overlap"))
    assert validate_split(assignments, metadata) is None


def test_csv_empty_scaffold_cells_do_not_count_as_shared(metadata, assignments):
    data = metadata.replace("", np.nan)
    assert generate_split_report(assignments, data)["scaffold_overlap"] == 0
    overlap = calculate_scaffold_overlap(data.iloc[:3], data.iloc[3:5])
    assert overlap == {"scaffold_overlap": 0, "parent_scaffold_overlap": 0, "generic_scaffold_overlap": 1}


@pytest.mark.parametrize("edit", [
    lambda a: a.iloc[:-1],
    lambda a: pd.concat([a, a.iloc[:1]]),
    lambda a: a.assign(split=a["split"].replace("test", "training")),
    lambda a: a.assign(split=a["split"].replace("test", "train")),
    lambda a: a.assign(murcko_scaffold="stale"),
])
def test_mismatched_or_incomplete_assignments_fail(edit, assignments, metadata):
    with pytest.raises(ValueError):
        validate_split(edit(assignments), metadata)


def test_random_protocol_accepts_and_measures_scaffold_overlap(metadata, assignments):
    assignments.loc[assignments["row_id"].eq(21), "split"] = "test"
    audit = generate_split_report(assignments, metadata, method="parent_grouped_random")
    assert audit["scaffold_overlap"] == audit["structural_group_overlap"] == 1
    assert validate_split(assignments, metadata, method="parent_grouped_random") is None
    with pytest.raises(ValueError, match="scaffold_overlap"):
        validate_split(assignments, metadata)


def test_both_protocols_reject_shared_parent_with_distinct_group_ids(metadata, assignments):
    metadata.loc[metadata["row_id"].eq(9), "grouping_parent"] = "c1ccccc1"
    for method in ("parent_grouped_random", "hybrid_scaffold"):
        with pytest.raises(ValueError, match="parent_overlap"):
            validate_split(assignments, metadata, method=method)


def test_detects_acyclic_crossing_even_with_separate_ids(metadata, assignments):
    metadata.loc[metadata["row_id"].eq(41), "grouping_parent"] = "C" * 10
    metadata.loc[metadata["row_id"].eq(74), "grouping_parent"] = "C" * 11
    audit = generate_split_report(assignments, metadata, threshold=1.0)
    assert audit["acyclic_pair_overlap"] == 1
    assert audit["pairs"][2]["acyclic_pair_overlap"] == 1
    with pytest.raises(ValueError, match="acyclic_pair_overlap"):
        validate_split(assignments, metadata, threshold=1.0)


@pytest.fixture
def singleton(metadata):
    data = metadata.copy()
    data["ID"] = data["row_id"].astype(str)
    data["parent_status"] = "completed"
    data["parent_tautomer_count"] = pd.array([1] * len(data), dtype="Int64")
    data["parent_top_tautomer_invalid"] = pd.array([False] * len(data), dtype="boolean")
    mask = data["row_id"].eq(9)
    smiles = "C1CCCCCCCC1"
    for column in ("canonical_smiles", "murcko_scaffold", "generic_scaffold"):
        data.loc[mask, column] = smiles
    data.loc[mask, ["grouping_parent", "parent_scaffold"]] = ""
    data.loc[mask, ["parent_tautomer_count", "parent_top_tautomer_invalid"]] = pd.NA
    data.loc[mask, "parent_status"] = "unresolved_singleton"
    policy = {"split_version": "1.1", "singleton_exceptions": [
        {"row_id": 9, "id": "9", "canonical_smiles_sha256": hashlib.sha256(smiles.encode()).hexdigest()},
    ]}
    return data, policy


def test_unknown_parent_excluded_from_acyclic_and_parent_counts(singleton, assignments, tmp_path):
    data, policy = singleton
    for method in ("hybrid_scaffold", "parent_grouped_random"):
        validate_split(assignments, data, method, config=policy)
    report = generate_split_report(assignments, data, config=policy)
    assert report["pairs"][1]["right_completed_parent_rows"] == 1
    assert report["parent_overlap"] == report["acyclic_pair_overlap"] == 0
    clean, proof = split_report.check_parent_metadata(data, policy)
    groups = split_report._group_report(tmp_path, clean)
    assert len(proof) == 1 and proof[0]["compared_rows"] == 6
    assert groups["unique_parents"] == groups["completed_parent_rows"] == 6
    assert groups["unresolved_parent_rows"] == 1
    assert groups["acyclic_parent_fraction_of_completed"] == 3 / 6


@pytest.mark.parametrize(("row_id", "column", "value"), [
    (9, "parent_is_acyclic", True), (9, "grouping_parent", "C1CCCCC1"), (9, "parent_scaffold", "C1CCCCC1"),
    (9, "parent_group_id", 21), (9, "structural_group_id", 21), (74, "parent_group_id", 9),
    (74, "structural_group_id", 9), (9, "ID", "wrong"), (9, "parent_status", "completed"),
    (21, "parent_status", "unresolved_singleton"), (9, "parent_top_tautomer_invalid", False),
])
def test_untrusted_marker_or_nonsingleton_fails_both_audits(singleton, assignments, row_id, column, value):
    data, policy = singleton
    data.loc[data["row_id"].eq(row_id), column] = value
    for method in ("hybrid_scaffold", "parent_grouped_random"):
        with pytest.raises(ValueError):
            validate_split(assignments, data, method, config=policy)


def test_nearest_neighbors_preserve_order_and_maximize_tanimoto():
    scores = calculate_nearest_neighbor_similarity([[0, 0, 1], [1, 1, 0], [1, 0, 0]], [[1, 1, 0], [0, 1, 1]])
    np.testing.assert_array_equal(scores, [0.5, 1.0, 0.5])
    assert calculate_nearest_neighbor_similarity([], [[1, 0]]).shape == (0,)


@pytest.mark.parametrize(("queries", "reference"), [([[1]], []), ([[0, 1]], [[0]]), ([[1, 2]], [[1, 0]])])
def test_invalid_neighbor_inputs(queries, reference):
    with pytest.raises(ValueError):
        calculate_nearest_neighbor_similarity(queries, reference)


def test_published_report_aligns_features_and_keeps_primary_test_labels_out(tmp_path, metadata, assignments, monkeypatch):
    reference = assignments.copy()
    reference.loc[reference["row_id"].eq(9), "split"] = "train"
    reference.loc[reference["row_id"].eq(21), "split"] = "test"
    ordered = metadata.sort_values("row_id")
    arrays = {
        "row_ids": ordered["row_id"].to_numpy(np.int64),
        "X_descriptors": np.stack(ordered["canonical_smiles"].map(extract_features)),
        "X_morgan": np.stack(ordered["canonical_smiles"].map(extract_fingerprint)),
        "y": np.array([np.nan if row in (9, 74) else row / 10 for row in ordered["row_id"]]),
    }
    render = split_report._figures

    def check_figures(directory, partitions, neighbors, targets):
        assert len(targets) == 9 and targets["Solubility"].notna().all()
        render(directory, partitions, neighbors, targets)

    monkeypatch.setattr(split_report, "_figures", check_figures)
    result = split_report.write_split_report(tmp_path, {
        "hybrid_scaffold": assignments, "parent_grouped_random": reference,
    }, metadata, arrays)
    assert result["hybrid_scaffold"]["scaffold_overlap"] == 0
    assert result["parent_grouped_random"]["scaffold_overlap"] == 1
    details = json.loads((tmp_path / "group_statistics.json").read_text())
    assert details["largest_group"] == 2 and details["acyclic_molecules"] == 3
    assert details["largest_group_details"]["most_frequent_scaffold"] == "c1ccccc1"
    assert len(list(tmp_path.iterdir())) == 13
    assert json.loads((tmp_path / "singleton_evidence.json").read_text()) == []
    stats = pd.read_csv(tmp_path / "split_statistics.csv").set_index(["method", "split"])
    row = stats.loc[("hybrid_scaffold", "test")]
    assert row["nn_train_validation_mean"] >= row["nn_train_mean"]
    assert np.isclose(row["MolWt_mean"], arrays["X_descriptors"][np.isin(arrays["row_ids"], [9, 74]), 0].mean())
    neighbors = pd.read_csv(tmp_path / "nearest_neighbor_similarity.csv")
    values = neighbors.query('method == "hybrid_scaffold" and reference == "train" and row_id == 9')
    bits = arrays["X_morgan"][arrays["row_ids"] == 9]
    train = arrays["X_morgan"][np.isin(arrays["row_ids"], [37, 21, 48])]
    expected = ((bits & train).sum(axis=1) / (bits | train).sum(axis=1)).max()
    assert values["max_similarity"].item() == pytest.approx(expected)
