import hashlib
import json
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from pharmalab.cleaning import ReasonCode, RecordError, clean_dataset, validate_record, validate_target
from pharmalab.clean_build import build_clean_dataset, prepare_dataset
from pharmalab.features import extract_features
from pharmalab.fingerprints import extract_fingerprint
from pharmalab.schema import DATASET_COLUMNS, PROJECT_ROOT


@pytest.fixture
def policy():
    return json.loads((PROJECT_ROOT / "configs/cleaning.json").read_text(encoding="utf-8"))


def measurements(smiles, targets, **metadata):
    return pd.DataFrame({"SMILES": smiles, "Solubility": targets, **metadata})


@pytest.mark.parametrize("value", [None, pd.NA, float("nan"), np.inf, -np.inf, "", "unknown", True,
                                   False, np.bool_(True), 1 + 2j, np.complex128(1), b"3"])
def test_rejects_invalid_targets(value):
    with pytest.raises(ValueError):
        validate_target(value)


@pytest.mark.parametrize(("value", "expected"), [("-3.42", -3.42), (0, 0.0), (-12.5, -12.5),
                                                  ("2.1", 2.1), (Decimal("1.1"), 1.1)])
def test_accepts_finite_measurements(value, expected):
    result = validate_target(value)
    assert type(result) is float and result == expected


@pytest.mark.parametrize(("smiles", "code"), [
    (None, ReasonCode.MISSING_SMILES), (np.nan, ReasonCode.MISSING_SMILES),
    ("   ", ReasonCode.EMPTY_MOLECULE), ("C1CC", ReasonCode.INVALID_SMILES),
    (42, ReasonCode.INVALID_SMILES), ("*CC", ReasonCode.DUMMY_ATOM),
])
def test_classifies_structure_errors(smiles, code):
    with pytest.raises(RecordError) as error:
        validate_record({"SMILES": smiles, "Solubility": 1})
    assert error.value.code == code


def test_reference_duplicate_and_quarantine_decisions(policy):
    raw = measurements(["CCO", "OCC", "c1ccccc1", "C1=CC=CC=C1", "COC", "C1CC"],
                       [-1, -1, -2.1, -4.3, -0.5, -3], Name=list("abcdef"))
    kept, refused = clean_dataset(raw, policy)
    assert kept["row_id"].tolist() == [0, 4]
    assert kept["Solubility"].tolist() == [-1, -0.5]
    assert kept["canonical_smiles"].is_unique
    assert refused["row_id"].tolist() == [1, 2, 3, 5]
    assert refused["Name"].tolist() == ["b", "c", "d", "f"]
    assert refused["status"].tolist() == ["EXCLUDED", "QUARANTINED", "QUARANTINED", "EXCLUDED"]
    assert refused["reason_code"].tolist() == ["DUPLICATE_STRUCTURE", "CONFLICTING_TARGETS",
                                               "CONFLICTING_TARGETS", "INVALID_SMILES"]
    assert refused["representative_row_id"].iloc[0] == 0
    assert refused["representative_row_id"].iloc[1:].isna().all()
    assert set(kept["row_id"]).isdisjoint(refused["row_id"])
    assert len(kept) + len(refused) == len(raw)


def test_inclusive_decimal_boundary_and_smallest_source_id(policy):
    raw = measurements(["CCO", "OCC", "C(C)O"], [-3.01, -3.0, -3.005], row_id=[18, 42, 7])
    kept, refused = clean_dataset(raw, policy)
    assert kept[["row_id", "Solubility"]].values.tolist() == [[7, -3.005]]
    assert refused["representative_row_id"].tolist() == [7, 7]


def test_conflicts_use_full_range_of_the_group(policy):
    raw = measurements(["CCO", "OCC", "C(C)O"], [0, 0.007, 0.014])
    kept, refused = clean_dataset(raw, policy)
    assert kept.empty
    assert refused["status"].tolist() == ["QUARANTINED"] * 3
    assert refused["representative_row_id"].isna().all()


def test_quarantine_keeps_exact_decision_links_beyond_float_precision(policy):
    ids = [2**53 + offset for offset in (1, 2, 3, 4)]
    raw = measurements(["CCO", "OCC", "CCC", "C(C)C"], [0, 0.001, -2, -3], row_id=ids)
    _, refused = clean_dataset(raw, policy)
    assert refused["representative_row_id"].iloc[0] == ids[0]


def test_smallest_distinct_float_above_tolerance_is_a_conflict(policy):
    raw = measurements(["OCC", "CCO"], [np.nextafter(0.01, 1), 0])
    kept, refused = clean_dataset(raw, policy)
    assert kept.empty
    assert (refused["reason_code"] == "CONFLICTING_TARGETS").all()


def test_alternative_tolerance_is_applied(policy):
    raw = measurements(["CCO", "OCC"], [-1.02, -1])
    kept, _ = clean_dataset(raw, {**policy, "duplicate_target_tolerance": 0.025})
    assert kept["row_id"].tolist() == [0]


def test_charge_fragments_and_reliability_survive_cleaning(policy):
    raw = measurements(["[Na+].[Cl-]", "C"], [2.1, -12.5], SD=[pd.NA, -1], Ocurrences=[None, 1],
                       Group=["G1", "G5"])
    kept, refused = clean_dataset(raw, policy)
    assert refused.empty
    assert kept["Solubility"].tolist() == [2.1, -12.5]
    assert kept["num_fragments"].tolist() == [2, 1]
    assert kept["has_charged_atoms"].tolist() == [True, False]
    assert kept["formal_charge"].tolist() == [0, 0]
    assert kept["contains_carbon"].tolist() == [False, True]
    assert kept["Group"].tolist() == ["G1", "G5"]
    assert kept["SD"].isna().tolist() == [True, False]
    assert kept["SD"].iloc[1] == -1
    assert kept["Occurrences"].isna().tolist() == [True, False]


def test_invalid_target_records_keep_canonical_identity_and_original_fields(policy):
    raw = measurements(["OCC"], ["n/a"], ID=["original"])
    kept, refused = clean_dataset(raw, policy)
    assert kept.empty
    assert refused.loc[0, ["ID", "Solubility", "SMILES", "canonical_smiles", "reason_code"]].tolist() == [
        "original", "n/a", "OCC", "CCO", "INVALID_TARGET",
    ]


@pytest.mark.parametrize("ids", [[-1], [0, 0], [1.5], [True], np.array([2**63], dtype=np.uint64)])
def test_invalid_source_ids_stop_cleaning(ids, policy):
    raw = measurements(["C"] * len(ids), [0] * len(ids), row_id=ids)
    with pytest.raises(ValueError, match="row_id"):
        clean_dataset(raw, policy)


@pytest.mark.parametrize("changes", [{"remove_salts": True}, {"impute_missing_targets": 0},
                                     {"conflicting_duplicates_policy": "average"}, {"remove_mixtures": True},
                                     {"duplicate_target_tolerance": -0.1}, {"duplicate_target_tolerance": np.inf}])
def test_unsupported_or_invalid_policy_stops_cleaning(changes, policy):
    with pytest.raises(ValueError):
        clean_dataset(measurements(["C"], [0]), {**policy, **changes})


def test_unexpected_errors_stop_cleaning(monkeypatch, policy):
    def broken_inspection(smiles):
        raise RuntimeError("unexpected")

    monkeypatch.setattr("pharmalab.cleaning.inspect_molecule", broken_inspection)
    with pytest.raises(RuntimeError, match="unexpected"):
        clean_dataset(measurements(["C"], [0]), policy)


@pytest.mark.parametrize(("calculator", "code"), [
    ("calculate_descriptors", "DESCRIPTOR_ERROR"), ("calculate_fingerprint", "FINGERPRINT_ERROR"),
])
def test_failed_feature_keeps_original_record_and_group_history(monkeypatch, policy, calculator, code):
    from pharmalab import clean_features

    original = getattr(clean_features, calculator)

    def calculate(mol):
        if mol.GetNumAtoms() == 3:
            raise ValueError("ошибка расчёта")
        return original(mol)

    monkeypatch.setattr(clean_features, calculator, calculate)
    raw = measurements(["C", "OCC", "CCO"], [2, "-3.01", -3.0], ID=["a", "b", "c"], row_id=[15, 8, 4])
    result = prepare_dataset(raw, policy)
    assert result.clean["row_id"].tolist() == [15]
    errors = result.excluded.set_index("row_id")
    assert errors.at[4, "ID"] == "c" and errors.at[4, "SMILES"] == "CCO"
    assert errors.at[4, "reason_code"] == code and errors.at[4, "detail"] == "ошибка расчёта"
    assert errors.at[8, "reason_code"] == "DUPLICATE_STRUCTURE"
    assert result.duplicate_groups.at[0, "representative_status"] == "EXCLUDED"
    assert result.audit["row_id"].tolist() == [4, 8, 15]
    assert np.array_equal(result.arrays["row_ids"], [15])


def test_all_excluded_retains_matrix_schema(policy):
    result = prepare_dataset(measurements(["CCO", "OCC", "*"], [1, 3, 0]), policy)
    assert result.audit["status"].tolist() == ["QUARANTINED", "QUARANTINED", "EXCLUDED"]
    assert result.arrays["X_descriptors"].shape == (0, 17)
    assert result.arrays["X_morgan"].shape == (0, 2048)
    assert result.arrays["row_ids"].shape == result.arrays["y"].shape == (0,)


def test_rebuild_reproduces_files_from_raw_csv(tmp_path, monkeypatch):
    csv = tmp_path / "source.csv"
    manifest_file = tmp_path / "manifest.json"
    raw = measurements(["CCO", "OCC", "c1ccccc1", "C1=CC=CC=C1", "COC", "C1CC"],
                       [-1, -1, -2.1, -4.3, -0.5, -3], ID=list("abcdef"), MolWt=40.,
                       Ocurrences=1, SD=0., Group="G1").reindex(columns=DATASET_COLUMNS)
    raw.to_csv(csv, index=False)
    digest = hashlib.sha256(csv.read_bytes()).hexdigest()
    manifest_file.write_text(json.dumps({"sha256": digest, "version": "test",
                                         "expected_rows": len(raw), "expected_columns": len(DATASET_COLUMNS)}))
    monkeypatch.setattr("pharmalab.clean_build.MANIFEST_PATH", manifest_file)
    monkeypatch.setattr("pharmalab.validation.MANIFEST_PATH", manifest_file)
    manifest = build_clean_dataset(csv, tmp_path)
    data = tmp_path / "data" / "processed"
    clean = pd.read_csv(data / "clean_dataset.csv")
    errors = pd.read_csv(data / "excluded_records.csv")
    audit = pd.read_csv(data / "row_audit.csv")
    assert (manifest["input_rows"], manifest["kept_rows"], manifest["excluded_rows"],
            manifest["quarantined_rows"]) == (6, 2, 2, 2)
    assert set(manifest["output_sha256"]) == {
        "clean_dataset.csv", "excluded_records.csv", "row_audit.csv", "duplicate_groups.csv", "features.npz",
    }
    for name, checksum in manifest["output_sha256"].items():
        assert hashlib.sha256((data / name).read_bytes()).hexdigest() == checksum
    assert audit["row_id"].tolist() == list(range(len(raw)))
    assert errors["row_id"].tolist() == [1, 2, 3, 5]
    with np.load(data / "features.npz", allow_pickle=False) as arrays:
        assert set(arrays) == {"row_ids", "X_descriptors", "X_morgan", "y"}
        assert np.array_equal(arrays["row_ids"], clean["row_id"]) and arrays["row_ids"].dtype == np.int64
        assert np.array_equal(arrays["y"], raw.loc[[0, 4], "Solubility"]) and arrays["y"].dtype == np.float64
        assert arrays["X_descriptors"].dtype == np.float64 and arrays["X_morgan"].dtype == np.uint8
        assert np.allclose(arrays["X_descriptors"], [extract_features(s) for s in clean["canonical_smiles"]])
        assert np.array_equal(arrays["X_morgan"], [extract_fingerprint(s) for s in clean["canonical_smiles"]])
    assert build_clean_dataset(csv, tmp_path) == manifest
    assert hashlib.sha256(csv.read_bytes()).hexdigest() == digest
