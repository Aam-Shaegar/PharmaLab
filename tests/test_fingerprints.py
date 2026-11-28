import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator

from pharmalab import fingerprint_build, validation
from pharmalab.features import FEATURE_NAMES, extract_dataset_features, extract_features
from pharmalab.feature_sets import align_feature_sets, load_feature_sets
from pharmalab.fingerprint_build import build_fingerprints, extract_fingerprints
from pharmalab.fingerprints import (
    calculate_fingerprint,
    combine_features,
    extract_fingerprint,
    tanimoto_similarity,
)
from pharmalab.schema import DATASET_COLUMNS


def test_fingerprint_format():
    bits = extract_fingerprint("CCO")
    assert bits.shape == (2048,)
    assert bits.dtype == np.uint8
    assert set(np.unique(bits)) == {0, 1}


@pytest.mark.parametrize("smiles", ["[Na+].[Cl-]", "C[C@H](F)C(=O)O", "c1ccccc1C=O"])
def test_calculation_uses_the_specified_morgan_environments(smiles):
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=2,
        fpSize=2048,
        includeChirality=True,
        useBondTypes=True,
        includeRingMembership=True,
        countSimulation=False,
        includeRedundantEnvironments=False,
    )
    mol = Chem.MolFromSmiles(smiles)
    np.testing.assert_array_equal(calculate_fingerprint(mol), generator.GetFingerprintAsNumPy(mol))


def test_repeated_extraction_produces_independent_identical_arrays():
    first = extract_fingerprint("CCCO")
    second = extract_fingerprint("CCCO")
    np.testing.assert_array_equal(first, second)
    assert not np.shares_memory(first, second)


@pytest.mark.parametrize(("a", "b"), [("CCO", "OCC"), ("c1ccccc1", "C1=CC=CC=C1")])
def test_alternative_smiles_give_equal_fingerprints(a, b):
    np.testing.assert_array_equal(extract_fingerprint(a), extract_fingerprint(b))


@pytest.mark.parametrize(("a", "b"), [("CCO", "COC"), ("C[C@H](O)F", "C[C@@H](O)F")])
def test_selected_isomers_have_distinct_fingerprints(a, b):
    assert not np.array_equal(extract_fingerprint(a), extract_fingerprint(b))


def test_binary_fingerprints_can_coincide_for_distinct_structures():
    np.testing.assert_array_equal(extract_fingerprint("C"), extract_fingerprint("C.C"))


@pytest.mark.parametrize("smiles", [None, "", "C1CC"])
def test_invalid_smiles_raises(smiles):
    with pytest.raises(ValueError):
        extract_fingerprint(smiles)


@pytest.mark.parametrize("mol", [None, Chem.Mol(), Chem.MolFromSmiles("C(F)(F)(F)(F)F", sanitize=False)])
def test_invalid_molecule_raises(mol):
    with pytest.raises(ValueError):
        calculate_fingerprint(mol)


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ([0, 1, 1], [0, 1, 1], 1.0),
        ([0, 0, 1], [1, 1, 0], 0.0),
        ([0, 0, 0], [0, 0, 0], 1.0),
        ([0, 0, 0], [1, 0, 1], 0.0),
        ([1, 0, 1], [1, 1, 0], 1 / 3),
    ],
)
def test_tanimoto_intersection_over_union(a, b, expected):
    a, b = np.asarray(a), np.asarray(b)
    assert tanimoto_similarity(a, b) == pytest.approx(expected)
    assert tanimoto_similarity(b, a) == pytest.approx(expected)


def test_tanimoto_counts_more_than_255_common_bits():
    a = np.ones(2048, dtype=np.uint8)
    b = a.copy()
    b[1024:] = 0
    assert tanimoto_similarity(a, b) == 0.5


def test_similarity_matches_rdkit():
    a = extract_fingerprint("CCO")
    b = extract_fingerprint("CCCO")
    left = DataStructs.CreateFromBitString("".join(a.astype(str)))
    right = DataStructs.CreateFromBitString("".join(b.astype(str)))
    assert tanimoto_similarity(a, b) == pytest.approx(DataStructs.TanimotoSimilarity(left, right), abs=1e-10, rel=0)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ([1, 0], [1]),
        ([[1, 0]], [[1, 0]]),
        ([1, 0], [[1, 0]]),
        ([0.5, 1], [0, 1]),
        ([0, 1], [1, -1]),
        ([np.nan, 1], [1, 0]),
    ],
)
def test_tanimoto_rejects_invalid_vectors(a, b):
    with pytest.raises(ValueError):
        tanimoto_similarity(np.asarray(a), np.asarray(b))


def test_combined_vector_preserves_raw_descriptors_and_binary_suffix():
    descriptors = extract_features("CCO")
    bits = extract_fingerprint("CCO")
    vector = combine_features(descriptors, bits)
    assert vector.shape == (2065,)
    assert vector.dtype == np.float64
    np.testing.assert_array_equal(vector[:17], descriptors)
    np.testing.assert_array_equal(vector[17:], bits)


def test_invalid_rows_keep_their_id_and_valid_duplicates_survive():
    data = pd.DataFrame({
        "row_id": [23, 9, 47],
        "ID": ["alcohol1", "invalid", "alcohol2"],
        "SMILES": ["OCC", "C1CC", "CCO"],
    })
    bits, structures, errors = extract_fingerprints(data)
    assert structures["row_id"].tolist() == [23, 47]
    assert structures["canonical_smiles"].tolist() == ["CCO", "CCO"]
    assert errors[["row_id", "ID", "SMILES"]].values.tolist() == [[9, "invalid", "C1CC"]]
    assert errors.loc[errors.index[0], "error"]
    assert bits.shape == (2, 2048)
    np.testing.assert_array_equal(bits[0], bits[1])


def test_alignment_uses_the_shared_row_ids_and_preserves_targets():
    data = pd.DataFrame({
        "row_id": [42, 17, 3, 98],
        "ID": ["alcohol", "ether", "benzene", "acetone"],
        "SMILES": ["CCO", "COC", "c1ccccc1", "CC(=O)C"],
        "Solubility": [-1.5, 4.0, -2.0, 1.7],
    })
    descriptors, _ = extract_dataset_features(data.iloc[[0, 1, 2]])
    fingerprints, structures, _ = extract_fingerprints(data.iloc[[3, 2, 0]])
    ids, a, b, c, y = align_feature_sets(
        descriptors, fingerprints, structures["row_id"].to_numpy(dtype=np.int64)
    )
    assert ids.tolist() == [3, 42]
    assert a.dtype == np.float64 and a.shape == (2, 17)
    assert b.dtype == np.uint8 and b.shape == (2, 2048)
    assert c.dtype == np.float64 and c.shape == (2, 2065)
    np.testing.assert_array_equal(y, [-2.0, -1.5])
    for i, smiles in enumerate(["c1ccccc1", "CCO"]):
        np.testing.assert_array_equal(a[i], extract_features(smiles))
        np.testing.assert_array_equal(b[i], extract_fingerprint(smiles))
        np.testing.assert_array_equal(c[i], combine_features(a[i], b[i]))


def test_duplicate_source_ids_are_rejected():
    data = pd.DataFrame({"row_id": [7, 7], "ID": ["a", "b"], "SMILES": ["C", "CC"]})
    with pytest.raises(ValueError):
        extract_fingerprints(data)


def test_build_persists_numeric_arrays_errors_and_provenance(tmp_path, monkeypatch):
    source = pd.DataFrame({
        "ID": ["alcohol1", "invalid", "alcohol2", "methane", "two-methanes"],
        "SMILES": ["OCC", "C1CC", "CCO", "C", "C.C"],
        "Solubility": [-1.0, -2.0, -3.0, -4.0, -5.0],
    }).reindex(columns=DATASET_COLUMNS, fill_value=0)
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    source_path = raw_dir / "curated-solubility-dataset.csv"
    source.to_csv(source_path, index=False)
    checksum = hashlib.sha256(source_path.read_bytes()).hexdigest()
    manifest_path = raw_dir / "manifest.json"
    manifest_path.write_text(json.dumps({
        "dataset": "AqSolDB", "version": "1.0", "filename": source_path.name,
        "sha256": checksum, "expected_rows": len(source), "expected_columns": len(DATASET_COLUMNS),
    }), encoding="utf-8")
    monkeypatch.setattr(fingerprint_build, "MANIFEST_PATH", manifest_path)
    monkeypatch.setattr(validation, "MANIFEST_PATH", manifest_path)
    interim = tmp_path / "data" / "interim"
    interim.mkdir()
    descriptors, failed = extract_dataset_features(source)
    descriptors.iloc[::-1].to_csv(interim / "descriptors.csv", index=False)
    (interim / "feature_manifest.json").write_text(json.dumps({
        "source_sha256": checksum, "feature_names": list(FEATURE_NAMES),
        "feature_count": len(FEATURE_NAMES), "feature_schema_version": "1.0",
        "total_rows": len(source), "successful_rows": len(descriptors), "failed_rows": len(failed),
    }), encoding="utf-8")

    build_fingerprints(source_path, tmp_path)

    with np.load(interim / "fingerprints.npz", allow_pickle=False) as saved:
        assert set(saved.files) == {"X_morgan", "row_ids"}
        ids, bits = saved["row_ids"], saved["X_morgan"]
        assert ids.dtype == np.int64 and ids.shape == (4,)
        assert bits.dtype == np.uint8 and bits.shape == (4, 2048)
        np.testing.assert_array_equal(ids, [0, 2, 3, 4])
        expected = np.stack([extract_fingerprint(source.at[i, "SMILES"]) for i in ids])
        np.testing.assert_array_equal(bits, expected)
    loaded = load_feature_sets(interim)
    np.testing.assert_array_equal(loaded.row_ids, ids)
    np.testing.assert_array_equal(loaded.morgan, bits)
    np.testing.assert_array_equal(loaded.target, source.loc[ids, "Solubility"])
    errors = pd.read_csv(interim / "fingerprint_errors.csv")
    assert errors[["row_id", "ID"]].values.tolist() == [[1, "invalid"]]
    assert sorted([*ids, *errors["row_id"]]) == list(range(len(source)))
    manifest = json.loads((interim / "fingerprint_manifest.json").read_text(encoding="utf-8"))
    configuration = {
        "schema_version": "1.0", "algorithm": "Morgan", "radius": 2,
        "fingerprint_size": 2048, "include_chirality": True, "use_bond_types": True,
        "include_ring_membership": True, "include_redundant_environments": False,
        "count_simulation": False, "dtype": "uint8", "rdkit_version": rdBase.rdkitVersion,
    }
    assert {key: manifest[key] for key in configuration} == configuration
    assert manifest["source_sha256"] == checksum
    assert manifest["total_rows"] == len(source)
    assert manifest["successful_rows"] == len(ids)
    assert manifest["failed_rows"] == len(errors)

    reports = tmp_path / "reports" / "fingerprints"
    stats = json.loads((reports / "statistics.json").read_text(encoding="utf-8"))
    assert stats["matrix_shape"] == [4, 2048]
    assert stats["unique_fingerprints"] == 2
    assert stats["duplicate_fingerprint_groups"] == 2
    assert stats["collision_groups"] == 1
    assert stats["density"] == pytest.approx(bits.mean())
    frequencies = pd.read_csv(reports / "bit_frequency.csv").set_index("bit")
    np.testing.assert_array_equal(frequencies.loc[list(range(2048)), "active_count"], bits.sum(axis=0))
    repeats = pd.read_csv(reports / "duplicate_fingerprints.csv").set_index("row_id")
    assert repeats["is_collision"].to_dict() == {0: False, 2: False, 3: True, 4: True}
    similarity = pd.read_csv(reports / "tanimoto_matrix.csv", index_col="molecule")
    assert similarity.shape == (10, 10)
    assert similarity.index.tolist() == similarity.columns.tolist()
    assert similarity.ge(0).all().all() and similarity.le(1).all().all()
    np.testing.assert_array_equal(similarity.values, similarity.values.T)
    np.testing.assert_array_equal(np.diag(similarity), np.ones(10))


def test_loading_rejects_features_from_different_datasets(tmp_path):
    (tmp_path / "feature_manifest.json").write_text('{"source_sha256": "first"}', encoding="utf-8")
    (tmp_path / "fingerprint_manifest.json").write_text('{"source_sha256": "second"}', encoding="utf-8")
    with pytest.raises(ValueError, match="разных наборов данных"):
        load_feature_sets(tmp_path)
