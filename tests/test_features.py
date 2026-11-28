import numpy as np
import pandas as pd
import pytest
from rdkit import Chem

from pharmalab.feature_report import compare_descriptors
from pharmalab.features import (
    FEATURE_NAMES,
    calculate_descriptors,
    extract_dataset_features,
    extract_features,
)


@pytest.mark.parametrize(
    ("smiles", "mass", "area", "donors", "acceptors", "rings"),
    [
        ("C", 16.04, 0, 0, 0, 0),
        ("CC", 30.07, 0, 0, 0, 0),
        ("CCO", 46.07, 20.23, 1, 1, 0),
        ("COC", 46.07, 9.23, 0, 1, 0),
        ("c1ccccc1", 78.11, 0, 0, 0, 1),
        ("C1CCCCC1", 84.16, 0, 0, 0, 1),
        ("CC(=O)O", 60.05, 37.30, 1, 1, 0),
    ],
)
def test_reference_molecules(smiles, mass, area, donors, acceptors, rings):
    values = calculate_descriptors(Chem.MolFromSmiles(smiles))
    assert values["MolWt"] == pytest.approx(mass, abs=0.02)
    assert values["TPSA"] == pytest.approx(area, abs=0.05)
    assert (values["NumHDonors"], values["NumHAcceptors"], values["RingCount"]) == (donors, acceptors, rings)


def test_feature_order_and_precision():
    features = extract_features("CCO")
    calculated = calculate_descriptors(Chem.MolFromSmiles("CCO"))
    assert features.shape == (17,)
    assert features.dtype == np.dtype("float64")
    assert np.isfinite(features).all()
    assert tuple(calculated) == FEATURE_NAMES
    np.testing.assert_array_equal(features, [calculated[name] for name in FEATURE_NAMES])


def test_equivalent_smiles_have_equivalent_descriptors():
    np.testing.assert_allclose(extract_features("CCO"), extract_features("OCC"), atol=1e-12, rtol=1e-12)


def test_structural_isomers():
    assert not np.allclose(extract_features("CCO"), extract_features("COC"))


def test_repeated_calculation():
    mol = Chem.MolFromSmiles("C[C@H](O)C(=O)O")
    first = calculate_descriptors(mol)
    assert first == calculate_descriptors(mol)


@pytest.mark.parametrize("mol", [None, "CCO", Chem.Mol(), Chem.MolFromSmiles("C(F)(F)(F)(F)F", sanitize=False)])
def test_invalid_molecule(mol):
    with pytest.raises(ValueError):
        calculate_descriptors(mol)


@pytest.mark.parametrize("value", ["", None, "C1CC"])
def test_invalid_smiles(value):
    with pytest.raises(ValueError):
        extract_features(value)


def test_amide_bond_is_excluded_in_strict_mode():
    assert calculate_descriptors(Chem.MolFromSmiles("CC(=O)NC"))["NumRotatableBonds"] == 0


def test_batch_preserves_source_rows_and_distinguishes_failures():
    data = pd.DataFrame({
        "ID": ["valid", "structure", "target", "both"],
        "SMILES": ["OCC", "C1CC", "N", ""],
        "Solubility": [0, -1, "ND", np.inf],
    }, index=[16, 2, 27, 8])
    valid, failed = extract_dataset_features(data)
    assert list(valid.columns) == ["row_id", "ID", "canonical_smiles", "Solubility", *FEATURE_NAMES]
    assert valid[["row_id", "canonical_smiles", "Solubility"]].values.tolist() == [[16, "CCO", 0]]
    assert list(failed["row_id"]) == [2, 27, 8]
    assert failed["structure_error"].astype(bool).tolist() == [True, False, True]
    assert failed["target_error"].astype(bool).tolist() == [False, True, True]


def test_comparison_uses_row_ids_and_skips_missing_reference_values():
    source = pd.DataFrame({"row_id": [9, 1], "ID": ["acid", "alkane"], "SMILES": ["CC(=O)O", "C"], "Solubility": [1, 0]})
    calculated, _ = extract_dataset_features(source)
    for name in FEATURE_NAMES:
        source[name] = calculated[name]
    source.loc[1, "MolWt"] = np.nan
    comparison = compare_descriptors(source.iloc[::-1], calculated).set_index("feature")
    assert comparison.at["MolWt", "comparable_count"] == 1
    assert comparison.at["MolWt", "match_count"] == 1
    assert comparison.at["TPSA", "match_count"] == 2


def test_duplicate_source_row_ids_are_rejected():
    with pytest.raises(ValueError, match="row_id"):
        extract_dataset_features(pd.DataFrame({
            "row_id": [1, 1], "ID": ["a", "b"], "SMILES": ["C", "CC"], "Solubility": [1, 2]
        }))
