import pandas as pd
import pytest

from pharmalab.standardization import (
    get_parent_smiles,
    get_tautomer_smiles,
    inspect_molecule,
    standardize_smiles,
)
from pharmalab.standardization_experiment import EXAMPLE_SMILES, run_experiments


def test_ethanol_canonicalization():
    assert standardize_smiles(" OCC ") == "CCO"


@pytest.mark.parametrize("smiles", EXAMPLE_SMILES)
def test_standardization_is_idempotent(smiles):
    canonical = standardize_smiles(smiles)
    assert standardize_smiles(canonical) == canonical


@pytest.mark.parametrize(("left", "right"), [
    ("C[C@H](O)F", "C[C@@H](O)F"),
    ("F/C=C/F", "F/C=C\\F"),
    ("[13CH4]", "C"),
    ("[2H]O[2H]", "O"),
    ("CC(=O)O", "CC(=O)[O-]"),
    ("CC(=O)C", "C=C(O)C"),
])
def test_different_forms_are_preserved(left, right):
    assert standardize_smiles(left) != standardize_smiles(right)


def test_salt_keeps_both_ions():
    assert standardize_smiles("[Na+].CC(=O)[O-]") == "CC(=O)[O-].[Na+]"


@pytest.mark.parametrize("smiles", ["", "  ", None, 42, "C1CC", "C(C)(C)(C)(C)C", "C ethanol", "C |$foo$|"])
def test_strict_standardization_rejects_invalid_input(smiles):
    with pytest.raises(ValueError):
        standardize_smiles(smiles)


def test_dummy_atom_can_be_inspected_and_is_rejected_by_standardization():
    assert inspect_molecule("C*")["contains_dummy_atoms"]
    with pytest.raises(ValueError, match="неопределённый атом"):
        standardize_smiles("C*")


def test_inspection_fields_for_ethanol():
    assert inspect_molecule("OCC") == {
        "canonical_smiles": "CCO",
        "num_atoms": 3,
        "num_heavy_atoms": 3,
        "num_fragments": 1,
        "formal_charge": 0,
        "has_charged_atoms": False,
        "is_multicomponent": False,
        "contains_carbon": True,
        "contains_isotopes": False,
        "contains_dummy_atoms": False,
        "has_aromatic_atoms": False,
    }


def test_inspection_distinguishes_atomic_and_net_charges():
    for smiles in ("[Na+].[Cl-]", "[NH3+]CC(=O)[O-]"):
        inspection = inspect_molecule(smiles)
        assert inspection["formal_charge"] == 0
        assert inspection["has_charged_atoms"]
    salt = inspect_molecule("[Na+].[Cl-]")
    assert salt["is_multicomponent"]
    assert not salt["contains_carbon"]


def test_inspection_retains_isotopic_and_aromatic_labels():
    inspection = inspect_molecule("[13cH]1ccccc1")
    assert inspection["has_aromatic_atoms"]
    assert inspection["contains_isotopes"]


def test_fragment_parent_is_diagnostic():
    salt = "CC(=O)[O-].[Na+]"
    assert get_parent_smiles(salt) == "CC(=O)[O-]"
    assert standardize_smiles(salt) == salt


def test_diagnostic_canonical_tautomer_joins_keto_and_enol():
    assert get_tautomer_smiles("C=C(O)C") == get_tautomer_smiles("CC(=O)C")
    assert standardize_smiles("C=C(O)C") != standardize_smiles("CC(=O)C")


def test_experiments_start_each_operation_from_the_measured_form(tmp_path):
    run_experiments(tmp_path)
    table = pd.read_csv(tmp_path / "standardization_experiments.csv").set_index(["raw_smiles", "operation"])
    assert table.index.is_unique
    assert len(table) == 60
    assert set(table.index.get_level_values("raw_smiles")) == set(EXAMPLE_SMILES)
    assert table["tanimoto_similarity"].between(0, 1).all()
    salt = table.loc["CC(=O)[O-].[Na+]"]
    assert salt["before_num_fragments"].eq(2).all()
    assert salt.at["FragmentParent", "after_num_fragments"] == 1
    assert salt.at["Uncharger", "after_num_fragments"] == 2
    assert salt.at["FragmentParent", "after_mol_wt"] < salt.at["FragmentParent", "before_mol_wt"]
    assert table.at[("C=C(O)C", "CanonicalTautomer"), "tanimoto_similarity"] < 1
    assert (tmp_path / "standardization_conclusions.md").is_file()
