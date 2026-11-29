import pytest
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

from pharmalab.scaffolds import (
    _pick_valid_tautomer, get_generic_scaffold, get_grouping_parent, get_murcko_scaffold, inspect_scaffold,
)


@pytest.mark.parametrize(("smiles", "murcko", "generic"), [
    ("CCO", "", ""),
    ("c1ccccc1", "c1ccccc1", "C1CCCCC1"),
    ("Cc1ccccc1", "c1ccccc1", "C1CCCCC1"),
    ("Oc1ccccc1", "c1ccccc1", "C1CCCCC1"),
    ("C1CCCCC1", "C1CCCCC1", "C1CCCCC1"),
    ("n1ccccc1", "c1ccncc1", "C1CCCCC1"),
    ("c1ccc2ccccc2c1", "c1ccc2ccccc2c1", "C1CCC2CCCCC2C1"),
    ("O=C1CCCCC1", "O=C1CCCCC1", "CC1CCCCC1"),
])
def test_reference_scaffolds(smiles, murcko, generic):
    assert get_murcko_scaffold(smiles) == murcko
    assert get_generic_scaffold(smiles) == generic


@pytest.mark.parametrize(("first", "second", "parent"), [
    ("C[C@H](O)F", "C[C@@H](O)F", "CC(O)F"),
    ("CC(=O)O", "CC(=O)[O-].[Na+]", "CC(=O)O"),
    ("CC(=O)C", "C=C(O)C", "CC(C)=O"),
    ("[13CH3]CO", "OCC", "CCO"),
    ("[2H]O", "O", "O"),
])
def test_related_forms_share_a_valid_parent(first, second, parent):
    assert get_grouping_parent(first) == get_grouping_parent(second) == parent


def test_selected_parent_has_valid_valence():
    inspected = inspect_scaffold("O=P(=O)[O-].[Na+].[Na+]")
    assert inspected["grouping_parent"] == "O=[P+]([O-])O"
    assert Chem.MolFromSmiles(inspected["grouping_parent"]) is not None
    assert inspected["parent_tautomer_count"] == 2
    assert inspected["parent_top_tautomer_invalid"]


def test_filtered_selection_matches_native_tie_break_across_batches():
    enumerator = rdMolStandardize.TautomerEnumerator()
    forms = enumerator.Enumerate(Chem.MolFromSmiles("Fc1cc2[nH]cnc2cc1"))
    assert len(forms) == 2 and enumerator.ScoreTautomer(forms[0]) == enumerator.ScoreTautomer(forms[1])
    expected = Chem.MolToSmiles(enumerator.PickCanonical(forms))
    later, earlier = sorted(forms, key=Chem.MolToSmiles, reverse=True)
    sample = [later] * 65 + [earlier] * 2
    assert Chem.MolToSmiles(_pick_valid_tautomer(enumerator, sample)) == expected


def test_incomplete_enumeration_stops_parent_selection(monkeypatch):
    monkeypatch.setattr("pharmalab.scaffolds.MAX_TAUTOMERS", 1)
    with pytest.raises(ValueError, match="MaxTautomersReached"):
        get_grouping_parent("CC(=O)C")


def test_inspection_preserves_original_chemical_form():
    result = inspect_scaffold("CC(=O)[O-].[Na+]")
    assert result["canonical_smiles"] == "CC(=O)[O-].[Na+]"
    assert result["grouping_parent"] == "CC(=O)O"
    assert result["is_acyclic"] and result["parent_is_acyclic"]


@pytest.mark.parametrize("function", [get_murcko_scaffold, get_generic_scaffold, get_grouping_parent, inspect_scaffold])
def test_invalid_smiles_is_reported(function):
    with pytest.raises(ValueError):
        function("C1CC")
