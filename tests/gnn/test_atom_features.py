import numpy as np
import pytest
from rdkit import Chem

from gnn.atom_features import ATOM_STEREO_SLICE, CIP_CODES, encode_atom, get_atom_feature_names, one_hot_encode
from pharmalab.gnn.graph_builder import graph_molecule


def test_atom_schema():
    row = encode_atom(graph_molecule("C").GetAtomWithIdx(0))
    assert row.dtype == np.float32
    assert row.shape == (len(set(get_atom_feature_names())),) == (52,)
    assert np.isfinite(row).all()
    for block in (row[:17], row[18:26], row[26:32], row[32:40], row[ATOM_STEREO_SLICE]):
        assert np.isin(block, [0, 1]).all() and block.sum() == 1


def test_one_hot_fallback():
    np.testing.assert_array_equal(one_hot_encode("Te", ("C", "OTHER")), [0, 1])
    assert encode_atom(graph_molecule("[Te]").GetAtomWithIdx(0))[16] == 1


def test_atomic_scalars():
    atom = graph_molecule("[13CH3-]").GetAtomWithIdx(0)
    values = dict(zip(get_atom_feature_names(), encode_atom(atom), strict=True))
    assert values["isotope"] == pytest.approx(13 / 300)
    assert values["atomic_number"] == pytest.approx(6 / 118)
    assert values["mass"] == pytest.approx(atom.GetMass() / 200)
    assert values["formal_charge"] == -0.25
    assert values["hydrogens_3"] == 1


def test_stereochemistry_is_independent_of_smiles_order():
    def label(smiles):
        mol = graph_molecule(smiles)
        center, = [a for a in mol.GetAtoms() if a.HasProp("_CIPCode")]
        return CIP_CODES[encode_atom(center)[ATOM_STEREO_SLICE].argmax()]

    assert label("C[C@H](O)F") == label("F[C@@H](O)C")
    assert label("C[C@H](O)F") != label("C[C@@H](O)F")
    assert encode_atom(graph_molecule("CC(O)F").GetAtomWithIdx(1))[get_atom_feature_names().index("cip_NONE")] == 1


def test_explicit_hydrogen_neighbours_are_counted():
    atom = next(atom for atom in Chem.AddHs(graph_molecule("C")).GetAtoms() if atom.GetAtomicNum() == 6)
    assert encode_atom(atom)[get_atom_feature_names().index("hydrogens_4")] == 1
