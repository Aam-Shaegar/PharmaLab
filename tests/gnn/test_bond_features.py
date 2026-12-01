import numpy as np
import pytest
from rdkit import Chem

from gnn.bond_features import BOND_STEREO, BOND_STEREO_SLICE, encode_bond, get_bond_feature_names
from pharmalab.gnn.graph_builder import graph_molecule


@pytest.mark.parametrize(("smiles", "bond_type", "ring"), [("CC", "SINGLE", 0), ("C=C", "DOUBLE", 0),
                                                           ("C#C", "TRIPLE", 0), ("c1ccccc1", "AROMATIC", 1)])
def test_bond_schema(smiles, bond_type, ring):
    encoded = encode_bond(graph_molecule(smiles).GetBondWithIdx(0))
    assert encoded.dtype == np.float32
    assert encoded.shape == (len(set(get_bond_feature_names())),) == (14,)
    assert np.isfinite(encoded).all() and encoded[:5].sum() == 1 and encoded[7:].sum() == 1
    assert encoded[get_bond_feature_names().index(f"type_{bond_type}")] == 1
    assert encoded[get_bond_feature_names().index("ring")] == ring


def test_unknown_bond():
    mol = Chem.RWMol(graph_molecule("CC"))
    mol.GetBondWithIdx(0).SetBondType(Chem.BondType.ZERO)
    assert encode_bond(mol.GetBondWithIdx(0))[get_bond_feature_names().index("type_OTHER")] == 1


@pytest.mark.parametrize(("smiles", "expected"), [("F/C=C/F", "E"), ("F/C=C\\F", "Z"), ("FC=CF", "NONE")])
def test_bond_stereochemistry(smiles, expected):
    mol = graph_molecule(smiles)
    double, = [b for b in mol.GetBonds() if b.GetBondType() == Chem.BondType.DOUBLE]
    assert BOND_STEREO[encode_bond(double)[BOND_STEREO_SLICE].argmax()] == expected
