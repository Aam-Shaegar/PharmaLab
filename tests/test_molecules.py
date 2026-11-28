import json
import unittest

import pytest

import numpy as np
from rdkit import Chem, rdBase

from pharmalab.molecules import (
    analyze_molecule,
    build_adjacency_matrix,
    canonical_smiles,
    canonicalize_smiles,
    molecule_to_graph,
    parse_smiles,
)


class MoleculeTests(unittest.TestCase):
    def test_ethanol_graph_uses_input_atom_order(self):
        info = analyze_molecule("OCC")
        self.assertEqual(info["smiles"], "OCC")
        self.assertEqual(info["canonical_smiles"], "CCO")
        self.assertEqual(info["num_atoms"], 3)
        self.assertEqual(info["num_heavy_atoms"], 3)
        self.assertEqual(info["num_bonds"], 2)
        self.assertEqual(info["num_rings"], 0)
        self.assertEqual(info["num_fragments"], 1)
        self.assertEqual(info["formal_charge"], 0)
        self.assertEqual(info["atoms"][0], {
            "index": 0, "symbol": "O", "atomic_number": 8, "degree": 1,
            "hydrogens": 1, "formal_charge": 0, "is_aromatic": False,
            "is_in_ring": False,
        })
        self.assertEqual(info["bonds"][0], {
            "begin_atom": 0, "end_atom": 1, "bond_type": "SINGLE",
            "bond_order": 1.0, "is_aromatic": False, "is_in_ring": False,
        })

    def test_benzene_ring(self):
        info = analyze_molecule("C1=CC=CC=C1")
        self.assertEqual(info["canonical_smiles"], "c1ccccc1")
        self.assertEqual(info["num_rings"], 1)
        self.assertTrue(all(a["is_aromatic"] and a["is_in_ring"] for a in info["atoms"]))
        self.assertTrue(all(b["is_in_ring"] and b["is_aromatic"] for b in info["bonds"]))
        self.assertTrue(all(b["bond_order"] == 1.5 for b in info["bonds"]))

    def test_fragments_and_formal_charges(self):
        salt = analyze_molecule("[Na+].CC(=O)[O-]")
        self.assertEqual(salt["num_fragments"], 2)
        self.assertEqual(salt["formal_charge"], 0)
        self.assertCountEqual(salt["canonical_smiles"].split("."), ["CC(=O)[O-]", "[Na+]"])
        self.assertCountEqual([a["formal_charge"] for a in salt["atoms"]], [1, 0, 0, 0, -1])
        self.assertEqual(analyze_molecule("[NH4+]")["formal_charge"], 1)

    def test_canonicalization_distinguishes_stereochemistry_and_isotopes(self):
        for left, right in [
            ("C[C@H](O)F", "C[C@@H](O)F"),
            ("F/C=C/F", "F/C=C\\F"),
            ("[13CH3]CO", "CCO"),
        ]:
            with self.subTest(left=left, right=right):
                self.assertNotEqual(canonical_smiles(parse_smiles(left)),
                                    canonical_smiles(parse_smiles(right)))
        self.assertEqual(canonical_smiles(parse_smiles(" C(C)O ")), "CCO")

    def test_binary_adjacency_matches_rdkit(self):
        for value in ["C", "CCO", "C#N", "c1ccccc1", "CC(=O)[O-].[Na+]"]:
            with self.subTest(smiles=value):
                expected = Chem.GetAdjacencyMatrix(parse_smiles(value))
                matrix = build_adjacency_matrix(value)
                self.assertEqual(matrix.dtype, np.uint8)
                np.testing.assert_array_equal(matrix, expected)

    def test_weighted_adjacency_preserves_bond_orders(self):
        smiles = "CC=O.C#N.c1ccccc1"
        matrix = build_adjacency_matrix(smiles, weighted=True)
        self.assertTrue(np.issubdtype(matrix.dtype, np.floating))
        self.assertEqual(matrix[0, 1], 1.0)
        self.assertEqual(matrix[1, 2], 2.0)
        self.assertEqual(matrix[3, 4], 3.0)
        self.assertEqual(matrix[5, 6], 1.5)
        self.assertEqual(matrix[2, 3], 0.0)
        self.assertFalse(matrix.diagonal().any())
        np.testing.assert_array_equal(matrix, matrix.T)
        expected = Chem.GetAdjacencyMatrix(parse_smiles(smiles), useBO=True)
        np.testing.assert_array_equal(matrix, expected)

    def test_invalid_input_is_reported(self):
        with rdBase.BlockLogs():
            for value in [None, "", " ", "C1CC", "C(C)(C)(C)(C)C", "CCO ethanol",
                          "CCO\nC", "CCO\x00C"]:
                for operation in [parse_smiles, analyze_molecule, build_adjacency_matrix]:
                    with self.subTest(value=value, operation=operation.__name__):
                        with self.assertRaises(ValueError):
                            operation(value)


@pytest.mark.parametrize(
    ("smiles", "atoms", "bonds", "fragments", "charge"),
    [
        ("C", 1, 0, 1, 0), ("CCO", 3, 2, 1, 0), ("COC", 3, 2, 1, 0),
        ("CC(O)C", 4, 3, 1, 0), ("c1ccccc1", 6, 6, 1, 0),
        ("C1CCCCC1", 6, 6, 1, 0), ("[NH4+]", 1, 0, 1, 1),
        ("[Na+].[Cl-]", 2, 0, 2, 0), ("CC(=O)[O-].[Na+]", 5, 3, 2, 0),
    ],
)
def test_molecular_graph(smiles, atoms, bonds, fragments, charge):
    info = analyze_molecule(smiles)
    assert json.loads(json.dumps(info)) == info
    assert (info["num_atoms"], info["num_bonds"], info["num_fragments"], info["formal_charge"]) == (
        atoms, bonds, fragments, charge,
    )
    graph = molecule_to_graph(smiles)
    for key, shape, dtype in (
        ("node_features", (atoms, 6), np.float32), ("adjacency", (atoms, atoms), np.int32),
        ("edge_index", (2, 2 * bonds), np.int64), ("edge_features", (2 * bonds, 3), np.float32),
    ):
        assert graph[key].shape == shape
        assert graph[key].dtype == dtype
    expected_nodes = [[a[k] for k in ("atomic_number", "degree", "hydrogens", "formal_charge",
                                      "is_aromatic", "is_in_ring")] for a in info["atoms"]]
    np.testing.assert_array_equal(graph["node_features"], expected_nodes)
    np.testing.assert_array_equal(graph["adjacency"], Chem.GetAdjacencyMatrix(parse_smiles(smiles)))
    for index, bond in enumerate(info["bonds"]):
        start, end = bond["begin_atom"], bond["end_atom"]
        assert graph["edge_index"][:, 2 * index:2 * index + 2].tolist() == [[start, end], [end, start]]
        weights = [bond["bond_order"], bond["is_aromatic"], bond["is_in_ring"]]
        assert graph["edge_features"][2 * index:2 * index + 2].tolist() == [weights, weights]


@pytest.mark.parametrize(
    ("left", "right", "equivalent"),
    [
        ("CCO", "OCC", True), ("CCO", "C(C)O", True),
        ("c1ccccc1", "C1=CC=CC=C1", True), ("CCO", "COC", False),
        ("C[C@H](O)F", "C[C@@H](O)F", False), ("CC(=O)O", "CC(=O)[O-]", False),
    ],
)
def test_canonical_structure_equality(left, right, equivalent):
    assert (canonicalize_smiles(left) == canonicalize_smiles(right)) == equivalent


@pytest.mark.parametrize("value", [float("nan"), 17, None, "", "   ", "C1CC", "C(C)(C)(C)(C)C"])
def test_invalid_graph_has_no_arrays(value):
    with pytest.raises(ValueError):
        molecule_to_graph(value)
