import numpy as np
from rdkit import Chem, rdBase

from . import graphs


def parse_smiles(smiles: str) -> Chem.Mol:
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError("SMILES должен быть непустой строкой")
    value = smiles.strip()
    if not value.isascii() or not value.isprintable():
        raise ValueError("SMILES содержит недопустимые символы")

    params = Chem.SmilesParserParams()
    params.parseName = False
    params.allowCXSMILES = False
    with rdBase.CaptureErrorLog() as log:
        mol = Chem.MolFromSmiles(value, params)
    if mol is None or mol.GetNumAtoms() == 0:
        messages = [line.split("] ", 1)[-1] for line in log.messages.splitlines()]
        raise ValueError("\n".join(messages).strip() or "Пустая или некорректная молекула")
    return mol


def canonical_smiles(mol: Chem.Mol) -> str:
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def canonicalize_smiles(smiles: str) -> str:
    return canonical_smiles(parse_smiles(smiles))


def molecule_properties(mol: Chem.Mol) -> dict:
    return {
        "canonical_smiles": canonical_smiles(mol),
        "num_atoms": mol.GetNumAtoms(),
        "num_heavy_atoms": mol.GetNumHeavyAtoms(),
        "num_bonds": mol.GetNumBonds(),
        "num_rings": mol.GetRingInfo().NumRings(),
        "num_fragments": len(Chem.GetMolFrags(mol)),
        "formal_charge": Chem.GetFormalCharge(mol),
    }


def analyze_molecule(smiles: str) -> dict:
    mol = parse_smiles(smiles)
    return {
        "smiles": smiles,
        **molecule_properties(mol),
        "atoms": [
            {
                "index": atom.GetIdx(),
                "symbol": atom.GetSymbol(),
                "atomic_number": atom.GetAtomicNum(),
                "degree": atom.GetDegree(),
                "hydrogens": atom.GetTotalNumHs(includeNeighbors=True),
                "formal_charge": atom.GetFormalCharge(),
                "is_aromatic": atom.GetIsAromatic(),
                "is_in_ring": atom.IsInRing(),
            }
            for atom in mol.GetAtoms()
        ],
        "bonds": [
            {
                "begin_atom": bond.GetBeginAtomIdx(),
                "end_atom": bond.GetEndAtomIdx(),
                "bond_type": str(bond.GetBondType()),
                "bond_order": bond.GetBondTypeAsDouble(),
                "is_aromatic": bond.GetIsAromatic(),
                "is_in_ring": bond.IsInRing(),
            }
            for bond in mol.GetBonds()
        ],
    }


def build_adjacency_matrix(smiles: str, *, weighted: bool = False) -> np.ndarray:
    mol = parse_smiles(smiles)
    size = mol.GetNumAtoms()
    matrix = np.zeros((size, size), dtype=float if weighted else np.uint8)
    for bond in mol.GetBonds():
        begin = bond.GetBeginAtomIdx()
        end = bond.GetEndAtomIdx()
        weight = bond.GetBondTypeAsDouble() if weighted else 1
        matrix[begin, end] = matrix[end, begin] = weight
    return matrix


def molecule_to_graph(smiles: str) -> dict[str, np.ndarray]:
    mol = parse_smiles(smiles)
    nodes = [
        (a.GetAtomicNum(), a.GetDegree(), a.GetTotalNumHs(includeNeighbors=True),
         a.GetFormalCharge(), a.GetIsAromatic(), a.IsInRing())
        for a in mol.GetAtoms()
    ]
    edges = []
    directions = []
    attributes = []
    for bond in mol.GetBonds():
        start, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edge = (start, end)
        features = (bond.GetBondTypeAsDouble(), bond.GetIsAromatic(), bond.IsInRing())
        edges.append(edge)
        directions.extend((edge, (end, start)))
        attributes.extend((features, features))
    return {
        "node_features": np.asarray(nodes, dtype=np.float32),
        "adjacency": graphs.build_adjacency_matrix(len(nodes), edges),
        "edge_index": np.asarray(directions, dtype=np.int64).reshape(-1, 2).T,
        "edge_features": np.asarray(attributes, dtype=np.float32).reshape(-1, 3),
    }
