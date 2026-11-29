from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

from .molecules import canonical_smiles, parse_smiles


def _checked_canonical(mol: Chem.Mol) -> str:
    canonical = canonical_smiles(mol)
    if canonical_smiles(parse_smiles(canonical)) != canonical:
        raise ValueError("Канонический SMILES меняется при повторном чтении")
    return canonical


def standardize_smiles(smiles: str) -> str:
    mol = parse_smiles(smiles)
    if any(atom.GetAtomicNum() == 0 for atom in mol.GetAtoms()):
        raise ValueError("Структура содержит неопределённый атом")
    return _checked_canonical(mol)


def inspect_molecule(smiles: str) -> dict:
    mol = parse_smiles(smiles)
    fragments = len(Chem.GetMolFrags(mol))
    return {
        "canonical_smiles": _checked_canonical(mol),
        "num_atoms": mol.GetNumAtoms(),
        "num_heavy_atoms": mol.GetNumHeavyAtoms(),
        "num_fragments": fragments,
        "formal_charge": Chem.GetFormalCharge(mol),
        "has_charged_atoms": any(atom.GetFormalCharge() != 0 for atom in mol.GetAtoms()),
        "is_multicomponent": fragments > 1,
        "contains_carbon": any(atom.GetAtomicNum() == 6 for atom in mol.GetAtoms()),
        "contains_isotopes": any(atom.GetIsotope() != 0 for atom in mol.GetAtoms()),
        "contains_dummy_atoms": any(atom.GetAtomicNum() == 0 for atom in mol.GetAtoms()),
        "has_aromatic_atoms": any(atom.GetIsAromatic() for atom in mol.GetAtoms()),
    }


def get_parent_smiles(smiles: str) -> str:
    return canonical_smiles(rdMolStandardize.FragmentParent(parse_smiles(smiles)))


def get_tautomer_smiles(smiles: str) -> str:
    mol = parse_smiles(smiles)
    return canonical_smiles(rdMolStandardize.TautomerEnumerator().Canonicalize(mol))
