from itertools import batched

from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

from .molecules import canonical_smiles, parse_smiles


MAX_TAUTOMERS = 40000
MAX_TRANSFORMS = 500000


def _scaffold_smiles(scaffold: Chem.Mol) -> str:
    return Chem.MolToSmiles(scaffold, canonical=True, isomericSmiles=False)


def get_murcko_scaffold(smiles: str) -> str:
    return _scaffold_smiles(MurckoScaffold.GetScaffoldForMol(parse_smiles(smiles)))


def _generic(scaffold: Chem.Mol) -> str:
    if not scaffold.GetNumAtoms():
        return ""
    return _scaffold_smiles(MurckoScaffold.MakeScaffoldGeneric(scaffold))


def get_generic_scaffold(smiles: str) -> str:
    return _generic(MurckoScaffold.GetScaffoldForMol(parse_smiles(smiles)))


def _pick_valid_tautomer(enumerator, forms) -> Chem.Mol:
    valid = (form for form in forms if Chem.SanitizeMol(form, catchErrors=True) == Chem.SanitizeFlags.SANITIZE_NONE)
    best = None
    for batch in batched(valid, 64):
        best = enumerator.PickCanonical(batch if best is None else (*batch, best))
    if best is None:
        raise ValueError("Среди перечисленных таутомеров нет валидной родительской формы")
    return best


def charge_parent(mol: Chem.Mol) -> Chem.Mol:
    parent = rdMolStandardize.ChargeParent(Chem.Mol(mol))
    if not parent.GetNumAtoms():
        raise ValueError("Пустая родительская структура")
    Chem.RemoveStereochemistry(parent)
    for atom in parent.GetAtoms():
        atom.SetIsotope(0)
    return Chem.RemoveHs(parent)


def _grouping_parent(mol: Chem.Mol) -> tuple[str, int, bool]:
    parent = charge_parent(mol)
    enumerator = rdMolStandardize.TautomerEnumerator()
    enumerator.SetMaxTautomers(MAX_TAUTOMERS)
    enumerator.SetMaxTransforms(MAX_TRANSFORMS)
    forms = enumerator.Enumerate(parent)
    if forms.status != rdMolStandardize.TautomerEnumeratorStatus.Completed:
        raise ValueError(f"Перечисление таутомеров прервано: {forms.status}, найдено {len(forms)}")
    best = enumerator.PickCanonical(forms)
    invalid = Chem.SanitizeMol(best, catchErrors=True) != Chem.SanitizeFlags.SANITIZE_NONE
    if invalid:
        best = _pick_valid_tautomer(enumerator, forms)
    return canonical_smiles(parse_smiles(canonical_smiles(best))), len(forms), invalid


def get_grouping_parent(smiles: str) -> str:
    parent, _, _ = _grouping_parent(parse_smiles(smiles))
    return parent


def inspect_unresolved_scaffold(smiles: str) -> dict:
    mol = parse_smiles(smiles)
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    parent = charge_parent(mol)
    if not scaffold.GetNumAtoms() or not parent.GetRingInfo().NumRings():
        raise ValueError("Исключение для одиночной группы требует цикла в исходной и родительской структуре")
    return {
        "canonical_smiles": smiles,
        "murcko_scaffold": _scaffold_smiles(scaffold),
        "generic_scaffold": _generic(scaffold),
        "grouping_parent": "",
        "parent_scaffold": "",
        "is_acyclic": False,
        "parent_is_acyclic": False,
        "parent_tautomer_count": None,
        "parent_top_tautomer_invalid": None,
        "parent_status": "unresolved_singleton",
    }


def inspect_scaffold(smiles: str) -> dict:
    mol = parse_smiles(smiles)
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    murcko = _scaffold_smiles(scaffold)
    parent, tautomer_count, top_invalid = _grouping_parent(mol)
    parent_scaffold = get_murcko_scaffold(parent)
    return {
        "canonical_smiles": canonical_smiles(mol),
        "murcko_scaffold": murcko,
        "generic_scaffold": _generic(scaffold),
        "grouping_parent": parent,
        "parent_scaffold": parent_scaffold,
        "is_acyclic": not murcko,
        "parent_is_acyclic": not parent_scaffold,
        "parent_tautomer_count": tautomer_count,
        "parent_top_tautomer_invalid": top_invalid,
        "parent_status": "completed",
    }
