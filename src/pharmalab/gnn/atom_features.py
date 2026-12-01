import numpy as np
from rdkit import Chem


ATOM_ELEMENTS = ("H", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I", "B", "Si", "Na", "K", "Ca", "Mg", "OTHER")
ATOM_DEGREES = (0, 1, 2, 3, 4, 5, 6, "OTHER")
HYDROGEN_COUNTS = (0, 1, 2, 3, 4, "OTHER")
HYBRIDIZATIONS = ("S", "SP", "SP2", "SP3", "SP3D", "SP3D2", "UNSPECIFIED", "OTHER")
CIP_CODES = ("R", "S", "r", "s", "NONE", "OTHER")
ATOM_STEREO_SLICE = slice(45, 51)
NODE_FEATURE_DIM = 52


def one_hot_encode(value, categories: tuple) -> np.ndarray:
    index = categories.index(value) if value in categories else categories.index("OTHER")
    vector = np.zeros(len(categories), dtype=np.float32)
    vector[index] = 1.0
    return vector


def atom_categories(atom: Chem.Atom) -> dict:
    return {
        "element": atom.GetSymbol(),
        "degree": atom.GetDegree(),
        "hydrogens": atom.GetTotalNumHs(includeNeighbors=True),
        "hybridization": str(atom.GetHybridization()),
        "cip": atom.GetProp("_CIPCode") if atom.HasProp("_CIPCode") else "NONE",
    }


ATOM_CATEGORIES = {
    "element": ATOM_ELEMENTS,
    "degree": ATOM_DEGREES,
    "hydrogens": HYDROGEN_COUNTS,
    "hybridization": HYBRIDIZATIONS,
    "cip": CIP_CODES,
}


def encode_atom(atom: Chem.Atom) -> np.ndarray:
    values = atom_categories(atom)
    encoded = {name: one_hot_encode(values[name], choices) for name, choices in ATOM_CATEGORIES.items()}
    return np.concatenate((
        encoded["element"], [atom.GetAtomicNum() / 118], encoded["degree"], encoded["hydrogens"],
        encoded["hybridization"], [atom.GetFormalCharge() / 4, atom.GetIsotope() / 300,
                                   atom.GetMass() / 200, atom.GetIsAromatic(), atom.IsInRing()],
        encoded["cip"], [atom.GetNumRadicalElectrons() / 4],
    ), dtype=np.float32, casting="unsafe")


def get_atom_feature_names() -> list[str]:
    one_hot = {name: [f"{name}_{value}" for value in choices] for name, choices in ATOM_CATEGORIES.items()}
    return [*one_hot["element"], "atomic_number", *one_hot["degree"], *one_hot["hydrogens"],
            *one_hot["hybridization"], "formal_charge", "isotope", "mass", "aromatic", "ring",
            *one_hot["cip"], "radical_electrons"]
