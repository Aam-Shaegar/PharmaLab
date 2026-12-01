import numpy as np
from rdkit import Chem

from .atom_features import one_hot_encode


BOND_TYPES = ("SINGLE", "DOUBLE", "TRIPLE", "AROMATIC", "OTHER")
BOND_STEREO = ("NONE", "ANY", "E", "Z", "CIS", "TRANS", "OTHER")
BOND_CATEGORIES = {"type": BOND_TYPES, "stereo": BOND_STEREO}
BOND_STEREO_SLICE = slice(7, 14)
EDGE_FEATURE_DIM = 14


def bond_categories(bond: Chem.Bond) -> dict[str, str]:
    cip = bond.GetProp("_CIPCode") if bond.HasProp("_CIPCode") else None
    stereo = cip if cip in ("E", "Z") else str(bond.GetStereo()).removeprefix("STEREO")
    return {"type": str(bond.GetBondType()), "stereo": stereo}


def encode_bond(bond: Chem.Bond) -> np.ndarray:
    values = bond_categories(bond)
    return np.concatenate((one_hot_encode(values["type"], BOND_TYPES),
                           [bond.GetIsConjugated(), bond.IsInRing()],
                           one_hot_encode(values["stereo"], BOND_STEREO)), dtype=np.float32)


def get_bond_feature_names() -> list[str]:
    return [*(f"type_{value}" for value in BOND_TYPES), "conjugated", "ring", *(f"stereo_{value}" for value in BOND_STEREO)]
