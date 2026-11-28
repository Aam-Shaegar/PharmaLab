from types import MappingProxyType

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from .molecules import parse_smiles
from .schema import DESCRIPTOR_COLUMNS


MORGAN_CONFIG = MappingProxyType({
    "schema_version": "1.0",
    "algorithm": "Morgan",
    "radius": 2,
    "fingerprint_size": 2048,
    "include_chirality": True,
    "use_bond_types": True,
    "include_ring_membership": True,
    "include_redundant_environments": False,
    "count_simulation": False,
    "dtype": "uint8",
})

_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(
    radius=MORGAN_CONFIG["radius"],
    fpSize=MORGAN_CONFIG["fingerprint_size"],
    includeChirality=MORGAN_CONFIG["include_chirality"],
    useBondTypes=MORGAN_CONFIG["use_bond_types"],
    includeRingMembership=MORGAN_CONFIG["include_ring_membership"],
    includeRedundantEnvironments=MORGAN_CONFIG["include_redundant_environments"],
    countSimulation=MORGAN_CONFIG["count_simulation"],
)


def calculate_fingerprint(mol: Chem.Mol) -> np.ndarray:
    if not isinstance(mol, Chem.Mol) or mol.GetNumAtoms() == 0:
        raise ValueError("Ожидается непустая молекула RDKit")
    molecule = Chem.Mol(mol)
    Chem.SanitizeMol(molecule)
    return _GENERATOR.GetFingerprintAsNumPy(molecule)


def extract_fingerprint(smiles: str) -> np.ndarray:
    return calculate_fingerprint(parse_smiles(smiles))


def _binary_vector(values: np.ndarray) -> np.ndarray:
    vector = np.asarray(values)
    if vector.ndim != 1 or vector.dtype.kind not in "buif":
        raise ValueError("Ожидается одномерный числовой или логический вектор")
    if not np.all((vector == 0) | (vector == 1)):
        raise ValueError("Fingerprint должен содержать только 0 и 1")
    return vector


def tanimoto_similarity(a: np.ndarray, b: np.ndarray) -> float:
    left = _binary_vector(a)
    right = _binary_vector(b)
    if left.shape != right.shape:
        raise ValueError("Длины сравниваемых векторов должны совпадать")
    union = np.count_nonzero(np.logical_or(left, right))
    if union == 0:
        return 1.0
    return np.count_nonzero(np.logical_and(left, right)) / union


def combine_features(descriptors: np.ndarray, fingerprint: np.ndarray) -> np.ndarray:
    values = np.asarray(descriptors)
    if values.shape != (len(DESCRIPTOR_COLUMNS),) or values.dtype.kind not in "uif":
        raise ValueError("Ожидается вектор из 17 действительных дескрипторов")
    with np.errstate(over="ignore"):
        values = values.astype(np.float64, copy=False)
    if not np.isfinite(values).all():
        raise ValueError("Дескрипторы должны иметь конечные значения float64")
    bits = _binary_vector(fingerprint)
    if bits.size != MORGAN_CONFIG["fingerprint_size"]:
        raise ValueError("Ожидается Morgan fingerprint длиной 2048 битов")
    return np.concatenate((values, bits), dtype=np.float64)
