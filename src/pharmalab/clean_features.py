import numpy as np
import pandas as pd

from .cleaning import ReasonCode
from .features import FEATURE_NAMES, calculate_descriptors
from .fingerprints import MORGAN_CONFIG, calculate_fingerprint
from .molecules import parse_smiles


def build_feature_arrays(candidates: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, np.ndarray], pd.DataFrame]:
    width = MORGAN_CONFIG["fingerprint_size"]
    descriptors = np.empty((len(candidates), len(FEATURE_NAMES)), dtype=np.float64)
    fingerprints = np.empty((len(candidates), width), dtype=np.uint8)
    positions = []
    errors = []

    for position, (row_id, smiles) in enumerate(
        candidates[["row_id", "canonical_smiles"]].itertuples(index=False, name=None)
    ):
        mol = parse_smiles(smiles)
        try:
            values = calculate_descriptors(mol)
            vector = np.array([values[name] for name in FEATURE_NAMES], dtype=np.float64)
            if vector.shape != (len(FEATURE_NAMES),) or not np.isfinite(vector).all():
                raise ValueError("Неверная размерность или неконечный дескриптор")
        except (ValueError, RuntimeError, ArithmeticError) as exc:
            errors.append((row_id, smiles, ReasonCode.DESCRIPTOR_ERROR.value, str(exc)))
            continue
        try:
            bits = calculate_fingerprint(mol)
            if bits.shape != (width,) or bits.dtype != np.uint8 or np.any(bits > 1):
                raise ValueError("Неверная размерность, тип или значение битов Morgan")
        except (ValueError, RuntimeError) as exc:
            errors.append((row_id, smiles, ReasonCode.FINGERPRINT_ERROR.value, str(exc)))
            continue
        descriptors[len(positions)] = vector
        fingerprints[len(positions)] = bits
        positions.append(position)

    clean = candidates.iloc[positions].reset_index(drop=True)
    arrays = {
        "row_ids": clean["row_id"].to_numpy(dtype=np.int64),
        "X_descriptors": descriptors[:len(clean)],
        "X_morgan": fingerprints[:len(clean)],
        "y": clean["Solubility"].to_numpy(dtype=np.float64),
    }
    errors = pd.DataFrame(errors, columns=["row_id", "canonical_smiles", "reason_code", "detail"])
    return clean, arrays, errors
