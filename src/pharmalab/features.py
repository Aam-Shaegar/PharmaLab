from functools import partial

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

from .molecules import canonical_smiles, parse_smiles
from .schema import DESCRIPTOR_COLUMNS


FEATURE_NAMES = DESCRIPTOR_COLUMNS
_CALCULATORS = {name: getattr(Descriptors, name) for name in FEATURE_NAMES}
_CALCULATORS["NumRotatableBonds"] = partial(
    rdMolDescriptors.CalcNumRotatableBonds, strict=rdMolDescriptors.NumRotatableBondsOptions.Strict
)
_OUTPUT_COLUMNS = ("row_id", "ID", "canonical_smiles", "Solubility", *FEATURE_NAMES)
_ERROR_COLUMNS = ("row_id", "ID", "SMILES", "Solubility", "structure_error", "target_error")


def calculate_descriptors(mol: Chem.Mol) -> dict[str, float]:
    if not isinstance(mol, Chem.Mol) or mol.GetNumAtoms() == 0:
        raise ValueError("Ожидается непустая молекула RDKit")
    molecule = Chem.Mol(mol)
    Chem.SanitizeMol(molecule)
    result = {}
    for name, calculate in _CALCULATORS.items():
        try:
            value = float(calculate(molecule))
        except (ValueError, RuntimeError, ArithmeticError) as exc:
            raise ValueError(f"{name}: {exc}") from exc
        result[name] = value
    if not np.isfinite(list(result.values())).all():
        raise ValueError("Вектор дескрипторов содержит NaN или Inf")
    return result


def extract_features(smiles: str) -> np.ndarray:
    descriptors = calculate_descriptors(parse_smiles(smiles))
    return np.fromiter(descriptors.values(), dtype=np.float64, count=len(FEATURE_NAMES))


def source_row_ids(df: pd.DataFrame) -> pd.Index:
    ids = pd.Index(df["row_id"] if "row_id" in df else df.index, name="row_id")
    if len(ids) and (
        not pd.api.types.is_integer_dtype(ids.dtype)
        or ids.hasnans
        or not ids.is_unique
        or ids.min() < 0
    ):
        raise ValueError("row_id должен однозначно задавать целый неотрицательный номер исходной строки")
    return ids


def extract_dataset_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = df[["ID", "SMILES", "Solubility"]]
    row_ids = source_row_ids(df)
    successful, failed = [], []
    for row_id, (identifier, smiles, value) in zip(row_ids, rows.itertuples(index=False, name=None), strict=True):
        try:
            target = np.nan if isinstance(value, (bool, np.bool_, complex, np.complexfloating)) else float(value)
        except (ValueError, TypeError, OverflowError):
            target = np.nan
        target_error = "" if np.isfinite(target) else "Solubility должен быть конечным действительным числом"
        try:
            mol = parse_smiles(smiles)
            canonical = canonical_smiles(mol)
            descriptors = calculate_descriptors(mol)
        except (ValueError, RuntimeError) as exc:
            failed.append((row_id, identifier, smiles, value, str(exc), target_error))
            continue
        if target_error:
            failed.append((row_id, identifier, smiles, value, "", target_error))
        else:
            successful.append((row_id, identifier, canonical, target, *descriptors.values()))

    return (
        pd.DataFrame(successful, columns=_OUTPUT_COLUMNS),
        pd.DataFrame(failed, columns=_ERROR_COLUMNS),
    )
