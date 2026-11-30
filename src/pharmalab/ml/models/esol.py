from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted, validate_data

from ...features import source_row_ids
from ...molecules import parse_smiles


ESOL_FEATURE_NAMES = ("MolLogP", "MolWt", "NumRotatableBonds", "AromaticProportion")
_ESOL_COEFFICIENTS = (-0.63, -0.0062, 0.066, -0.74)


def _from_mol(mol: Chem.Mol) -> np.ndarray:
    heavy_count = mol.GetNumHeavyAtoms()
    aromatic_count = sum(atom.GetIsAromatic() and atom.GetAtomicNum() > 1 for atom in mol.GetAtoms())
    rotatable = rdMolDescriptors.CalcNumRotatableBonds(mol, rdMolDescriptors.NumRotatableBondsOptions.Strict)
    return np.array([Descriptors.MolLogP(mol), Descriptors.MolWt(mol), rotatable,
                     aromatic_count / heavy_count if heavy_count else 0.0], dtype=np.float64)


def extract_esol_features(smiles: str) -> np.ndarray:
    return _from_mol(parse_smiles(smiles))


def predict_esol_fixed(X: np.ndarray) -> np.ndarray:
    values = np.asarray(X)
    if values.ndim != 2 or values.shape[1] != len(ESOL_FEATURE_NAMES) or values.dtype.kind not in "iuf":
        raise ValueError("Для ESOL нужна числовая матрица с четырьмя столбцами")
    if not np.isfinite(values).all():
        raise ValueError("Признаки ESOL должны быть конечными числами")
    return 0.16 + values @ _ESOL_COEFFICIENTS


class ESOLFixedRegressor(RegressorMixin, BaseEstimator):
    def fit(self, X, y):
        X, _ = validate_data(self, X, y, dtype=np.float64)
        if X.shape[1] != len(ESOL_FEATURE_NAMES):
            raise ValueError("Для ESOL нужны четыре признака")
        self.is_fitted_ = True
        return self

    def predict(self, X):
        check_is_fitted(self, "is_fitted_")
        return predict_esol_fixed(validate_data(self, X, reset=False, dtype=np.float64))


def build_esol_archive(clean: pd.DataFrame, path: Path) -> np.ndarray:
    path = Path(path)
    if not {"row_id", "canonical_smiles"}.issubset(clean.columns):
        raise ValueError("Для расчёта ESOL необходимы row_id и canonical_smiles")
    row_ids = source_row_ids(clean).to_numpy(dtype=np.int64)
    order = np.argsort(row_ids)
    row_ids = row_ids[order]
    molecules = clean["canonical_smiles"].iloc[order]
    features = np.empty((len(molecules), len(ESOL_FEATURE_NAMES)), dtype=np.float64)
    no_heavy_atoms = []
    for i, smiles in enumerate(molecules):
        mol = parse_smiles(smiles)
        features[i] = _from_mol(mol)
        if not mol.GetNumHeavyAtoms():
            no_heavy_atoms.append(row_ids[i])
    if not np.isfinite(features).all():
        raise ValueError("Расчёт признаков ESOL дал NaN или Inf")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        draft = Path(tmp) / path.name
        with draft.open("wb") as stream:
            np.savez_compressed(stream, row_ids=row_ids, X_esol=features)
        exceptions = Path(tmp) / "esol_domain_exceptions.csv"
        pd.DataFrame({"row_id": no_heavy_atoms, "reason": "no_heavy_atoms"}).to_csv(exceptions, index=False)
        exceptions.replace(path.parent / exceptions.name)
        draft.replace(path)
    return np.asarray(no_heavy_atoms, dtype=np.int64)
