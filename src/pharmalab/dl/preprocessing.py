from dataclasses import dataclass

import numpy as np
from sklearn.preprocessing import StandardScaler

from ..features import FEATURE_NAMES
from ..fingerprints import MORGAN_CONFIG


_DESCRIPTORS = len(FEATURE_NAMES)
_MORGAN = MORGAN_CONFIG["fingerprint_size"]
FEATURE_WIDTHS = {"descriptors": _DESCRIPTORS, "morgan": _MORGAN, "combined": _DESCRIPTORS + _MORGAN}


@dataclass(frozen=True)
class FeaturePreprocessor:
    feature_set: str
    scaler: StandardScaler | None

    def __post_init__(self):
        if self.feature_set not in FEATURE_WIDTHS or (self.feature_set == "morgan") != (self.scaler is None):
            raise ValueError("Scaler должен соответствовать представлению молекулы")


def _matrix(X, feature_set):
    x = np.asarray(X)
    if feature_set not in FEATURE_WIDTHS:
        raise ValueError(f"Неизвестное представление: {feature_set}")
    if (x.ndim != 2 or not len(x) or x.shape[1] != FEATURE_WIDTHS[feature_set]
            or x.dtype.kind not in "iuf" or not np.isfinite(x).all()):
        raise ValueError(f"Некорректная матрица признаков {feature_set}")
    if feature_set != "descriptors":
        bits = x[:, -_MORGAN:]
        if np.any((bits != 0) & (bits != 1)):
            raise ValueError("Отпечаток Morgan должен содержать бинарные значения")
    return x


def fit_preprocessor(X_train: np.ndarray, feature_set: str) -> FeaturePreprocessor:
    x = _matrix(X_train, feature_set)
    scaler = None if feature_set == "morgan" else StandardScaler().fit(x[:, :_DESCRIPTORS])
    return FeaturePreprocessor(feature_set, scaler)


def transform_features(X: np.ndarray, preprocessor: FeaturePreprocessor) -> np.ndarray:
    x = _matrix(X, preprocessor.feature_set)
    result = np.empty(x.shape, dtype=np.float32)
    if preprocessor.scaler is not None:
        result[:, :_DESCRIPTORS] = preprocessor.scaler.transform(x[:, :_DESCRIPTORS])
    if preprocessor.feature_set != "descriptors":
        result[:, -_MORGAN:] = x[:, -_MORGAN:]
    if not np.isfinite(result).all():
        raise ValueError("Преобразование дало неконечные признаки в float32")
    return result
