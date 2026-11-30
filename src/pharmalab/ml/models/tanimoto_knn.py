from numbers import Integral, Real

import numpy as np
from rdkit import DataStructs
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted

from ...fingerprints import MORGAN_CONFIG


def _fingerprints(X: np.ndarray) -> list:
    values = np.asarray(X)
    if values.ndim != 2 or values.shape[1] != MORGAN_CONFIG["fingerprint_size"] or not len(values):
        raise ValueError("Ожидается непустая матрица отпечатков шириной 2048 бит")
    if values.dtype.kind not in "buif" or not np.all((values == 0) | (values == 1)):
        raise ValueError("Бинарные отпечатки могут содержать только 0 и 1")
    bits = np.packbits(values.astype(np.uint8, copy=False), axis=1, bitorder="little")
    return [DataStructs.CreateFromBinaryText(row.tobytes()) for row in bits]


class TanimotoKNNRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, n_neighbors: int = 5, similarity_power: float = 1.0):
        self.n_neighbors = n_neighbors
        self.similarity_power = similarity_power

    def fit(self, X: np.ndarray, y: np.ndarray):
        fps = _fingerprints(X)
        labels = np.asarray(y)
        if labels.dtype.kind not in "iuf" or labels.shape != (len(fps),) or not np.isfinite(labels).all():
            raise ValueError("Для каждого обучающего отпечатка требуется конечное значение LogS")
        if (isinstance(self.n_neighbors, bool) or not isinstance(self.n_neighbors, Integral)
                or not 1 <= self.n_neighbors <= len(fps)):
            raise ValueError("Число соседей должно лежать между 1 и размером обучающей выборки")
        if (isinstance(self.similarity_power, bool) or not isinstance(self.similarity_power, Real)
                or not np.isfinite(self.similarity_power) or self.similarity_power < 0):
            raise ValueError("Степень сходства должна быть конечной и неотрицательной")
        self.fingerprints_ = fps
        self.empty_fingerprints_ = np.flatnonzero([fp.GetNumOnBits() == 0 for fp in fps])
        self.y_ = labels.astype(np.float64, copy=True)
        self.median_ = float(np.median(self.y_))
        self.n_features_in_ = MORGAN_CONFIG["fingerprint_size"]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, "fingerprints_")
        fps = _fingerprints(X)
        predictions = np.empty(len(fps), dtype=np.float64)
        k = self.n_neighbors
        for i, fingerprint in enumerate(fps):
            values = np.asarray(DataStructs.BulkTanimotoSimilarity(fingerprint, self.fingerprints_))
            if not fingerprint.GetNumOnBits():
                values[self.empty_fingerprints_] = 1.0
            maximum = values.max()
            if maximum == 0:
                predictions[i] = self.median_
                continue
            cutoff = np.partition(values, -k)[-k]
            higher = np.flatnonzero(values > cutoff)
            ties = np.flatnonzero(values == cutoff)[:k - len(higher)]
            neighbors = np.concatenate((higher, ties))
            weights = (values[neighbors] / maximum) ** self.similarity_power
            predictions[i] = np.average(self.y_[neighbors], weights=weights)
        return predictions
