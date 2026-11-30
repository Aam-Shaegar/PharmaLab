from numbers import Integral

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from ..dl.preprocessing import _matrix
from ..features import FEATURE_NAMES
from ..fingerprints import MORGAN_CONFIG


MORGAN_NAMES = tuple(f"morgan_{i}" for i in range(MORGAN_CONFIG["fingerprint_size"]))
FEATURES = {
    "descriptors": FEATURE_NAMES,
    "morgan": MORGAN_NAMES,
    "combined": (*FEATURE_NAMES, *MORGAN_NAMES),
}


class MolecularFeatureSelector(TransformerMixin, BaseEstimator):
    def __init__(self, feature_set: str, remove_constant: bool = True, correlation_threshold: float | None = None,
                 min_fingerprint_occurrences: int = 1):
        self.feature_set = feature_set
        self.remove_constant = remove_constant
        self.correlation_threshold = correlation_threshold
        self.min_fingerprint_occurrences = min_fingerprint_occurrences

    def _check_input(self, X):
        names = FEATURES.get(self.feature_set, ())
        if isinstance(X, pd.DataFrame) and tuple(X.columns) != tuple(names):
            raise ValueError("Порядок столбцов расходится с контрактом признаков")
        return _matrix(X, self.feature_set)

    def fit(self, X, y=None):
        values = self._check_input(X)
        if (not isinstance(self.min_fingerprint_occurrences, Integral) or self.min_fingerprint_occurrences < 1
                or self.correlation_threshold is not None and not 0 < self.correlation_threshold <= 1):
            raise ValueError("Некорректный порог отбора признаков")
        self.n_features_in_ = values.shape[1]
        self.feature_names_in_ = np.array(FEATURES[self.feature_set], dtype=object)
        reasons = {}
        if self.remove_constant:
            reasons = {int(i): "constant" for i in np.flatnonzero(values.min(axis=0) == values.max(axis=0))}
        descriptors = 0 if self.feature_set == "morgan" else len(FEATURE_NAMES)
        if self.correlation_threshold is not None and descriptors:
            rho = pd.DataFrame(values[:, :descriptors]).corr(method="spearman").abs().to_numpy()
            retained = []
            for i in range(descriptors):
                if i in reasons:
                    continue
                redundant = [j for j in retained if rho[i, j] >= self.correlation_threshold]
                if redundant:
                    reasons[i] = f"correlated_with_{self.feature_names_in_[redundant[0]]}"
                else:
                    retained.append(i)
        if self.min_fingerprint_occurrences > 1 and self.feature_set != "descriptors":
            count = np.count_nonzero(values[:, descriptors:], axis=0)
            for bit in np.flatnonzero(count < self.min_fingerprint_occurrences):
                reasons.setdefault(descriptors + int(bit), "rare_fingerprint_bit")
        self.support_ = np.ones(self.n_features_in_, dtype=bool)
        self.support_[list(reasons)] = False
        if not self.support_.any():
            raise ValueError("Политика отбора исключила все признаки")
        self.selected_feature_names_ = self.feature_names_in_[self.support_]
        self.removed_features_ = {self.feature_names_in_[i]: reasons[i] for i in sorted(reasons)}
        return self

    def transform(self, X):
        check_is_fitted(self, "support_")
        return self._check_input(X)[:, self.support_]

    def get_support(self):
        check_is_fitted(self, "support_")
        return self.support_.copy()

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "support_")
        if input_features is not None and not np.array_equal(input_features, self.feature_names_in_):
            raise ValueError("Входные признаки отличаются от контракта fit")
        return self.selected_feature_names_.copy()
