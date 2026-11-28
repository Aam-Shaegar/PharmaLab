import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from .features import FEATURE_NAMES, source_row_ids
from .fingerprints import MORGAN_CONFIG


class FeatureSets(NamedTuple):
    row_ids: np.ndarray
    descriptors: np.ndarray
    morgan: np.ndarray
    combined: np.ndarray
    target: np.ndarray


def align_feature_sets(
    descriptors: pd.DataFrame, matrix: np.ndarray, row_ids: np.ndarray
) -> FeatureSets:
    if "row_id" not in descriptors:
        raise ValueError("Таблице дескрипторов требуется столбец row_id")
    if row_ids.ndim != 1 or row_ids.dtype != np.int64:
        raise ValueError("Ожидается одномерный массив row_ids типа int64")
    if matrix.shape != (len(row_ids), MORGAN_CONFIG["fingerprint_size"]) or matrix.dtype != np.uint8:
        raise ValueError("Неверная форма или тип матрицы Morgan")
    if np.any(matrix > 1):
        raise ValueError("Матрица Morgan содержит значения вне диапазона 0 и 1")
    fp_index = pd.Index(row_ids)
    if not fp_index.is_unique or (row_ids < 0).any():
        raise ValueError("row_ids должны быть уникальными неотрицательными числами")
    descriptor_index = source_row_ids(descriptors)
    shared = fp_index.intersection(descriptor_index, sort=True)
    aligned = descriptors.iloc[descriptor_index.get_indexer(shared)]
    a = aligned.loc[:, list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    y = aligned["Solubility"].to_numpy(dtype=np.float64)
    if not np.isfinite(a).all() or not np.isfinite(y).all():
        raise ValueError("Дескрипторы и Solubility должны быть конечными числами")
    b = matrix[fp_index.get_indexer(shared)]
    c = np.concatenate((a, b), axis=1, dtype=np.float64)
    return FeatureSets(shared.to_numpy(dtype=np.int64), a, b, c, y)


def load_feature_sets(interim: Path) -> FeatureSets:
    feature_info = json.loads((interim / "feature_manifest.json").read_text(encoding="utf-8"))
    fp_info = json.loads((interim / "fingerprint_manifest.json").read_text(encoding="utf-8"))
    if feature_info["source_sha256"] != fp_info["source_sha256"]:
        raise ValueError("Дескрипторы и отпечатки построены из разных наборов данных")
    if feature_info["feature_names"] != list(FEATURE_NAMES) or any(
        fp_info[key] != value for key, value in MORGAN_CONFIG.items()
    ):
        raise ValueError("Схема сохранённых признаков отличается от ожидаемой")
    descriptors = pd.read_csv(interim / "descriptors.csv")
    with np.load(interim / "fingerprints.npz", allow_pickle=False) as archive:
        matrix, row_ids = archive["X_morgan"], archive["row_ids"]
    if len(descriptors) != feature_info["successful_rows"] or len(matrix) != fp_info["successful_rows"]:
        raise ValueError("Число строк в файлах признаков отличается от манифеста")
    sets = align_feature_sets(descriptors, matrix, row_ids)
    if len(sets.row_ids) != fp_info["aligned_rows"]:
        raise ValueError("Число общих row_id отличается от манифеста")
    return sets
