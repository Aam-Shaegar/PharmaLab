import numpy as np
from sklearn.model_selection import GroupKFold


def _identifiers(row_ids, group_ids):
    rows, groups = np.asarray(row_ids), np.asarray(group_ids)
    if (rows.ndim != 1 or not rows.size or groups.shape != rows.shape or rows.dtype.kind not in "iu"
            or groups.dtype.kind not in "iu" or np.any(rows < 0) or np.any(groups < 0)
            or np.unique(rows).size != rows.size):
        raise ValueError("Ожидаются уникальные row_id и соответствующие им структурные группы")
    return rows, groups


def validate_cv_folds(folds: list, row_ids: np.ndarray, group_ids: np.ndarray) -> None:
    rows, groups = _identifiers(row_ids, group_ids)
    if len(folds) < 2:
        raise ValueError("Требуются хотя бы два фолда")
    positions = np.arange(len(rows))
    coverage = np.zeros(len(rows), dtype=np.int64)
    for training, held_out in folds:
        training, held_out = np.asarray(training), np.asarray(held_out)
        for part in (training, held_out):
            if (part.ndim != 1 or part.dtype.kind not in "iu" or not len(part)
                    or np.any(part < 0) or np.any(part >= len(rows))):
                raise ValueError("Некорректные индексы фолда")
        if not np.array_equal(np.sort(np.concatenate([training, held_out])), positions):
            raise ValueError("Части фолда должны покрывать весь Train без повторов")
        if np.intersect1d(groups[training], groups[held_out]).size:
            raise ValueError("Структурная группа пересекает границу фолда")
        coverage[held_out] += 1
    if not np.all(coverage == 1):
        raise ValueError("Каждая запись Train должна получить ровно один OOF-прогноз")


def build_cv_folds(row_ids: np.ndarray, group_ids: np.ndarray, n_splits: int = 3) -> list:
    rows, groups = _identifiers(row_ids, group_ids)
    splitter = GroupKFold(n_splits=n_splits, shuffle=False)
    folds = list(splitter.split(rows, groups=groups))
    validate_cv_folds(folds, rows, groups)
    return folds
