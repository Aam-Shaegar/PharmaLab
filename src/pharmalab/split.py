import hashlib
import math
from fractions import Fraction
from numbers import Integral, Real

import numpy as np
import pandas as pd

from .features import source_row_ids


SPLIT_NAMES = ("train", "validation", "test")
METHODS = ("hybrid_scaffold", "parent_grouped_random")
ASSIGNMENT_COLUMNS = ("row_id", "canonical_smiles", "structural_group_id", "parent_group_id", "murcko_scaffold")


def _fraction(value: Real) -> Fraction:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError("Доли выборок и допуск должны быть конечными действительными числами")
    return Fraction(str(value))


def _assign(groups: pd.DataFrame, group_key: str, ratios: tuple, seed: int, deviation: float) -> pd.DataFrame:
    ratios = tuple(_fraction(ratio) for ratio in ratios)
    deviation = _fraction(deviation)
    if any(ratio <= 0 or ratio >= 1 for ratio in ratios) or not math.isclose(
        sum(ratios), 1, rel_tol=0, abs_tol=1e-12
    ):
        raise ValueError("Доли train, validation и test должны быть положительными и давать в сумме 1")
    if not 0 <= deviation <= 1:
        raise ValueError("Допуск для долей выборок должен лежать в диапазоне [0, 1]")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed должен быть неотрицательным целым числом")
    if not groups.columns.is_unique or not {"row_id", group_key}.issubset(groups):
        raise ValueError(f"Ожидается таблица с уникальными заголовками и столбцами row_id и {group_key}")
    row_ids = source_row_ids(groups)
    if len(row_ids) and row_ids.max() > np.iinfo(np.int64).max:
        raise ValueError("row_id превышает диапазон int64")
    keys = groups[group_key]
    if not pd.api.types.is_integer_dtype(keys.dtype) or keys.hasnans or (keys < 0).any():
        raise ValueError(f"{group_key} должен содержать целые неотрицательные идентификаторы")
    sizes = groups.groupby(group_key, sort=True).size().to_dict()
    if len(sizes) < len(SPLIT_NAMES):
        raise ValueError("Для трёх непустых выборок нужны по меньшей мере три группы")
    if group_key == "structural_group_id":
        order = sorted(sizes, key=lambda key: (
            -sizes[key], hashlib.sha256(f"{seed}:{key}".encode("ascii")).digest(), key
        ))
    else:
        order = np.random.default_rng(seed).permutation(list(sizes)).tolist()

    target_sizes = [ratio * len(groups) for ratio in ratios]
    counts = [0] * len(SPLIT_NAMES)
    assignments = {}
    for index, group_id in enumerate(order):
        empty = [i for i, count in enumerate(counts) if count == 0]
        eligible = empty if len(order) - index == len(empty) else range(len(SPLIT_NAMES))
        split = max(eligible, key=lambda i: target_sizes[i] - counts[i])
        assignments[group_id] = SPLIT_NAMES[split]
        counts[split] += sizes[group_id]
    if any(abs(Fraction(n, len(groups)) - ratio) > deviation for n, ratio in zip(counts, ratios, strict=True)):
        raise ValueError(
            f"Групповое назначение вышло за допуск {float(deviation):g}: "
            f"{dict(zip(SPLIT_NAMES, counts, strict=True))}. Размер крупнейшей группы — {max(sizes.values())}"
        )
    fields = [name for name in ASSIGNMENT_COLUMNS if name in groups]
    result = groups[fields].assign(split=keys.map(assignments))
    return result.sort_values("row_id", ignore_index=True)


def scaffold_split(
    groups: pd.DataFrame, train_ratio: float = 0.8, validation_ratio: float = 0.1,
    test_ratio: float = 0.1, seed: int = 42, *, max_ratio_deviation: float = 0.02,
) -> pd.DataFrame:
    return _assign(groups, "structural_group_id", (train_ratio, validation_ratio, test_ratio), seed, max_ratio_deviation)


def grouped_random_split(
    groups: pd.DataFrame, train_ratio: float = 0.8, validation_ratio: float = 0.1,
    test_ratio: float = 0.1, seed: int = 42, *, max_ratio_deviation: float = 0.02,
) -> pd.DataFrame:
    return _assign(groups, "parent_group_id", (train_ratio, validation_ratio, test_ratio), seed, max_ratio_deviation)
