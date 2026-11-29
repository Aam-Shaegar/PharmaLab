import json
from itertools import combinations

import numpy as np
import pandas as pd
from rdkit import DataStructs

from .features import source_row_ids
from .schema import PROJECT_ROOT
from .split import METHODS, SPLIT_NAMES
from .structural_groups import grouping_fingerprint, verify_singletons


_SCAFFOLD_FIELDS = {
    "scaffold_overlap": "murcko_scaffold",
    "generic_scaffold_overlap": "generic_scaffold",
    "parent_scaffold_overlap": "parent_scaffold",
}
_IDENTITY_FIELDS = {
    "row_overlap": "row_id",
    "canonical_smiles_overlap": "canonical_smiles",
    "parent_overlap": "grouping_parent",
    "parent_group_overlap": "parent_group_id",
    "structural_group_overlap": "structural_group_id",
}


def _nonempty(values: pd.Series) -> set:
    return set(values.dropna()).difference({""})


def calculate_scaffold_overlap(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    return {name: len(_nonempty(a[column]) & _nonempty(b[column]))
            for name, column in _SCAFFOLD_FIELDS.items()}


def _bit_vectors(fingerprints) -> list:
    result = []
    for vector in fingerprints:
        if not isinstance(vector, DataStructs.ExplicitBitVect):
            bits = np.asarray(vector)
            if bits.ndim != 1 or not bits.size or not np.isin(bits, [0, 1]).all():
                raise ValueError("Ожидается непустой одномерный битовый отпечаток")
            if bits.size % 8 == 0:
                vector = DataStructs.CreateFromBinaryText(np.packbits(bits.astype(np.uint8), bitorder="little").tobytes())
            else:
                vector = DataStructs.ExplicitBitVect(len(bits))
                vector.SetBitsFromList(np.flatnonzero(bits).tolist())
        result.append(vector)
    return result


def calculate_nearest_neighbor_similarity(query_fingerprints: list, reference_fingerprints: list) -> np.ndarray:
    if not len(reference_fingerprints):
        raise ValueError("Для поиска ближайших соседей нужна непустая референтная выборка")
    queries, references = _bit_vectors(query_fingerprints), _bit_vectors(reference_fingerprints)
    widths = {fp.GetNumBits() for fp in [*queries, *references]}
    if len(widths) != 1 or 0 in widths:
        raise ValueError("Длины отпечатков для сравнения должны совпадать и быть положительными")
    return np.fromiter((max(DataStructs.BulkTanimotoSimilarity(fp, references)) for fp in queries),
                       dtype=np.float64, count=len(queries))


def check_parent_metadata(metadata: pd.DataFrame, config: dict | None) -> tuple[pd.DataFrame, list[dict]]:
    data = metadata.copy()
    if "parent_status" not in data:
        data["parent_status"] = "completed"
    for column in ("grouping_parent", "murcko_scaffold", "generic_scaffold", "parent_scaffold"):
        data[column] = data[column].fillna("")
    completed = data["parent_status"].eq("completed")
    if not data["parent_status"].isin(["completed", "unresolved_singleton"]).all():
        raise ValueError("Неизвестный статус родительской структуры")
    if not data["grouping_parent"].ne("").eq(completed).all():
        raise ValueError("Статус родителя расходится с каноническим SMILES")
    for flag, expected in (("is_acyclic", data["murcko_scaffold"].eq("")),
                           ("parent_is_acyclic", completed & data["parent_scaffold"].eq(""))):
        actual = data[flag]
        if not pd.api.types.is_bool_dtype(actual) or actual.isna().any() or not (actual == expected).all():
            raise ValueError(f"Признак {flag} расходится с каркасом или статусом родителя")
    if data.loc[~completed, "parent_scaffold"].ne("").any():
        raise ValueError("У неустановленного родителя указан каркас")
    for column in ("parent_group_id", "structural_group_id"):
        separate = data.loc[~completed, ["row_id", column]]
        if (not separate[column].eq(separate["row_id"]).all()
                or data.loc[completed, column].isin(separate[column]).any()):
            raise ValueError(f"Неустановленная родительская структура должна образовать отдельную группу {column}")
    if config is None:
        config = json.loads((PROJECT_ROOT / "configs" / "split.json").read_text(encoding="utf-8"))
        row_ids = set(data["row_id"])
        config["singleton_exceptions"] = [item for item in config.get("singleton_exceptions", [])
                                          if item["row_id"] in row_ids]
    evidence = verify_singletons(data, config)
    return data, evidence


def _assigned_metadata(assignments: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    if "row_id" not in assignments or "row_id" not in metadata:
        raise ValueError("Для проверки разбиения необходим row_id")
    actual, expected = source_row_ids(assignments), source_row_ids(metadata)
    if not actual.sort_values().equals(expected.sort_values()):
        raise ValueError("Назначения выборок и очищенные записи содержат разные row_id")
    if not assignments["split"].isin(SPLIT_NAMES).all() or set(assignments["split"]) != set(SPLIT_NAMES):
        raise ValueError("Каждая из трёх выборок должна получить записи с допустимым именем")
    left = assignments.set_index("row_id")
    data = metadata.set_index("row_id").loc[left.index].copy()
    for column in ("canonical_smiles", "parent_group_id", "structural_group_id"):
        if data[column].isna().any() or data[column].eq("").any():
            raise ValueError(f"Отсутствует обязательный структурный идентификатор {column}")
    for column in ("canonical_smiles", "parent_group_id", "structural_group_id", "murcko_scaffold"):
        if column in left and not np.array_equal(left[column].fillna(""), data[column]):
            raise ValueError(f"Поле {column} расходится с метаданными структур")
    data["split"] = left["split"]
    return data.reset_index().sort_values("row_id", ignore_index=True)


def audit_assignments(assignments: pd.DataFrame, metadata: pd.DataFrame, method: str, threshold: float) -> dict:
    if method not in METHODS:
        raise ValueError(f"Неизвестный метод разбиения {method}")
    if not 0 <= threshold <= 1:
        raise ValueError("Порог Танимото должен лежать в интервале [0, 1]")
    data = _assigned_metadata(assignments, metadata)
    subsets = {name: data[data["split"].eq(name)] for name in SPLIT_NAMES}
    acyclic = data[data["parent_is_acyclic"]]
    vectors = {parent: grouping_fingerprint(parent) for parent in acyclic["grouping_parent"].unique()}
    parent_vectors = {
        name: [vectors[parent] for parent in acyclic.loc[acyclic["split"].eq(name), "grouping_parent"].unique()]
        for name in SPLIT_NAMES
    }
    pairs = []
    for a, b in combinations(SPLIT_NAMES, 2):
        overlap = calculate_scaffold_overlap(subsets[a], subsets[b])
        overlap.update({name: len(_nonempty(subsets[a][column]) & _nonempty(subsets[b][column]))
                        for name, column in _IDENTITY_FIELDS.items()})
        count = 0
        if parent_vectors[b]:
            for vector in parent_vectors[a]:
                similarities = DataStructs.BulkTanimotoSimilarity(vector, parent_vectors[b])
                count += int(np.count_nonzero(np.asarray(similarities) >= threshold))
        pairs.append({"left": a, "right": b, **overlap, "acyclic_pair_overlap": count,
                      "left_completed_parent_rows": int(subsets[a]["parent_status"].eq("completed").sum()),
                      "right_completed_parent_rows": int(subsets[b]["parent_status"].eq("completed").sum())})
    totals = {field: sum(row[field] for row in pairs)
              for field in (*_SCAFFOLD_FIELDS, *_IDENTITY_FIELDS, "acyclic_pair_overlap")}
    return {**totals, "pairs": pairs}


def generate_split_report(assignments: pd.DataFrame, metadata: pd.DataFrame,
                          method: str = "hybrid_scaffold", threshold: float = 0.8, *, config: dict | None = None) -> dict:
    data, _ = check_parent_metadata(metadata, config)
    return audit_assignments(assignments, data, method, threshold)


def require_isolation(report: dict, method: str) -> None:
    required = ["row_overlap", "canonical_smiles_overlap", "parent_overlap", "parent_group_overlap"]
    if method == "hybrid_scaffold":
        required.extend(["scaffold_overlap", "parent_scaffold_overlap", "structural_group_overlap",
                         "acyclic_pair_overlap"])
    for pair in report["pairs"]:
        violations = {name: pair[name] for name in required if pair[name]}
        if violations:
            raise ValueError(f"Пересечения {method}, {pair['left']} и {pair['right']}: {violations}")


def validate_split(assignments: pd.DataFrame, groups: pd.DataFrame,
                   method: str = "hybrid_scaffold", threshold: float = 0.8, *, config: dict | None = None) -> None:
    require_isolation(generate_split_report(assignments, groups, method, threshold, config=config), method)
