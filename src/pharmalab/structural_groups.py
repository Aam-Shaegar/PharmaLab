from numbers import Real

import numpy as np
import pandas as pd
from rdkit import DataStructs
from rdkit.Chem import rdFingerprintGenerator

from .features import source_row_ids
from .molecules import parse_smiles
from .scaffolds import inspect_scaffold, inspect_unresolved_scaffold
from .singleton_proof import registered_singleton, verify_singletons
from .union_find import UnionFind


_CHEMISTRY = (
    "canonical_smiles", "murcko_scaffold", "generic_scaffold", "grouping_parent",
    "parent_scaffold", "is_acyclic", "parent_is_acyclic", "parent_tautomer_count", "parent_top_tautomer_invalid",
    "parent_status",
)
_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(
    radius=2, fpSize=2048, includeChirality=False, countSimulation=False, useBondTypes=True,
)
_GROUPING_POLICY = {
    "scaffold_include_chirality": False, "group_by_parent": True, "group_by_parent_scaffold": True,
    "canonicalize_parent_tautomers": True, "similarity_fingerprint_radius": 2,
    "similarity_fingerprint_size": 2048, "similarity_fingerprint_include_chirality": False,
}


class ScaffoldMetadataError(ValueError):
    def __init__(self, row_id: int, smiles: str, reason: str):
        self.row_id = row_id
        self.smiles = smiles
        super().__init__(f"Не удалось обработать row_id={row_id}, SMILES={smiles!r}: {reason}")


def build_scaffold_metadata(df: pd.DataFrame, config: dict | None = None) -> pd.DataFrame:
    ids = source_row_ids(df)
    if len(ids) and int(ids.max()) > np.iinfo(np.int64).max:
        raise ValueError("row_id превышает диапазон int64")
    entry = registered_singleton(df.assign(row_id=ids), config or {})
    rows = []
    for row_id, smiles in zip(ids, df["canonical_smiles"], strict=True):
        try:
            info = (inspect_unresolved_scaffold(smiles) if entry is not None and entry["row_id"] == row_id
                    else inspect_scaffold(smiles))
        except (ValueError, RuntimeError) as exc:
            raise ScaffoldMetadataError(row_id, smiles, str(exc)) from exc
        rows.append({"row_id": row_id, **info, "canonical_smiles": smiles})
    metadata = pd.DataFrame(rows, columns=["row_id", *_CHEMISTRY])
    if "ID" in df:
        metadata["ID"] = df["ID"].to_numpy()
    return metadata.sort_values("row_id", ignore_index=True)


def grouping_fingerprint(smiles: str):
    return _GENERATOR.GetFingerprint(parse_smiles(smiles))


def cluster_acyclic_molecules(df: pd.DataFrame, threshold: float = 0.8) -> list[list[int]]:
    if isinstance(threshold, bool) or not isinstance(threshold, Real) or not 0 <= threshold <= 1:
        raise ValueError("Порог сходства должен быть числом от 0 до 1")
    ids = source_row_ids(df)
    flags = df["parent_is_acyclic"]
    unknown = df["grouping_parent"].isna() | df["grouping_parent"].eq("")
    unresolved = df["parent_status"].eq("unresolved_singleton") if "parent_status" in df else pd.Series(False, index=df.index)
    if len(df) and (not pd.api.types.is_bool_dtype(flags) or flags.isna().any()
                    or not unknown.eq(unresolved).all() or flags[unresolved].any()):
        raise ValueError("У каждой структуры должен быть родитель и признак ацикличности")
    acyclic = df.assign(row_id=ids).loc[flags, ["row_id", "grouping_parent"]]
    by_parent = acyclic.groupby("grouping_parent", sort=True)["row_id"].agg(list)
    fingerprints = [grouping_fingerprint(parent) for parent in by_parent.index]
    groups = UnionFind(len(fingerprints))
    for i, fingerprint in enumerate(fingerprints):
        similarities = DataStructs.BulkTanimotoSimilarity(fingerprint, fingerprints[:i])
        for j, similarity in enumerate(similarities):
            if similarity >= threshold:
                groups.union(i, j)
    parent_rows = by_parent.tolist()
    clusters = [sorted(row for i in group for row in parent_rows[i]) for group in groups.get_components()]
    return sorted(clusters)


def build_structural_groups(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    return group_scaffold_metadata(build_scaffold_metadata(df, config), config)


def group_scaffold_metadata(metadata: pd.DataFrame, config: dict) -> pd.DataFrame:
    for key, expected in _GROUPING_POLICY.items():
        value = config.get(key, expected)
        if type(value) is not type(expected) or value != expected:
            raise ValueError(f"Политика группировки требует {key}={expected!r}")
    if "parent_status" not in metadata:
        metadata = metadata.assign(parent_status="completed")
    columns = ["row_id", "ID", *_CHEMISTRY] if "ID" in metadata else ["row_id", *_CHEMISTRY]
    metadata = metadata.loc[:, columns].sort_values("row_id", ignore_index=True)
    source_row_ids(metadata)
    metadata["parent_tautomer_count"] = pd.to_numeric(metadata["parent_tautomer_count"].replace("", pd.NA)).astype("Int64")
    metadata["parent_top_tautomer_invalid"] = metadata["parent_top_tautomer_invalid"].replace({
        "True": True, "False": False, "": pd.NA,
    }).astype("boolean")
    evidence = verify_singletons(metadata, config)
    completed = metadata["parent_status"].eq("completed")
    groups = UnionFind(len(metadata))
    for field in ("grouping_parent", "murcko_scaffold", "parent_scaffold"):
        seen = {}
        for i, key in metadata.loc[completed, field].items():
            if key:
                groups.union(i, seen.setdefault(key, i))

    ids = metadata["row_id"].tolist()
    positions = {row_id: i for i, row_id in enumerate(ids)}
    for cluster in cluster_acyclic_molecules(metadata, config["acyclic_similarity_threshold"]):
        for row_id in cluster[1:]:
            groups.union(positions[cluster[0]], positions[row_id])

    group_ids = np.empty(len(metadata), dtype=np.int64)
    for component in groups.get_components():
        group_ids[component] = min(ids[i] for i in component)
    metadata["structural_group_id"] = group_ids
    metadata["parent_group_id"] = metadata["row_id"].copy()
    parents = metadata.loc[completed].groupby("grouping_parent")["row_id"].transform("min")
    metadata.loc[completed, "parent_group_id"] = parents
    metadata.attrs["singleton_evidence"] = evidence
    return metadata
