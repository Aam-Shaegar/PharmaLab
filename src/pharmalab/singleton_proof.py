import hashlib
from collections import deque

import pandas as pd
from rdkit import Chem

from .molecules import parse_smiles
from .scaffolds import charge_parent, get_murcko_scaffold


def registered_singleton(data: pd.DataFrame, config: dict) -> dict | None:
    registered = config.get("singleton_exceptions", [])
    if registered == []:
        return None
    if config.get("split_version") != "1.1" or not isinstance(registered, list) or len(registered) != 1:
        raise ValueError("Протокол 1.1 допускает одно явно зарегистрированное исключение")
    entry = registered[0]
    if (not isinstance(entry, dict) or set(entry) != {"row_id", "id", "canonical_smiles_sha256"}
            or type(entry["row_id"]) is not int or entry["row_id"] < 0 or "ID" not in data):
        raise ValueError("Для идентификации исключения требуются row_id, ID и SHA-256 канонического SMILES")
    matched = data.loc[data["row_id"] == entry["row_id"]]
    if len(matched) != 1:
        raise ValueError("Зарегистрированная одиночная запись должна присутствовать в выборке ровно один раз")
    row = matched.iloc[0]
    if not isinstance(row["canonical_smiles"], str):
        raise ValueError("Для проверки SHA-256 одиночной записи требуется канонический SMILES")
    digest = hashlib.sha256(row["canonical_smiles"].encode("utf-8")).hexdigest()
    if pd.isna(row["ID"]) or row["ID"] != entry["id"] or digest != entry["canonical_smiles_sha256"]:
        raise ValueError("ID или SHA-256 зарегистрированной одиночной структуры расходится с конфигурацией")
    return entry


def _heavy_graph(mol: Chem.Mol) -> dict[int, set[int]]:
    graph = {atom.GetIdx(): set() for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1}
    for bond in mol.GetBonds():
        left, right = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if left in graph and right in graph:
            graph[left].add(right)
            graph[right].add(left)
    return graph


def _remove_leaves(graph: dict[int, set[int]]) -> dict[int, set[int]]:
    core = {i: neighbors.copy() for i, neighbors in graph.items()}
    leaves = deque(i for i in core if len(core[i]) < 2)
    while leaves:
        i = leaves.popleft()
        for neighbor in core.pop(i, ()):
            core[neighbor].remove(i)
            if len(core[neighbor]) == 1:
                leaves.append(neighbor)
    return core


def _unlabelled_key(graph: dict[int, set[int]]) -> str:
    mol = Chem.RWMol()
    indices = {}
    for i in graph:
        atom = Chem.Atom(6)
        atom.SetNoImplicit(True)
        indices[i] = mol.AddAtom(atom)
    for i, neighbors in graph.items():
        for neighbor in neighbors:
            if i < neighbor:
                mol.AddBond(indices[i], indices[neighbor], Chem.BondType.SINGLE)
    mol.UpdatePropertyCache(strict=False)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)


def _missing(value) -> bool:
    return bool(pd.isna(value)) or value == ""


def verify_singletons(metadata: pd.DataFrame, config: dict) -> list[dict]:
    entry = registered_singleton(metadata, config)
    if "parent_status" in metadata:
        statuses = metadata["parent_status"].fillna("")
    else:
        statuses = pd.Series("completed", index=metadata.index)
    completed = statuses.eq("completed").fillna(False)
    if metadata.loc[completed, "grouping_parent"].map(_missing).any():
        raise ValueError("Завершённой записи требуется установленная родительская форма")
    if entry is None:
        if not completed.all():
            raise ValueError("Незарегистрированная запись с неустановленным родителем")
        return []
    expected = metadata["row_id"].eq(entry["row_id"])
    if not completed.eq(~expected).all() or statuses.loc[expected].iloc[0] != "unresolved_singleton":
        raise ValueError("Статус родительской формы расходится с зарегистрированной одиночной записью")
    row = metadata.loc[expected].iloc[0]
    if not (all(_missing(row[c]) for c in (
            "grouping_parent", "parent_scaffold", "parent_tautomer_count", "parent_top_tautomer_invalid",
    )) and not row["is_acyclic"] and not row["parent_is_acyclic"]):
        raise ValueError("Некорректные поля записи с неустановленным родителем")
    others = metadata.loc[completed]
    scaffold = get_murcko_scaffold(row["canonical_smiles"])
    if not scaffold or scaffold != row["murcko_scaffold"]:
        raise ValueError("Исходный каркас одиночной структуры пуст или расходится со SMILES")
    full = _heavy_graph(charge_parent(parse_smiles(row["canonical_smiles"])))
    core = _remove_leaves(full)
    if not core:
        raise ValueError("Не удалось подтвердить циклическое ядро одиночной структуры")
    whole_key, core_key = _unlabelled_key(full), _unlabelled_key(core)
    whole_matches = core_matches = 0
    frequencies = others["grouping_parent"].value_counts()
    for parent, count in frequencies.items():
        graph = _heavy_graph(parse_smiles(parent))
        if len(graph) == len(full) and _unlabelled_key(graph) == whole_key:
            whole_matches += int(count)
        if len(graph) >= len(core):
            parent_core = _remove_leaves(graph)
            if len(parent_core) == len(core) and _unlabelled_key(parent_core) == core_key:
                core_matches += int(count)
    raw_matches = int(others["murcko_scaffold"].eq(scaffold).sum())
    if raw_matches or whole_matches or core_matches:
        raise ValueError(
            f"Одиночная группа row_id={entry['row_id']} не подтверждена: исходный каркас {raw_matches}, "
            f"родительский граф {whole_matches}, циклическое ядро {core_matches}"
        )
    return [{
        **entry, "compared_rows": len(others), "compared_unique_parents": len(frequencies),
        "source_scaffold_matches": raw_matches, "parent_graph_matches": whole_matches, "parent_core_matches": core_matches,
        "parent_graph_atoms": len(full), "parent_graph_bonds": sum(map(len, full.values())) // 2,
        "parent_core_atoms": len(core), "parent_core_bonds": sum(map(len, core.values())) // 2,
    }]
