import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from rdkit import rdBase

from .features import FEATURE_NAMES, source_row_ids
from .scaffolds import MAX_TAUTOMERS, MAX_TRANSFORMS
from .schema import PROJECT_ROOT
from .split import METHODS, SPLIT_NAMES, grouped_random_split, scaffold_split
from .split_files import read_feature_arrays, sha256_path, verified_file
from .split_report import write_split_report
from .structural_groups import ScaffoldMetadataError, build_structural_groups, group_scaffold_metadata


_CONFIG_FIELDS = {
    "split_version", "primary_method", "reference_method", "train_ratio", "validation_ratio", "test_ratio",
    "random_seed", "max_ratio_deviation", "scaffold_include_chirality", "group_by_parent",
    "group_by_parent_scaffold", "canonicalize_parent_tautomers", "acyclic_similarity_threshold",
    "similarity_fingerprint_radius", "similarity_fingerprint_size", "similarity_fingerprint_include_chirality",
    "allow_group_overlap", "allow_target_based_assignment", "singleton_exceptions",
}


def read_inputs(processed: Path) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, str]]:
    provenance = json.loads((processed / "cleaning_manifest.json").read_text(encoding="utf-8"))
    if provenance["descriptor_names"] != list(FEATURE_NAMES):
        raise ValueError("Порядок дескрипторов расходится со схемой PharmaLab")
    hashes = provenance["output_sha256"]
    with verified_file(processed / "clean_dataset.csv", hashes["clean_dataset.csv"]) as stream:
        clean = pd.read_csv(stream, usecols=["row_id", "ID", "canonical_smiles", "Solubility"],
                            dtype={"ID": str}, keep_default_na=False)
    ids = source_row_ids(clean)
    if len(clean) != provenance["kept_rows"] or not clean["canonical_smiles"].is_unique:
        raise ValueError("Число строк или уникальных структур расходится с результатом очистки")
    arrays = read_feature_arrays(processed / "features.npz", hashes["features.npz"])
    positions = pd.Index(arrays["row_ids"]).get_indexer(ids)
    if len(ids) != len(arrays["row_ids"]) or (positions < 0).any():
        raise ValueError("Наборы row_id очищенных структур и признаков различаются")
    if not np.array_equal(clean["Solubility"], arrays["y"][positions]):
        raise ValueError("Вектор LogS расходится с измерениями по исходным row_id")
    return clean[["row_id", "ID", "canonical_smiles"]], arrays, hashes


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _write_assignments(directory: Path, assignments: pd.DataFrame) -> dict[str, str]:
    directory.mkdir()
    assignments.to_csv(directory / "assignments.csv", index=False)
    for name in SPLIT_NAMES:
        ids = assignments.loc[assignments["split"] == name, "row_id"].to_numpy(dtype=np.int64)
        np.save(directory / f"{name}_ids.npy", np.sort(ids), allow_pickle=False)
    return {p.name: sha256_path(p) for p in sorted(directory.iterdir())}


def _check_frozen_ids(path: Path, hashes: dict, initialize: bool) -> dict:
    indices = {f"{name}_ids.npy": hashes[f"{name}_ids.npy"] for name in SPLIT_NAMES}
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != indices:
            raise ValueError("Назначения отличаются от зафиксированных первичных выборок")
    elif not initialize:
        raise ValueError("Отсутствуют контрольные суммы зафиксированных первичных выборок")
    return indices


def _saved_scaffolds(processed: Path, signature: dict) -> pd.DataFrame | None:
    manifest = processed / "splits" / METHODS[0] / "manifest.json"
    path = processed / "scaffold_metadata.csv"
    if not manifest.exists() or not path.exists():
        return None
    previous = json.loads(manifest.read_bytes())
    if any(previous.get(key) != value for key, value in signature.items()):
        return None
    with verified_file(path, previous["scaffold_metadata_sha256"]) as stream:
        return pd.read_csv(stream, keep_default_na=False,
                           na_values={"parent_tautomer_count": [""], "parent_top_tautomer_invalid": [""]},
                           dtype={"ID": str, "parent_tautomer_count": "Int64", "parent_top_tautomer_invalid": "boolean"})


def build_splits(
    root: Path = PROJECT_ROOT, *, initialize_lock: bool = False, rebuild_scaffolds: bool = False,
) -> dict[str, dict]:
    config_dir = root / "configs"
    config_bytes = (config_dir / "split.json").read_bytes()
    config = json.loads(config_bytes)
    if not isinstance(config, dict) or set(config) != _CONFIG_FIELDS:
        raise ValueError("Набор полей split.json расходится со схемой протокола 1.1")
    if (config["split_version"] != "1.1" or (config["primary_method"], config["reference_method"]) != METHODS
            or config["allow_group_overlap"] is not False or config["allow_target_based_assignment"] is not False):
        raise ValueError("Конфигурация расходится с протоколами разбиения версии 1.1")
    processed = root / "data" / "processed"
    directory = root / "reports" / "split"
    directory.mkdir(parents=True, exist_ok=True)
    molecules, arrays, inputs = read_inputs(processed)
    signature = {
        "split_version": config["split_version"],
        "dataset_sha256": inputs["clean_dataset.csv"],
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "rdkit_version": rdBase.rdkitVersion,
        "max_tautomers": MAX_TAUTOMERS,
        "max_tautomer_transforms": MAX_TRANSFORMS,
    }
    error_file = directory / "grouping_error.json"
    previous = None if rebuild_scaffolds else _saved_scaffolds(processed, signature)
    try:
        metadata = (build_structural_groups(molecules, config) if previous is None
                    else group_scaffold_metadata(previous, config))
    except ScaffoldMetadataError as exc:
        _write_json(error_file, {"row_id": exc.row_id, "canonical_smiles": exc.smiles, "error": str(exc)})
        raise
    identity = ["row_id", "ID", "canonical_smiles"]
    original = molecules[identity].sort_values("row_id")
    indexed = metadata[identity].sort_values("row_id")
    if not np.array_equal(original, indexed):
        raise ValueError("Группировка изменила исходные структуры или их row_id")
    threshold = config["acyclic_similarity_threshold"]
    options = {k: config[k] for k in ("train_ratio", "validation_ratio", "test_ratio", "max_ratio_deviation")}
    options["seed"] = config["random_seed"]
    assignments = {
        METHODS[0]: scaffold_split(metadata, **options),
        METHODS[1]: grouped_random_split(metadata, **options),
    }
    group_columns = ["row_id", "structural_group_id", "parent_group_id"]
    with TemporaryDirectory(dir=processed) as data_tmp, TemporaryDirectory(dir=directory) as report_tmp:
        data, reports = Path(data_tmp), Path(report_tmp)
        metadata.to_csv(data / "scaffold_metadata.csv", index=False)
        metadata[group_columns].to_csv(data / "structural_groups.csv", index=False)
        group_hash = sha256_path(data / "structural_groups.csv")
        metadata_hash = sha256_path(data / "scaffold_metadata.csv")
        hashes = {method: _write_assignments(data / method, frame) for method, frame in assignments.items()}
        lock_path = config_dir / "hybrid_scaffold_ids.json"
        frozen = _check_frozen_ids(lock_path, hashes[METHODS[0]], initialize_lock)
        audits = write_split_report(reports, assignments, metadata, arrays, threshold=threshold, config=config)
        manifests = {}
        completed = metadata[metadata["parent_status"].eq("completed")]
        unresolved = metadata.loc[metadata["parent_status"].eq("unresolved_singleton"), "row_id"].tolist()
        for method, frame in assignments.items():
            audit = audits[method]
            counts = frame["split"].value_counts()
            manifest = {
                **signature,
                "method": method,
                "random_seed": config["random_seed"],
                "features_sha256": inputs["features.npz"],
                "scaffold_metadata_sha256": metadata_hash,
                "structural_groups_sha256": group_hash,
                "numpy_version": np.__version__,
                "total_rows": len(frame),
                **{f"{name}_rows": int(counts[name]) for name in SPLIT_NAMES},
                "structural_groups": metadata["structural_group_id"].nunique(),
                "parent_groups": metadata["parent_group_id"].nunique(),
                "unique_scaffolds": metadata.loc[~metadata["is_acyclic"], "murcko_scaffold"].nunique(),
                "acyclic_similarity_threshold": threshold,
                "known_unique_parents": completed["grouping_parent"].nunique(),
                "completed_parent_rows": len(completed),
                "unresolved_singleton_row_ids": unresolved,
                "largest_completed_tautomer_set": int(completed["parent_tautomer_count"].max()),
                "parents_requiring_valid_candidate": int(completed["parent_top_tautomer_invalid"].sum()),
                **{k: audit[k] for k in ("row_overlap", "parent_overlap", "scaffold_overlap",
                                         "parent_scaffold_overlap", "structural_group_overlap", "acyclic_pair_overlap")},
                "output_sha256": hashes[method],
            }
            _write_json(data / method / "manifest.json", manifest)
            manifests[method] = manifest
        for name in ("clean_dataset.csv", "features.npz"):
            if sha256_path(processed / name) != inputs[name]:
                raise ValueError(f"Файл {name} изменился во время формирования выборок")
        if initialize_lock and not lock_path.exists():
            primary_dir = processed / "splits" / METHODS[0]
            for name, digest in frozen.items():
                existing = primary_dir / name
                if existing.exists() and sha256_path(existing) != digest:
                    raise ValueError(f"Первичная фиксация изменила бы существующий {name}")
            draft = data / "frozen.json"
            _write_json(draft, frozen)
            lock_path.hardlink_to(draft)
        for file in reports.iterdir():
            file.replace(directory / file.name)
        for name in ("scaffold_metadata.csv", "structural_groups.csv"):
            (data / name).replace(processed / name)
        for method in METHODS:
            destination = processed / "splits" / method
            destination.mkdir(parents=True, exist_ok=True)
            for name in (*hashes[method], "manifest.json"):
                (data / method / name).replace(destination / name)
        error_file.unlink(missing_ok=True)
    return manifests
