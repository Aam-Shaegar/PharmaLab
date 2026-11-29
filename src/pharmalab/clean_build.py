import hashlib
import json
import platform
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import numpy as np
import pandas as pd
from rdkit import rdBase

from .clean_features import build_feature_arrays
from .cleaning import ReasonCode, clean_dataset, validate_target
from .cleaning_report import write_cleaning_report
from .features import FEATURE_NAMES, source_row_ids
from .fingerprints import MORGAN_CONFIG
from .schema import DEFAULT_DATASET, MANIFEST_PATH, PROJECT_ROOT
from .standardization_experiment import run_experiments
from .validation import load_dataset, validate_schema


class PreparedDataset(NamedTuple):
    clean: pd.DataFrame
    arrays: dict[str, np.ndarray]
    excluded: pd.DataFrame
    audit: pd.DataFrame
    duplicate_groups: pd.DataFrame


def duplicate_group_summary(candidates: pd.DataFrame, excluded: pd.DataFrame) -> pd.DataFrame:
    duplicates = excluded[excluded["reason_code"].isin(
        (ReasonCode.DUPLICATE_STRUCTURE.value, ReasonCode.CONFLICTING_TARGETS.value)
    )]
    representatives = candidates[candidates["row_id"].isin(duplicates["representative_row_id"].dropna())]
    fields = ["canonical_smiles", "Solubility"]
    members = pd.concat([duplicates[fields], representatives[fields]], ignore_index=True)
    members["Solubility"] = members["Solubility"].map(validate_target).astype("float64")
    groups = members.groupby("canonical_smiles")["Solubility"].agg(
        count="size", solubility_min="min", solubility_max="max"
    )
    groups["solubility_range"] = groups["solubility_max"] - groups["solubility_min"]
    groups["representative_row_id"] = representatives.set_index("canonical_smiles")["row_id"].astype("Int64")
    groups["decision"] = np.where(groups["representative_row_id"].notna(), "KEEP_REPRESENTATIVE", "QUARANTINE")
    return groups.reset_index()


def prepare_dataset(raw: pd.DataFrame, config: dict) -> PreparedDataset:
    candidates, excluded = clean_dataset(raw, config)
    groups = duplicate_group_summary(candidates, excluded)
    clean, arrays, errors = build_feature_arrays(candidates)
    source = raw.set_index(source_row_ids(raw))
    if not errors.empty:
        errors = errors.assign(status="EXCLUDED", stage="feature_extraction", representative_row_id=pd.NA)
        failed = source.drop(columns="row_id", errors="ignore").join(
            errors.set_index("row_id"), how="inner", validate="one_to_one"
        ).reset_index()
        excluded = pd.concat([excluded, failed[excluded.columns]], ignore_index=True).sort_values("row_id")
    audit_fields = ["row_id", "status", "reason_code", "canonical_smiles", "representative_row_id"]
    kept = clean[["row_id", "canonical_smiles"]].assign(
        status="KEPT", reason_code=pd.NA, representative_row_id=clean["row_id"]
    )
    audit = pd.concat([kept[audit_fields], excluded[audit_fields]], ignore_index=True).sort_values("row_id")
    audit["representative_row_id"] = audit["representative_row_id"].astype("Int64")
    if not np.array_equal(audit["row_id"], source.index.sort_values()):
        raise ValueError("Не каждой исходной строке соответствует одно решение")
    if not (excluded["status"].isin(["EXCLUDED", "QUARANTINED"]).all()
            and excluded["reason_code"].isin([reason.value for reason in ReasonCode]).all()):
        raise ValueError("Неизвестное решение или причина исключения")
    if not clean["canonical_smiles"].is_unique:
        raise ValueError("В очищенных данных остались повторяющиеся структуры")
    if not np.array_equal(arrays["row_ids"], clean["row_id"]):
        raise ValueError("Порядок строк матрицы признаков расходится с очищенной таблицей")
    targets = source.loc[arrays["row_ids"], "Solubility"].map(validate_target)
    if not np.array_equal(arrays["y"], targets) or not np.isfinite(arrays["y"]).all():
        raise ValueError("Целевые значения расходятся с исходными измерениями")
    groups["representative_status"] = groups["representative_row_id"].map(audit.set_index("row_id")["status"])
    return PreparedDataset(clean, arrays, excluded, audit, groups)


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build_clean_dataset(
    source_path: Path = DEFAULT_DATASET, root: Path = PROJECT_ROOT,
    config_path: Path = PROJECT_ROOT / "configs" / "cleaning.json",
) -> dict:
    provenance = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    config_bytes = config_path.read_bytes()
    config = json.loads(config_bytes)
    raw = load_dataset(source_path, expected_sha256=provenance["sha256"])
    validate_schema(raw)
    clean, arrays, excluded, audit, groups = prepare_dataset(raw, config)
    processed = root / "data" / "processed"
    reports = root / "reports" / "cleaning"
    processed.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=processed) as data_tmp, TemporaryDirectory(dir=reports) as report_tmp:
        data_stage, report_stage = Path(data_tmp), Path(report_tmp)
        clean.to_csv(data_stage / "clean_dataset.csv", index=False)
        excluded.to_csv(data_stage / "excluded_records.csv", index=False)
        audit.to_csv(data_stage / "row_audit.csv", index=False)
        groups.to_csv(data_stage / "duplicate_groups.csv", index=False)
        np.savez_compressed(data_stage / "features.npz", **arrays)
        run_experiments(report_stage)
        write_cleaning_report(raw, clean, excluded, groups, report_stage)
        if _sha256(source_path) != provenance["sha256"]:
            raise ValueError("Исходный файл AqSolDB изменился во время очистки")
        manifest = {
            "dataset_version": provenance["version"],
            "cleaning_policy_version": config["policy_version"],
            "feature_schema_version": MORGAN_CONFIG["schema_version"],
            "rdkit_version": rdBase.rdkitVersion,
            "python_version": platform.python_version(),
            "source_sha256": provenance["sha256"],
            "cleaning_config_sha256": hashlib.sha256(config_bytes).hexdigest(),
            "input_rows": len(raw),
            "kept_rows": len(clean),
            "excluded_rows": int((excluded["status"] == "EXCLUDED").sum()),
            "quarantined_rows": int((excluded["status"] == "QUARANTINED").sum()),
            "unique_canonical_smiles": clean["canonical_smiles"].nunique(),
            "descriptor_count": len(FEATURE_NAMES),
            "descriptor_names": list(FEATURE_NAMES),
            "fingerprint_size": MORGAN_CONFIG["fingerprint_size"],
            "fingerprint_radius": MORGAN_CONFIG["radius"],
            "target_values_modified": 0,
            "output_sha256": {p.name: _sha256(p) for p in sorted(data_stage.iterdir())},
        }
        manifest_path = data_stage / "cleaning_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for file in report_stage.iterdir():
            file.replace(reports / file.name)
        for name in manifest["output_sha256"]:
            (data_stage / name).replace(processed / name)
        manifest_path.replace(processed / manifest_path.name)
    return manifest
