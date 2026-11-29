import math
from enum import StrEnum
from fractions import Fraction
from numbers import Number

import numpy as np
import pandas as pd

from .features import source_row_ids
from .standardization import inspect_molecule


class ReasonCode(StrEnum):
    MISSING_SMILES = "MISSING_SMILES"
    INVALID_SMILES = "INVALID_SMILES"
    EMPTY_MOLECULE = "EMPTY_MOLECULE"
    DUMMY_ATOM = "DUMMY_ATOM"
    INVALID_TARGET = "INVALID_TARGET"
    DUPLICATE_STRUCTURE = "DUPLICATE_STRUCTURE"
    CONFLICTING_TARGETS = "CONFLICTING_TARGETS"
    DESCRIPTOR_ERROR = "DESCRIPTOR_ERROR"
    FINGERPRINT_ERROR = "FINGERPRINT_ERROR"


class RecordError(ValueError):
    def __init__(self, code: ReasonCode, detail: str, canonical_smiles: str | None = None):
        super().__init__(detail)
        self.code = code
        self.canonical_smiles = canonical_smiles


_CLEAN_TYPES = {
    "row_id": "int64", "ID": "string", "raw_smiles": "string", "canonical_smiles": "string",
    "Solubility": "float64", "SD": "float64", "Occurrences": "Int64", "Group": "string",
    "num_fragments": "int32", "formal_charge": "int32", "has_charged_atoms": "bool",
    "contains_carbon": "bool",
}
_DECISION_COLUMNS = ("status", "reason_code", "stage", "canonical_smiles", "representative_row_id", "detail")
_ENABLED = (
    "canonicalize", "preserve_stereochemistry", "preserve_isotopes", "remove_invalid_smiles",
    "remove_invalid_targets", "remove_dummy_atoms", "remove_duplicate_molecules",
)
_DISABLED = (
    "remove_salts", "remove_fragments", "neutralize_charges", "canonicalize_tautomers",
    "remove_statistical_outliers", "remove_low_reliability_groups", "impute_missing_targets",
    "impute_missing_features",
)


def validate_target(value: object) -> float:
    message = "Solubility должен быть конечным действительным числом"
    if not isinstance(value, (Number, str)) or isinstance(value, (bool, np.bool_, complex, np.complexfloating)):
        raise ValueError(message)
    try:
        target = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(message) from exc
    if not math.isfinite(target):
        raise ValueError(message)
    return target


def _tolerance(value: object) -> Fraction:
    if not isinstance(value, Number) or isinstance(value, (bool, np.bool_, complex, np.complexfloating)):
        raise ValueError("Допуск повторных измерений должен быть конечным неотрицательным числом")
    try:
        limit = Fraction(str(value))
    except ValueError as exc:
        raise ValueError("Допуск повторных измерений должен быть конечным") from exc
    if limit < 0:
        raise ValueError("Допуск повторных измерений должен быть неотрицательным")
    return limit


def _validate_policy(config: dict) -> None:
    settings = {"policy_version": "1.0", "conflicting_duplicates_policy": "quarantine"}
    settings.update(dict.fromkeys(_ENABLED, True))
    settings.update(dict.fromkeys(_DISABLED, False))
    if set(config) != set(settings) | {"duplicate_target_tolerance"}:
        raise ValueError("Набор параметров cleaning.json отличается от схемы политики 1.0")
    for key, required in settings.items():
        if type(config[key]) is not type(required) or config[key] != required:
            raise ValueError(f"Политика очистки 1.0 требует {key}={required!r}")
    _tolerance(config["duplicate_target_tolerance"])


def validate_record(record: dict) -> dict:
    smiles = record.get("SMILES")
    if pd.api.types.is_scalar(smiles) and pd.isna(smiles):
        raise RecordError(ReasonCode.MISSING_SMILES, "Отсутствует SMILES")
    if isinstance(smiles, str) and not smiles.strip():
        raise RecordError(ReasonCode.EMPTY_MOLECULE, "Пустая строка SMILES")
    try:
        info = inspect_molecule(smiles)
    except ValueError as exc:
        raise RecordError(ReasonCode.INVALID_SMILES, str(exc)) from exc
    canonical = info["canonical_smiles"]
    if info["contains_dummy_atoms"]:
        raise RecordError(ReasonCode.DUMMY_ATOM, "В структуре есть неопределённый атом", canonical)
    try:
        target = validate_target(record.get("Solubility"))
    except ValueError as exc:
        raise RecordError(ReasonCode.INVALID_TARGET, str(exc), canonical) from exc
    return {
        "row_id": record.get("row_id"),
        "ID": record.get("ID"),
        "raw_smiles": smiles,
        "canonical_smiles": canonical,
        "Solubility": target,
        "SD": record.get("SD"),
        "Occurrences": record.get("Occurrences", record.get("Ocurrences")),
        "Group": record.get("Group"),
        "num_fragments": info["num_fragments"],
        "formal_charge": info["formal_charge"],
        "has_charged_atoms": info["has_charged_atoms"],
        "contains_carbon": info["contains_carbon"],
    }


def _with_row_ids(df: pd.DataFrame) -> pd.DataFrame:
    if not df.columns.is_unique:
        raise ValueError("Имена столбцов должны быть уникальными")
    ids = source_row_ids(df)
    if len(ids) and int(ids.max()) > np.iinfo(np.int64).max:
        raise ValueError("row_id выходит за пределы int64")
    return df.assign(row_id=ids.to_numpy(dtype=np.int64))


def resolve_duplicates(df: pd.DataFrame, tolerance: float = 0.01) -> tuple[pd.DataFrame, pd.DataFrame]:
    limit = _tolerance(tolerance)
    rows = _with_row_ids(df).sort_values("row_id", ignore_index=True)
    if rows["canonical_smiles"].isna().any() or rows["canonical_smiles"].eq("").any():
        raise ValueError("Для группировки необходим canonical_smiles каждой структуры")
    rows["Solubility"] = rows["Solubility"].map(validate_target).astype("float64")
    repeated = rows.loc[rows["canonical_smiles"].duplicated(keep=False)]
    decisions = []
    for _, group in repeated.groupby("canonical_smiles", sort=False):
        targets = group["Solubility"]
        spread = Fraction(str(targets.max())) - Fraction(str(targets.min()))
        if spread <= limit:
            representative = group["row_id"].iloc[0]
            for row_id in group["row_id"].iloc[1:]:
                decisions.append((row_id, "EXCLUDED", ReasonCode.DUPLICATE_STRUCTURE, representative))
        else:
            for row_id in group["row_id"]:
                decisions.append((row_id, "QUARANTINED", ReasonCode.CONFLICTING_TARGETS, None))

    decisions_frame = pd.DataFrame(decisions, columns=("row_id", "status", "reason_code", "representative_row_id"),
                                   dtype=object).astype({"row_id": "int64", "representative_row_id": "Int64"})
    excluded = rows.merge(decisions_frame, on="row_id", validate="one_to_one")
    excluded["stage"] = "duplicate_resolution"
    excluded["detail"] = ""
    return rows.loc[~rows["row_id"].isin(excluded["row_id"])].reset_index(drop=True), excluded


def clean_dataset(df: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    _validate_policy(config)
    source = _with_row_ids(df)
    if not {"SMILES", "Solubility"}.issubset(source.columns):
        raise ValueError("Необходимы исходные столбцы SMILES и Solubility")
    if set(source.columns).intersection(_DECISION_COLUMNS):
        raise ValueError("Исходные столбцы пересекаются с полями журнала очистки")
    valid, rejected = [], []
    for record in source.to_dict("records"):
        try:
            valid.append(validate_record(record))
        except RecordError as exc:
            rejected.append((record["row_id"], "EXCLUDED", exc.code, "record_validation",
                             exc.canonical_smiles, None, str(exc)))

    candidates = pd.DataFrame(valid, columns=list(_CLEAN_TYPES)).astype(_CLEAN_TYPES)
    kept, duplicates = resolve_duplicates(candidates, config["duplicate_target_tolerance"])
    journal = pd.DataFrame(rejected, columns=("row_id", *_DECISION_COLUMNS))
    journal = pd.concat([journal, duplicates.loc[:, journal.columns]], ignore_index=True)
    journal = journal.astype({"row_id": "int64", "representative_row_id": "Int64"})
    original = source.loc[:, ["row_id", *df.columns.drop("row_id", errors="ignore")]]
    excluded = original.merge(journal, on="row_id", validate="one_to_one")
    return kept, excluded.sort_values("row_id", ignore_index=True)
