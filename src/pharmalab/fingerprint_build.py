import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from rdkit import rdBase

from .feature_sets import align_feature_sets
from .features import FEATURE_NAMES, source_row_ids
from .fingerprint_report import write_reports
from .fingerprints import MORGAN_CONFIG, calculate_fingerprint
from .molecules import canonical_smiles, parse_smiles
from .schema import DEFAULT_DATASET, MANIFEST_PATH, PROJECT_ROOT
from .validation import load_dataset, validate_schema


def extract_fingerprints(df: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    row_ids = source_row_ids(df)
    matrix = np.empty((len(df), MORGAN_CONFIG["fingerprint_size"]), dtype=np.uint8)
    structures, errors = [], []
    for row_id, (identifier, smiles) in zip(
        row_ids, df[["ID", "SMILES"]].itertuples(index=False, name=None), strict=True
    ):
        try:
            molecule = parse_smiles(smiles)
            canonical = canonical_smiles(molecule)
            fingerprint = calculate_fingerprint(molecule)
        except (ValueError, RuntimeError) as exc:
            errors.append((row_id, identifier, smiles, str(exc)))
            continue
        matrix[len(structures)] = fingerprint
        structures.append((row_id, identifier, canonical))
    return (
        matrix[:len(structures)],
        pd.DataFrame(structures, columns=["row_id", "ID", "canonical_smiles"]),
        pd.DataFrame(errors, columns=["row_id", "ID", "SMILES", "error"]),
    )


def build_fingerprints(source_path: Path = DEFAULT_DATASET, root: Path = PROJECT_ROOT) -> dict:
    raw_manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    source = load_dataset(source_path, expected_sha256=raw_manifest["sha256"])
    validate_schema(source)
    interim = root / "data" / "interim"
    descriptor_manifest = json.loads((interim / "feature_manifest.json").read_text(encoding="utf-8"))
    descriptors = pd.read_csv(interim / "descriptors.csv")
    if (descriptor_manifest["source_sha256"] != raw_manifest["sha256"]
            or descriptor_manifest["feature_names"] != list(FEATURE_NAMES)
            or descriptor_manifest["successful_rows"] != len(descriptors)):
        raise ValueError("Манифест дескрипторов не соответствует исходным данным или схеме признаков")

    matrix, structures, errors = extract_fingerprints(source)
    row_ids = structures["row_id"].to_numpy(dtype=np.int64)
    accounted = np.concatenate((row_ids, errors["row_id"].to_numpy(dtype=np.int64)))
    if not np.array_equal(np.sort(accounted), np.arange(len(source))):
        raise ValueError("Не все исходные строки учтены при расчёте Morgan")

    sets = align_feature_sets(descriptors, matrix, row_ids)
    descriptor_ids = source_row_ids(descriptors)
    if not descriptor_ids.isin(source.index).all():
        raise ValueError("В таблице дескрипторов есть неизвестный row_id")
    original = source.loc[descriptor_ids]
    if (not np.array_equal(original["ID"], descriptors["ID"])
            or not np.array_equal(original["Solubility"], descriptors["Solubility"])):
        raise ValueError("ID или LogS в дескрипторах расходятся с исходной строкой")
    left = descriptors.set_index("row_id").loc[sets.row_ids, "canonical_smiles"]
    right = structures.set_index("row_id").loc[sets.row_ids, "canonical_smiles"]
    if not np.array_equal(left, right):
        raise ValueError("Структуры дескрипторов и отпечатков расходятся для общего row_id")

    manifest = {
        **MORGAN_CONFIG,
        "rdkit_version": rdBase.rdkitVersion,
        "source_sha256": raw_manifest["sha256"],
        "total_rows": len(source),
        "successful_rows": len(structures),
        "failed_rows": len(errors),
        "aligned_rows": len(sets.row_ids),
        "feature_set_shapes": {
            "A": list(sets.descriptors.shape),
            "B": list(sets.morgan.shape),
            "C": list(sets.combined.shape),
        },
    }
    del sets
    reports = root / "reports" / "fingerprints"
    reports.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=interim) as data_tmp, TemporaryDirectory(dir=reports) as report_tmp:
        data_stage, report_stage = Path(data_tmp), Path(report_tmp)
        np.savez_compressed(data_stage / "fingerprints.npz", X_morgan=matrix, row_ids=row_ids)
        errors.to_csv(data_stage / "fingerprint_errors.csv", index=False)
        manifest_name = "fingerprint_manifest.json"
        (data_stage / manifest_name).write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        write_reports(report_stage, matrix, structures)
        for file in report_stage.iterdir():
            file.replace(reports / file.name)
        for name in ("fingerprints.npz", "fingerprint_errors.csv", manifest_name):
            (data_stage / name).replace(interim / name)
    return manifest
