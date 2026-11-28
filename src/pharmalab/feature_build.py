import json
import platform
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from rdkit import rdBase

from .feature_report import compare_descriptors, conclusions, feature_statistics
from .features import FEATURE_NAMES, extract_dataset_features
from .schema import DEFAULT_DATASET, MANIFEST_PATH, PROJECT_ROOT
from .validation import load_dataset, validate_schema


def build_features(source_path: Path = DEFAULT_DATASET, root: Path = PROJECT_ROOT) -> dict:
    provenance = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    source = load_dataset(source_path, expected_sha256=provenance["sha256"])
    validate_schema(source)
    successful, failed = extract_dataset_features(source)
    processed = pd.Index(pd.concat([successful["row_id"], failed["row_id"]]))
    if not processed.is_unique or set(processed) != set(source.index):
        raise ValueError("Нарушено соответствие исходных строк результатам расчёта")
    values = successful[list(FEATURE_NAMES)]
    statistics = feature_statistics(values)
    comparison = compare_descriptors(source, successful)
    manifest = {
        "feature_schema_version": "1.0",
        "feature_count": len(FEATURE_NAMES),
        "feature_names": list(FEATURE_NAMES),
        "rdkit_version": rdBase.rdkitVersion,
        "python_version": platform.python_version(),
        "source_sha256": provenance["sha256"],
        "total_rows": len(source),
        "successful_rows": len(successful),
        "failed_rows": len(failed),
        "rotatable_bonds_mode": "Strict",
    }
    interim = Path("data/interim")
    reports = Path("reports/features")
    manifest_path = interim / "feature_manifest.json"
    with TemporaryDirectory(dir=root) as temporary:
        stage = Path(temporary)
        for folder in (interim, reports):
            (stage / folder).mkdir(parents=True)
            (root / folder).mkdir(parents=True, exist_ok=True)
        successful.to_csv(stage / interim / "descriptors.csv", index=False)
        failed.to_csv(stage / interim / "descriptor_errors.csv", index=False)
        comparison.to_csv(stage / "reports/descriptor_comparison.csv", index=False)
        statistics.to_csv(stage / reports / "feature_statistics.csv")
        for method in ("pearson", "spearman"):
            values.corr(method).rename_axis("feature").to_csv(stage / reports / f"{method}.csv")
        (stage / reports / "conclusions.md").write_text(
            conclusions(statistics, comparison, values), encoding="utf-8"
        )
        (stage / manifest_path).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        for path in sorted(stage.rglob("*")):
            if path.is_file() and path != stage / manifest_path:
                path.replace(root / path.relative_to(stage))
        (stage / manifest_path).replace(root / manifest_path)
    return manifest
