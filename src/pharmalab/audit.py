import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import fmean, median
from tempfile import TemporaryDirectory

from rdkit import rdBase
from rdkit.Chem import Draw

from .molecules import molecule_properties, parse_smiles
from .schema import DEFAULT_DATASET, PROJECT_ROOT


AUDIT_COLUMNS = (
    "row_id", "ID", "SMILES", "canonical_smiles", "is_valid", "num_atoms",
    "num_heavy_atoms", "num_bonds", "num_rings", "num_fragments",
    "formal_charge", "has_aromatic_atoms", "error",
)

REFERENCE_MOLECULES = {
    "ethanol": "CCO",
    "benzene": "c1ccccc1",
    "phenol": "Oc1ccccc1",
    "acetone": "CC(=O)C",
    "acetic_acid": "CC(=O)O",
    "cyclohexane": "C1CCCCC1",
}


def inspect_rows(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        if not {"ID", "SMILES"}.issubset(reader.fieldnames or ()):
            raise ValueError("Для проверки AqSolDB нужны столбцы ID и SMILES")
        for row_id, row in enumerate(reader):
            record = {"row_id": row_id, "ID": row["ID"], "SMILES": row["SMILES"]}
            try:
                mol = parse_smiles(row["SMILES"])
                record.update(
                    **molecule_properties(mol),
                    is_valid=True,
                    has_aromatic_atoms=any(atom.GetIsAromatic() for atom in mol.GetAtoms()),
                    error="",
                )
            except (ValueError, RuntimeError) as exc:
                record.update(is_valid=False, error=str(exc))
            records.append(record)
    return records


def summarize(records: list[dict]) -> dict:
    valid = [row for row in records if row["is_valid"]]
    invalid = [
        {key: row[key] for key in ("row_id", "ID", "SMILES", "error")}
        for row in records if not row["is_valid"]
    ]
    structures = Counter(row["canonical_smiles"] for row in valid)
    heavy_atoms = [row["num_heavy_atoms"] for row in valid]
    raw = {row["SMILES"] for row in records if row["SMILES"] and row["SMILES"].strip()}
    return {
        "rdkit_version": rdBase.rdkitVersion,
        "total_rows": len(records),
        "valid_rows": len(valid),
        "invalid_rows": len(invalid),
        "unique_raw_smiles": len(raw),
        "unique_canonical_smiles": len(structures),
        "canonical_duplicate_groups": sum(count > 1 for count in structures.values()),
        "duplicate_canonical_rows": len(valid) - len(structures),
        "multicomponent_rows": sum(row["num_fragments"] > 1 for row in valid),
        "charged_rows": sum(row["formal_charge"] != 0 for row in valid),
        "aromatic_rows": sum(row["has_aromatic_atoms"] for row in valid),
        "acyclic_rows": sum(row["num_rings"] == 0 for row in valid),
        "heavy_atoms": {
            "min": min(heavy_atoms, default=None),
            "mean": fmean(heavy_atoms) if heavy_atoms else None,
            "median": median(heavy_atoms) if heavy_atoms else None,
            "max": max(heavy_atoms, default=None),
        },
        "invalid_structures": invalid,
    }


def audit(path: Path) -> dict:
    return summarize(inspect_rows(path))


def write_audit(path: Path, interim_dir: Path, reports_dir: Path) -> dict:
    records = inspect_rows(path)
    summary = summarize(records)
    interim_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=interim_dir) as csv_tmp, TemporaryDirectory(dir=reports_dir) as report_tmp:
        audit_csv = Path(csv_tmp) / "molecule_audit.csv"
        with audit_csv.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=AUDIT_COLUMNS)
            writer.writeheader()
            writer.writerows(records)
        report = Path(report_tmp) / "molecule_audit.json"
        report.write_text(json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        images = reports_dir / "molecules"
        for name, smiles in REFERENCE_MOLECULES.items():
            Draw.MolToFile(parse_smiles(smiles), str(Path(report_tmp) / f"{name}.png"), size=(500, 500))
        images.mkdir(exist_ok=True)
        for image in Path(report_tmp).glob("*.png"):
            image.replace(images / image.name)
        audit_csv.replace(interim_dir / audit_csv.name)
        report.replace(reports_dir / report.name)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Аудит молекулярных структур AqSolDB")
    parser.add_argument("csv", nargs="?", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--interim-dir", type=Path, default=PROJECT_ROOT / "data" / "interim")
    parser.add_argument("--reports-dir", type=Path, default=PROJECT_ROOT / "reports")
    args = parser.parse_args()
    try:
        result = write_audit(args.csv, args.interim_dir, args.reports_dir)
    except (OSError, csv.Error, ValueError) as exc:
        parser.exit(1, f"Ошибка аудита: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
