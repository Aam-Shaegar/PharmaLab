import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from rdkit import Chem

from src.audit import audit
from pharmalab.audit import AUDIT_COLUMNS, write_audit


class AuditTests(unittest.TestCase):
    def test_duplicate_structures_and_invalid_rows_are_counted_separately(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "molecules.csv"
            path.write_text(
                "ID,SMILES\n"
                "1,CCO\n2,OCC\n3,C1CC\n4,\n5,[Na+].[Cl-]\n",
                encoding="utf-8",
            )
            result = audit(path)

        self.assertEqual(result["total_rows"], 5)
        self.assertEqual(result["valid_rows"], 3)
        self.assertEqual(result["invalid_rows"], 2)
        self.assertEqual(result["unique_canonical_smiles"], 2)
        self.assertEqual(result["unique_raw_smiles"], 4)
        self.assertEqual(result["canonical_duplicate_groups"], 1)
        self.assertEqual(result["duplicate_canonical_rows"], 1)
        self.assertEqual(result["multicomponent_rows"], 1)
        self.assertEqual(result["charged_rows"], 0)
        self.assertEqual([row["ID"] for row in result["invalid_structures"]], ["3", "4"])

    def test_report_rows_and_chemical_drawings(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, interim, reports = root / "raw.csv", root / "interim", root / "reports"
            source.write_text("ID,SMILES\n10,c1ccccc1\n11,C1CC\n12,[NH4+]\n", encoding="utf-8")
            result = write_audit(source, interim, reports)
            self.assertEqual(json.loads((reports / "molecule_audit.json").read_text()), result)
            self.assertEqual(result["aromatic_rows"], 1)
            self.assertEqual(result["acyclic_rows"], 1)
            self.assertEqual(result["charged_rows"], 1)
            self.assertEqual(result["heavy_atoms"], {"min": 1, "mean": 3.5, "median": 3.5, "max": 6})
            with (interim / "molecule_audit.csv").open(newline="") as file:
                reader = csv.DictReader(file)
                self.assertEqual(reader.fieldnames, list(AUDIT_COLUMNS))
                rows = list(reader)
            self.assertEqual([row["row_id"] for row in rows], ["0", "1", "2"])
            self.assertEqual([row["is_valid"] for row in rows], ["True", "False", "True"])
            self.assertEqual(rows[0]["num_heavy_atoms"], "6")
            self.assertEqual(rows[0]["num_rings"], "1")
            self.assertEqual(rows[1]["num_heavy_atoms"], "")
            self.assertTrue(rows[1]["error"])
            self.assertEqual(rows[2]["formal_charge"], "1")
            expected_smiles = {
                "ethanol": "CCO", "benzene": "c1ccccc1", "phenol": "Oc1ccccc1",
                "acetone": "CC(C)=O", "acetic_acid": "CC(=O)O", "cyclohexane": "C1CCCCC1",
            }
            images = sorted((reports / "molecules").glob("*.png"))
            self.assertEqual([p.stem for p in images], sorted(expected_smiles))
            for image in images:
                with Image.open(image) as rendered:
                    self.assertEqual(rendered.format, "PNG")
                    self.assertEqual(rendered.size, (500, 500))
                self.assertEqual(Chem.MolToSmiles(Chem.MolFromPNGFile(str(image))), expected_smiles[image.stem])

    def test_failed_render_keeps_previous_csv_and_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, interim, reports = root / "raw.csv", root / "interim", root / "reports"
            source.write_text("ID,SMILES\nA,CCO\n", encoding="utf-8")
            interim.mkdir()
            reports.mkdir()
            outputs = [interim / "molecule_audit.csv", reports / "molecule_audit.json"]
            for output in outputs:
                output.write_text("previous", encoding="utf-8")
            with patch("pharmalab.audit.Draw.MolToFile", side_effect=OSError("write failed")):
                with self.assertRaises(OSError):
                    write_audit(source, interim, reports)
            self.assertEqual([file.read_text() for file in outputs], ["previous", "previous"])
