import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from pharmalab.schema import DATASET_COLUMNS
from pharmalab.validation import load_dataset, validate_schema, validate_target


class DatasetValidationTests(unittest.TestCase):
    def test_raw_duplicate_header_is_rejected_before_pandas_renames_it(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "duplicate.csv"
            path.write_text("SMILES,Solubility,Solubility\nCCO,1,2\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "уникальны"):
                load_dataset(path)

    def test_checksum_validates_the_original_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.csv"
            content = b"SMILES,Solubility\r\nCCO,-2\r\n"
            path.write_bytes(content)
            expected = hashlib.sha256(content).hexdigest()
            loaded = load_dataset(path, expected_sha256=expected)
            self.assertEqual(loaded["Solubility"].tolist(), [-2])
            path.write_bytes(content.replace(b"\r\n", b"\n"))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_dataset(path, expected_sha256=expected)

    def test_schema_checks_row_count_and_column_identity(self):
        frame = pd.DataFrame(index=range(9982), columns=DATASET_COLUMNS)
        validate_schema(frame)
        with self.assertRaisesRegex(ValueError, "Размер"):
            validate_schema(frame.iloc[:-1])
        with self.assertRaisesRegex(ValueError, "Solubility"):
            validate_schema(frame.rename(columns={"Solubility": "Solubility2"}))

    def test_target_requires_real_finite_measurements(self):
        validate_target(pd.DataFrame({"Solubility": [2.5, 0.0, -12.0]}))
        for value in [True, 2j, "1", np.nan, -np.inf, np.inf]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_target(pd.DataFrame({"Solubility": [value]}))
