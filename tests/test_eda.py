import json
import unittest

import numpy as np
import pandas as pd

from pharmalab.eda.statistics import (
    column_summary,
    duplicate_summary,
    finite_numeric,
    reliability_groups,
    target_statistics,
)


class EdaTests(unittest.TestCase):
    def test_target_ranges_and_invalid_readings(self):
        values = pd.Series([-5.0, -4, -2, 0, np.inf, None, "omitted"])
        stats = target_statistics(values)
        self.assertEqual(stats["valid_count"], 4)
        self.assertEqual(stats["invalid_count"], 3)
        self.assertEqual(list(stats["solubility_ranges"].values()), [1, 1, 1, 1])
        self.assertAlmostEqual(stats["variance"], np.var([-5, -4, -2, 0], ddof=1))
        json.dumps(target_statistics(pd.Series([1.0])), allow_nan=False)

    def test_column_quality_distinguishes_missing_and_infinite(self):
        data = pd.DataFrame({"ID": ["first", "first", "third"], "x": [0.0, None, -np.inf]})
        columns = column_summary(data)
        self.assertEqual(columns.at["x", "missing_count"], 1)
        self.assertEqual(columns.at["x", "infinite_count"], 1)
        self.assertAlmostEqual(columns.at["x", "missing_percent"], 100 / 3)
        self.assertEqual(columns.at["ID", "unique_count"], 2)

    def test_duplicates_exclude_blank_keys_and_compare_finite_measurements(self):
        data = pd.DataFrame({
            "ID": ["1", "1", "2", "3", "4", "5", "6"],
            "SMILES": ["CCO", "CCO", "CCO", "OCC", " ", " ", None],
            "InChIKey": ["A", "A", "A", "A", "", "", None],
            "Solubility": [-3.0, -3.0, np.inf, -1.0, 0.0, 1.0, 1.0],
        })
        repeats, table = duplicate_summary(data, finite_numeric(data["Solubility"]))
        self.assertEqual(repeats["identical_rows"], 1)
        self.assertEqual(repeats["SMILES"], 2)
        self.assertEqual(repeats["conflicting_SMILES"], 0)
        self.assertEqual(repeats["conflicting_InChIKey"], 1)
        self.assertEqual(list(table.index), ["CCO"])
        self.assertEqual(table.at["CCO", "count"], 3)
        self.assertEqual(table.at["CCO", "solubility_range"], 0.0)

    def test_singleton_placeholder_and_negative_sd_are_excluded(self):
        data = pd.DataFrame({
            "Group": ["G1", "G2", "G2", "G3"],
            "SD": [0, -1.0, 0.75, 0.25],
            "Ocurrences": [1, 2, 2, 2],
            "Solubility": [1.0, -2.0, -3.0, -4.0],
        })
        groups = reliability_groups(data, data["Solubility"])
        self.assertEqual(groups.at["G1", "sd_singleton_zero_count"], 1)
        self.assertTrue(pd.isna(groups.at["G1", "sd_median"]))
        self.assertEqual(groups.at["G2", "sd_available_count"], 1)
        self.assertEqual(groups.at["G2", "sd_negative_count"], 1)
        self.assertEqual(groups.at["G2", "sd_median"], 0.75)
        self.assertEqual(groups.at["G2", "percent"], 50)
