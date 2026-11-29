import json

import numpy as np
import pandas as pd
import pytest

from pharmalab.cleaning_report import distribution_distance, write_cleaning_report


def test_before_after_reports_use_measured_and_parseable_denominators(tmp_path):
    raw = pd.DataFrame({
        "row_id": [90, 61, 12, 7, 5],
        "SMILES": ["[Na+].[Cl-]", "C", "C1CC", "CCO", "OCC"],
        "MolWt": [58.44, 16.04, 42.0, 46.07, 46.07],
        "Group": ["G1", "G3", "G1", "G2", "G5"],
        "SD": [0, 0.0, 0, 0.7, 0.1],
        "Ocurrences": [1, 2, 1, 2, 3],
        "Solubility": [-3.0, -1.0, True, -1.0, -3.0],
    })
    clean = raw.iloc[[1, 0]].drop(columns=["MolWt"]).rename(columns={"Ocurrences": "Occurrences"})
    clean = clean.assign(num_fragments=[1, 2], formal_charge=[0, 0], has_charged_atoms=[False, True])
    excluded = pd.DataFrame({
        "row_id": [12, 7, 5],
        "status": ["EXCLUDED", "QUARANTINED", "QUARANTINED"],
        "reason_code": ["INVALID_SMILES", "CONFLICTING_TARGETS", "CONFLICTING_TARGETS"],
        "stage": ["record", "duplicate", "duplicate"],
    })
    groups = pd.DataFrame({"decision": ["QUARANTINE"], "count": [2]})
    write_cleaning_report(raw.set_index("row_id"), clean, excluded, groups, tmp_path)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["raw"]["solubility"]["count"] == 4
    assert summary["raw"]["sd_repeats"]["count"] == 3
    assert summary["raw"]["sd_singleton_zero_count"] == 2
    assert summary["clean"]["sd_repeats"]["count"] == 1
    assert summary["clean"]["sd_repeats"]["mean"] == 0
    assert summary["clean"]["mol_wt"]["mean"] == pytest.approx((58.44 + 16.04) / 2)
    assert summary["raw"]["composition"]["unknown"] == 1
    assert summary["raw"]["composition"]["net_neutral"]["fraction"] == 1
    assert summary["raw"]["composition"]["charged_atoms"]["fraction"] == 0.25
    assert summary["clean"]["composition"]["multicomponent"]["fraction"] == 0.5
    assert summary["quarantine"]["reliability_groups"]["G2"] == 1
    assert summary["quarantine"]["reliability_groups"]["G5"] == 1
    assert summary["excluded_rows"] == 1 and summary["quarantined_rows"] == 2
    reasons = pd.read_csv(tmp_path / "exclusion_reasons.csv")
    assert reasons.set_index("reason_code").loc["CONFLICTING_TARGETS", "count"] == 2
    duplicates = pd.read_csv(tmp_path / "duplicate_statistics.csv").set_index("decision")
    assert duplicates.loc["QUARANTINE", "rows"] == 2
    assert duplicates.loc["KEEP_REPRESENTATIVE", "groups"] == 0
    assert len(list(tmp_path.glob("*.png"))) == 3


def test_distribution_distance_compares_probabilities_over_same_thresholds():
    raw = pd.Series([2.0, 1.0, 2.0, 4.0, np.nan, np.inf])
    assert distribution_distance(raw, pd.Series([1.0, 4.0])) == pytest.approx(0.25)
    assert distribution_distance(raw, pd.Series([], dtype=float)) is None
