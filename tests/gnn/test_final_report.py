import numpy as np
import pandas as pd
import pytest

from pharmalab.gnn.final_report import cluster_metric_intervals, write_final_report
from pharmalab.optimization.bootstrap import bootstrap_metric
from pharmalab.optimization.uncertainty import fit_residual_intervals


def test_cluster_intervals_match_stage12_and_macro():
    y = np.array([4.0, 3.0, 2.0, 1.0])
    p = y + [0.0, 0.0, 0.0, 4.0]
    groups = np.array(["s1", "s1", "s1", "s2"])
    point, result = cluster_metric_intervals(y, p, groups, 80, 0.95, 92)
    expected = bootstrap_metric(y, p, groups, n_resamples=80, seed=92)
    rows = pd.DataFrame(result).set_index("metric")
    assert point["mae"] == 1 and point["macro_group_mae"] == 2
    np.testing.assert_array_equal(rows.loc["mae", ["ci_lower", "ci_upper"]], [expected["ci_lower"], expected["ci_upper"]])
    assert rows.loc["r2", "valid_resamples"] < 80
    assert rows.loc["rmse", "valid_resamples"] == 80


@pytest.fixture
def scenario():
    ids = np.array([10, 7, 91, 4, 105, 88])
    actual = np.array([-4.5, -4.0, -2.0, 0.0, 1.5, 0.75])
    sim = np.array([0.0, 0.3, 0.5, 0.7, 0.85, 1.0])
    context = pd.DataFrame({"row_id": ids, "structural_group_id": ["s1", "s2", "s2", "s3", "s4", "s5"],
                            "group": ["G1", "G2", "G3", "G3", "G5", "G4"], "num_heavy_atoms": [9, 10, 19, 20, 39, 40],
                            "num_fragments": [1, 2, 1, 2, 1, 1], "formal_charge": [0, 0, 1, 0, -1, 0],
                            "has_charged_atoms": [False, True, True, False, True, False], "similarity": sim}).set_index("row_id")
    protocol = {"candidate_artifacts": [{"id": "gnn", "roles": ["graph"], "validation_mae": .4},
                                        {"id": "hybrid", "roles": ["hybrid"]}], "primary_model": "gnn",
                "comparisons": [["gnn", "hybrid"]], "seed": 42, "bootstrap_resamples": 80, "confidence_level": 0.95}
    predictions = pd.concat([pd.DataFrame({"model_id": key, "row_id": ids, "y_true": actual, "y_pred": actual + offset})
                             for key, offset in (("hybrid", 0.25), ("gnn", 0.5))]).sample(frac=1, random_state=21)
    perf = pd.DataFrame({"model_id": ["hybrid", "gnn"], "single_p95_ms": [3.0, 2.0]})
    train_y = np.array([-1., 0., 1.])
    cal = {key: fit_residual_intervals(train_y, train_y + q, [1., .8, .2], ["a", "b", "c"]) for key, q in (("gnn", .5), ("hybrid", .125))}
    return protocol, predictions, context, perf, cal


def test_final_report_uses_frozen_primary_and_model_specific_calibration(tmp_path, scenario):
    write_final_report(tmp_path, *scenario)
    board = pd.read_csv(tmp_path / "test_leaderboard.csv").set_index("model_id")
    assert board.index[0] == "hybrid"
    assert board.loc["gnn", "is_primary"] and not board.loc["hybrid", "is_primary"]
    assert board.loc["gnn", "mae"] == 0.5 and board.loc["gnn", "macro_group_mae"] == 0.5
    ci = pd.read_csv(tmp_path / "bootstrap_intervals.csv")
    assert len(ci) == 12 and set(ci.valid_resamples) == {80}
    pair = pd.read_csv(tmp_path / "paired_comparisons.csv").iloc[0]
    assert pair.delta_mae == pair.ci_lower == pair.ci_upper == 0.25
    coverage = pd.read_csv(tmp_path / "interval_coverage.csv")
    overall = coverage.query("similarity_bin == 'all' and method == 'similarity'").set_index("model_id")
    assert overall.loc["gnn", "coverage_probability"] == 1 and overall.loc["gnn", "mean_prediction_interval_width"] == 1
    assert overall.loc["hybrid", "coverage_probability"] == 0 and overall.loc["hybrid", "mean_prediction_interval_width"] == .25
    errors = pd.read_csv(tmp_path / "error_analysis.csv")
    assert set(errors.model_id) == {"gnn"}
    assert (errors.groupby("dimension")["count"].sum() == 6).all()
    assert errors.loc[errors.dimension.eq("heavy_atom_count"), "count"].to_list() == [1, 2, 2, 1]
    predictions = pd.read_csv(tmp_path / "test_predictions.csv")
    assert len(predictions) == 12 and predictions.groupby("model_id").row_id.nunique().eq(6).all()
    assert "Основная модель `gnn`" in (tmp_path / "research_conclusions.md").read_text()
    assert len(list((tmp_path / "figures").glob("*.png"))) == 3


@pytest.mark.parametrize("problem", ["missing", "repeat", "target", "calibration", "metadata", "extra_candidate", "comparison"])
def test_final_report_refuses_misaligned_inputs(tmp_path, scenario, problem):
    protocol, pred, metadata, perf, calibration = scenario
    if problem == "missing":
        pred = pred.iloc[1:]
    if problem == "repeat":
        pred = pd.concat([pred, pred.iloc[[1]]])
    if problem == "target":
        pred.iloc[0, pred.columns.get_loc("y_true")] += 0.1
    if problem == "calibration":
        calibration.pop("hybrid")
    if problem == "metadata":
        metadata = metadata.iloc[:-1]
    if problem == "extra_candidate":
        perf.loc[len(perf)] = ["unfrozen", 2.0]
    if problem == "comparison":
        protocol["comparisons"] = [["gnn", "unfrozen"]]
    with pytest.raises(ValueError):
        write_final_report(tmp_path, protocol, pred, metadata, perf, calibration)
    assert list(tmp_path.iterdir()) == []
