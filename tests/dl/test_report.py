import json
from itertools import product

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from pharmalab.dl.experiment import TrainData, ValidationData, run_cross_validation, run_final, select_loss_function
from pharmalab.dl.report import (
    ARCHITECTURES, FEATURE_SETS, LOSSES, _cv_result, _final_result, _fold_assignments, _history, comparison_tables,
)
from pharmalab.dl.report_figures import cost_figures, learning_curves, validation_figures
from pharmalab.ml.model_registry import experiment_matrix
from pharmalab.ml.report import DIAGNOSTIC
from pharmalab.schema import PROJECT_ROOT


def history():
    return pd.DataFrame({
        "epoch": [1, 2, 3], "train_loss": [3., 2., 1.], "train_online_mae": [2., 1.8, 1.2],
        "learning_rate": [.01, .009, .008], "mean_gradient_norm": [2., 1., 1.], "max_gradient_norm": [7., 4., 1.],
        "gradient_clip_count": [2, 1, 0], "optimizer_steps": [4, 4, 4], "epoch_time_seconds": [1., 1.2, 1.1],
        "samples_processed": [7] * 3, "validation_loss": [2., 1., 1.5], "validation_mae": [1.5, 1., 1.2],
        "validation_rmse": [2., 1.5, 1.7], "validation_r2": [-.2, -.1, 0],
    })


def test_clipping_frequency_uses_update_count(tmp_path):
    path = tmp_path / "history.csv"
    history().to_csv(path, index=False)
    np.testing.assert_array_equal(_history(path, 7, 2).clip_frequency, [.5, .25, 0.])
    with pytest.raises(ValueError, match="минимумом MAE"):
        _history(path, 7, 3)
    with pytest.raises(ValueError, match="Финальная история"):
        _history(path, 7)


@pytest.mark.parametrize(("column", "value"), [("samples_processed", 6), ("epoch", 3), ("gradient_clip_count", 5),
                                                ("optimizer_steps", 0), ("learning_rate", np.inf)])
def test_history_rejects_damaged_epoch(tmp_path, column, value):
    frame = history()
    frame.loc[0, column] = value
    path = tmp_path / "history.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError):
        _history(path, 7, 2)


@pytest.mark.parametrize("mapping", [[1, 2, 3], [1, 1, 3], [1, None, 3]])
def test_verified_folds_cover_only_train_in_requested_order(tmp_path, mapping):
    path = tmp_path / "cv.csv"
    pd.DataFrame({"row_id": [5, 1, 8], "cv_fold": [0, 1, 2], "structural_group_id": mapping}).to_csv(path, index=False)
    train = pd.Series([2., -3., 1.], index=[8, 1, 5])
    if mapping == [1, 2, 3]:
        assert list(_fold_assignments(path, train)) == [2, 1, 0]
        with pytest.raises(ValueError):
            _fold_assignments(path, train.rename(index={1: 11}))
    else:
        with pytest.raises(ValueError):
            _fold_assignments(path, train)


def model_scores():
    scores = {"validation_mae": 1., "validation_rmse": 2., "cv_mae_mean": 1.4, "model_size_bytes": 20,
              "oof_mae": 1.3, "status": "success", "fit_time_seconds": 4., "inference_median_ms": .2}
    classical = pd.DataFrame([{**scores, "model_name": m, "feature_set": f} for m, f in experiment_matrix()])
    classical.loc[classical.model_name.eq(DIAGNOSTIC), "validation_mae"] = .1
    rows, cv = [], []
    for architecture, feature_set in product(ARCHITECTURES, FEATURE_SETS):
        rows.append({**scores, "architecture": architecture, "model_name": f"mlp_{architecture}",
                     "feature_set": feature_set, "loss_function": "mse", "parameter_count": 50 * (len(rows) + 1)})
        for loss in LOSSES:
            cv.append({"architecture": architecture, "feature_set": feature_set, "loss_function": loss,
                       "cv_mae_mean": 1.4 if loss == "mse" else 1.6, "status": "success"})
    return pd.DataFrame(cv), pd.DataFrame(rows), classical


def test_combined_ranking_preserves_all_candidates_and_excludes_diagnostic_and_failures():
    cv, mlp, classical = model_scores()
    mlp.loc[1, ["status", "validation_mae"]] = ["failed", np.nan]
    mlp.loc[0, "validation_mae"] = .5
    tables = comparison_tables(cv, mlp, classical)
    ranking = tables["comparison_with_classical"]
    assert len(ranking) == 50
    assert ranking.iloc[0].model_name == "mlp_small"
    assert ranking.iloc[0]["rank"] == 1
    assert ranking.iloc[0].improvement_over_dummy_percent == 50
    assert ranking.loc[~ranking.selection_eligible, "rank"].isna().all()
    assert ranking.selection_eligible.sum() == 48
    assert len(tables["leaderboard"]) == 9
    assert len(tables["cv_results"]) == 18
    np.testing.assert_allclose(tables["loss_function_comparison"].huber_minus_mse, .2)
    assert tables["architecture_comparison"].configurations.sum() == 8


def test_figures_cover_each_fold_and_render_at_150_dpi(tmp_path):
    frame = history()
    frame["clip_frequency"] = frame.gradient_clip_count / frame.optimizer_steps
    learning_curves(tmp_path / "learning_curves.png", "MSE", {fold: (frame, 2) for fold in range(3)})
    pred = pd.DataFrame({"actual_logs": [-2., -1., 0.], "predicted_logs": [-1.5, -1.1, .2],
                         "residual": [-.5, .1, -.2], "absolute_error": [.5, .1, .2],
                         "nearest_train_similarity": [.13, .4, 1.]})
    validation_figures(tmp_path, pred, "Validation")
    _, scores, _ = model_scores()
    cost_figures(tmp_path, scores)
    assert {p.stem for p in tmp_path.glob("*.png")} == {
        "parity", "residual_histogram", "residual_vs_prediction", "error_vs_similarity", "mae_vs_parameters",
        "mae_vs_training_time", "learning_curves"}
    for path in tmp_path.glob("*.png"):
        with Image.open(path) as image:
            assert image.info["dpi"] == pytest.approx((150, 150), abs=.013)


def test_report_reproduces_scores_from_engine_outputs(tmp_path, monkeypatch):
    rng = np.random.default_rng(42)
    config = json.loads((PROJECT_ROOT / "configs/mlp.json").read_bytes())
    config["training"]["max_epochs"] = 2
    n_train = 30
    x, y = rng.normal(size=(n_train + 4, 17)), rng.normal(size=n_train + 4)
    idx = np.arange(len(y))
    fold_ids = idx[:n_train] % 3
    folds = [(np.flatnonzero(fold_ids != i), np.flatnonzero(fold_ids == i)) for i in range(3)]
    train = TrainData(x[:n_train], y[:n_train], idx[:n_train], folds)
    validation = ValidationData(x[n_train:], y[n_train:], idx[n_train:], np.array(["C", "CC", "CCO", "CO"]))
    provenance = {"dataset_sha256": "dataset", "split_manifest_sha256": "split", "cv_folds_sha256": "folds",
                  "config_sha256": "config", "git_commit": "revision"}
    config.update(run_dir=str(tmp_path), architecture="small", feature_set="descriptors", train=train,
                  provenance=provenance, cpu_threads=1)
    engine_scores, report_scores, predictions = [], [], {}
    base = tmp_path / "small/descriptors"
    targets = pd.Series(train.y, index=train.row_ids)
    for loss in LOSSES:
        config["loss_function"] = loss
        engine_scores.append(run_cross_validation(config))
        record, histories, predicted = _cv_result(base / "cv" / loss, "small", "descriptors", loss,
                                                   targets, pd.Series(fold_ids, index=targets.index))
        assert set(histories) == {0, 1, 2}
        report_scores.append(record)
        predictions[loss] = predicted
    chosen = select_loss_function(engine_scores)
    config["loss_function"] = chosen["loss_function"]
    monkeypatch.setattr("pharmalab.dl.experiment.benchmark_inference", lambda *a, **kw: {
        "single_median_ms": .2, "single_p95_ms": .3, "batch_size": 4, "batch_median_ms": .3, "batch_p95_ms": .4})
    result = run_final(config, chosen, validation)
    val = pd.DataFrame({"actual_logs": validation.y, "nearest_train_similarity": [.2, .3, .4, .5]},
                       index=validation.row_ids)
    args = (base / "final", "small", "descriptors", report_scores, predictions, targets, val, provenance)
    row, errors = _final_result(*args)
    assert row["loss_function"] == chosen["loss_function"]
    assert row["validation_mae"] == pytest.approx(errors.absolute_error.mean())
    assert row["parameter_count"] == result["parameter_count"]
    with (base / "final" / "preprocessor.joblib").open("ab") as stream:
        stream.write(b"X")
    with pytest.raises(ValueError, match="Контрольная сумма"):
        _final_result(*args)
