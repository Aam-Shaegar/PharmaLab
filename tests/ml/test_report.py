import numpy as np
import pandas as pd
import pytest

from pharmalab.ml.report import (
    DIAGNOSTIC, _predictions, error_by_group, nearest_analogues, rank_models,
)
from pharmalab.ml.evaluator import prediction_table


def score(model, features, mae, rmse=1.5, cv=1, size=32):
    return {"model_name": model, "feature_set": features, "validation_mae": mae,
            "validation_rmse": rmse, "cv_mae_mean": cv, "model_size_bytes": size, "status": "success"}


def test_ranking_ties_and_external_diagnostic():
    scores = [score("ridge", "morgan", 1), score("ridge", "combined", 1), score("lasso", "descriptors", 1, size=24),
              score("dummy_median", "dummy", 2), score(DIAGNOSTIC, "esol", .1),
              score("svr", "combined", 1, cv=2), score("knn", "descriptors", 1, rmse=1.1)]
    ranked = rank_models(scores)
    eligible = ranked[ranked.selection_eligible]
    assert ranked.iloc[0].model_name == DIAGNOSTIC
    assert list(zip(eligible.model_name, eligible.feature_set)) == [
        ("knn", "descriptors"), ("lasso", "descriptors"), ("ridge", "combined"),
        ("ridge", "morgan"), ("svr", "combined"), ("dummy_median", "dummy"),
    ]
    assert eligible.iloc[0].improvement_over_dummy_percent == 50


def test_failed_configuration_remains_in_leaderboard():
    record = {**score("svr", "combined", .1), "status": "failed"}
    board = rank_models([record, score("dummy_median", "dummy", 2)])
    assert board.iloc[-1].status == "failed"
    assert not board.iloc[-1].selection_eligible


def test_nearest_training_analogues_ties_use_row_ids():
    train = np.array([[1, 0], [1, 0], [0, 1]], dtype=np.uint8)
    query = np.array([[1, 0], [0, 1]], dtype=np.uint8)
    result = nearest_analogues(query, train, [55, 60], [5, 2, 9], count=2)
    assert list(zip(result.row_id, result.train_row_id, result.neighbor_rank)) == [
        (55, 2, 1), (55, 5, 2), (60, 9, 1), (60, 2, 2),
    ]
    np.testing.assert_array_equal(result.similarity, [1, 1, 1, 0])


def test_group_boundaries_disjoint_and_bias_sign():
    frame = pd.DataFrame({
        "actual_logs": [-6, -4, -2, 0, 1, 2], "nearest_train_similarity": [0, .3, .5, .7, .85, 1],
        "Group": ["G1"] * 6, "num_fragments": [1] * 6, "is_acyclic": [True] * 6,
        "has_charged_atoms": [False] * 6, "residual": [-2.] * 6, "absolute_error": [2.] * 6,
    })
    groups = error_by_group(frame)
    assert (groups.groupby("dimension")["count"].sum() == 6).all()
    assert groups.loc[groups.dimension.eq("solubility"), "count"].tolist() == [1, 1, 1, 3]
    assert groups.loc[groups.dimension.eq("similarity"), "count"].tolist() == [1, 1, 1, 1, 2]
    assert (groups.loc[groups["count"] > 0, ["bias", "rmse", "mae"]] == 2).all().all()
    assert groups.limited_sample.all()
    assert groups[groups["count"] == 0].mae.isna().all()


def test_prediction_join_checks_targets_coverage_and_values(tmp_path):
    path = tmp_path / "pred.csv"
    targets = pd.Series([.5, 2.], index=pd.Index([5, 9], name="row_id"))
    frame = prediction_table(np.array([9, 5]), np.array([2., .5]), np.array([3., 1.]))
    frame.to_csv(path, index=False)
    pred = _predictions(path, targets)
    assert pred.index.tolist() == [5, 9]
    assert pred.residual.tolist() == [-.5, -1]
    for altered in (frame.iloc[:1], frame.assign(row_id=[5, 5]), frame.assign(actual_logs=[2., 1.]),
                    frame.assign(predicted_logs=[np.inf, 1.])):
        altered.to_csv(path, index=False)
        with pytest.raises(ValueError):
            _predictions(path, targets)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_predictions_restore_original_precision_and_verify_saved_residual(tmp_path, dtype):
    predictions = np.array([-5.7470894, -3.801972, 0.11234567891], dtype=dtype)
    targets = pd.Series([-3.9244090954, -4.4543816995, 0.54], index=pd.Index([3, 20, 25], name="row_id"))
    frame = prediction_table(targets.index, targets.to_numpy(), predictions)
    path = tmp_path / "validation_predictions.csv"
    frame.to_csv(path, index=False)
    reconstructed = _predictions(path, targets)
    np.testing.assert_array_equal(reconstructed.predicted_logs, predictions.astype(np.float64))
    np.testing.assert_array_equal(reconstructed.residual, targets - predictions.astype(np.float64))
    frame.loc[0, "residual"] = np.nextafter(frame.at[0, "residual"], 0)
    frame["absolute_error"] = frame["residual"].abs()
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="прогнозы расходятся с остатками"):
        _predictions(path, targets)


def test_complete_report_outputs_and_external_diagnostic_ineligible(tmp_path):
    import json

    from PIL import Image

    from pharmalab.ml.metrics import calculate_metrics
    from pharmalab.ml.report import SCORE_FIELDS, _records, _write_tables_and_figures
    from pharmalab.split_files import sha256_path

    ids = pd.Index([2, 4, 8], name="row_id")
    val = pd.DataFrame({
        "actual_logs": [-4., -2., 1.], "canonical_smiles": ["CCO", "C", "COC"],
        "structural_group_id": ids, "Group": ["G1", "G3", "G2"], "is_acyclic": [True] * 3,
        "has_charged_atoms": [False] * 3, "num_fragments": [1] * 3,
        "MolWt": [46., 16., 46.], "MolLogP": [0., 1., 0.3], "nearest_train_similarity": [.2, .5, 1.],
    }, index=ids)
    train_y = pd.Series([-3., 1., 2.], index=pd.Index([1, 3, 5], name="row_id"))
    pairs = [("dummy_median", "dummy"), ("ridge", "descriptors"), (DIAGNOSTIC, "esol")]
    split = tmp_path / "data/processed/splits/hybrid_scaffold"
    split.mkdir(parents=True)
    (split / "manifest.json").write_text(json.dumps({"dataset_sha256": "source"}))
    (split / "cv_folds.csv").write_text("row_id,cv_fold\n1,0\n3,1\n5,2\n")
    for (model, features), offset in zip(pairs, [2., .5, .1], strict=True):
        directory = tmp_path / "models" / model / features
        directory.mkdir(parents=True)
        for actual, name in [(train_y, "oof_predictions.csv"), (val["actual_logs"], "validation_predictions.csv")]:
            prediction_table(actual.index, actual, actual + offset).to_csv(directory / name, index=False)
        measured = calculate_metrics(val.actual_logs, val.actual_logs + offset)
        metrics = {k: 1. for k in SCORE_FIELDS}
        metrics.update(status="success", validation_mae=measured["mae"], validation_rmse=measured["rmse"],
                       validation_r2=measured["r2"], validation_median_ae=measured["median_absolute_error"],
                       validation_bias=measured["mean_bias"], model_size_bytes=3, oof_mae=offset)
        (directory / "metrics.json").write_text(json.dumps(metrics))
        (directory / "model.joblib").write_bytes(b"abc")
        files = {f.name: sha256_path(f) for f in directory.iterdir()}
        metadata = {"model_name": model, "feature_set": features, "feature_count": 1, "test_evaluated": False,
                    "experiment_version": "1.0", "git_commit": "revision", "config_sha256": "config",
                    "split_method": "hybrid_scaffold", "dataset_sha256": "source", "random_seed": 42, "mode": "tune",
                    "split_manifest_sha256": sha256_path(split / "manifest.json"),
                    "cv_folds_sha256": sha256_path(split / "cv_folds.csv"), "output_sha256": files}
        (directory / "metadata.json").write_text(json.dumps(metadata))
    records, predictions = _records(tmp_path / "models", pairs, val, train_y, tmp_path)
    ranked = rank_models(records)
    nearest = pd.DataFrame({"row_id": ids, "train_row_id": [1, 3, 5], "train_logs": train_y.to_numpy(),
                            "train_smiles": ["CCO", "C", "COC"],
                            "neighbor_rank": [1] * 3, "similarity": val.nearest_train_similarity.to_numpy()})
    output = tmp_path / "report"
    output.mkdir()
    _write_tables_and_figures(output, ranked, predictions, val, nearest, 3)
    assert len(pd.read_csv(output / "validation_errors.csv")) == 9
    assert len(pd.read_csv(output / "nearest_train_analogues.csv")) == 6
    assert "`ridge`" in (output / "conclusions.md").read_text()
    assert not (output / "figures" / DIAGNOSTIC / "largest_errors.png").exists()
    assert len(list((output / "figures").glob("*.png"))) == 8
    for p in (output / "figures").rglob("*.png"):
        with Image.open(p) as image:
            assert image.info["dpi"] == pytest.approx((150, 150), abs=.1)
            image.verify()
    (tmp_path / "models/ridge/descriptors/validation_predictions.csv").write_text("bad")
    with pytest.raises(ValueError, match="Контрольная сумма"):
        _records(tmp_path / "models", pairs, val, train_y, tmp_path)
