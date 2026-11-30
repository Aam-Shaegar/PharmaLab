import json

import numpy as np
import pandas as pd
import pytest
import torch

from pharmalab.dl.experiment import (
    TrainData, ValidationData, load_predictor, run_cross_validation, run_final, select_loss_function,
)
from pharmalab.ml.cross_validation import build_cv_folds
from pharmalab.schema import PROJECT_ROOT


@pytest.fixture
def experiment(tmp_path):
    config = json.loads((PROJECT_ROOT / "configs/mlp.json").read_bytes())
    config["training"]["max_epochs"] = 2
    config["training"]["batch_size"] = 8
    config["cpu_threads"] = 1
    ids = np.arange(48, dtype=np.int64) * 3
    groups = np.repeat(np.arange(12), 4)
    rng = np.random.default_rng(432)
    train = TrainData(rng.normal(size=(len(ids), 17)), rng.normal(size=len(ids)), ids,
                      build_cv_folds(ids, groups), groups)
    config.update(architecture="small", feature_set="descriptors", loss_function="mse", train=train,
                  run_dir=tmp_path, provenance={"cv_folds_sha256": "unit"})
    return config


def test_oof_refit_and_deferred_validation(experiment):
    cfg = experiment
    train = cfg["train"]
    cv = run_cross_validation(cfg)
    root = cfg["run_dir"] / "small/descriptors"
    oof = pd.read_csv(root / "cv/mse/oof_predictions.csv")
    np.testing.assert_array_equal(oof.row_id, train.row_ids)
    assert set(oof.cv_fold) == {0, 1, 2}
    scores = []
    for index, (_, held) in enumerate(train.folds):
        rows = oof[oof.cv_fold == index]
        np.testing.assert_array_equal(rows.row_id, train.row_ids[held])
        scores.append(rows.absolute_error.mean())
    assert cv["cv_mae_mean"] == pytest.approx(np.mean(scores))
    assert cv["oof_mae"] == pytest.approx(oof.absolute_error.mean())
    assert cv["refit_epochs"] == np.median(cv["best_epochs"])

    def validation():
        last = torch.load(root / "final/last_checkpoint.pt", weights_only=True)
        assert last["epoch"] == cv["refit_epochs"]
        assert all(epoch["validation_mae"] is None for epoch in last["history"])
        return ValidationData(train.X[:7], train.y[:7], np.arange(7) + 150, np.array(["C"] * 7))
    result = run_final(cfg, cv, validation)
    val = pd.read_csv(root / "final/validation_predictions.csv")
    model = load_predictor(root / "final")
    np.testing.assert_allclose(model.predict(train.X[:7]), val.predicted_logs, atol=1e-6)
    assert result["validation_mae"] == pytest.approx(val.absolute_error.mean())
    cfg["resume"] = True
    assert run_cross_validation(cfg) == cv
    assert run_final(cfg, cv, lambda: pytest.fail("Завершённое обучение должно возобновляться без Validation")) == result
    with (root / "final/model.pt").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="файл"):
        run_final(cfg, cv, validation)


@pytest.mark.parametrize("mse,huber,chosen", [((1., 2.), (1., 2.), "mse"),
                                               ((1., 2.), (1., 1.), "huber"),
                                               ((.9, 2.), (1., 1.), "mse")])
def test_loss_selection_uses_cv_mae_then_rmse_then_mse(mse, huber, chosen):
    rows = [{"architecture": "medium", "feature_set": "combined", "loss_function": name,
             "cv_mae_mean": scores[0], "cv_rmse_mean": scores[1], "fit_time_seconds": 2.5}
            for name, scores in (("huber", huber), ("mse", mse))]
    selected = select_loss_function(rows)
    assert selected["loss_function"] == chosen
    assert selected["search_time_seconds"] == 5.


def test_validation_rejects_overlapping_rows_and_records_failure(experiment):
    cfg = experiment
    result = run_cross_validation(cfg)
    train = cfg["train"]
    with pytest.raises(ValueError, match="Validation"):
        run_final(cfg, result, ValidationData(train.X[:2], train.y[:2], train.row_ids[:2], np.array(["C", "C"])))
    root = cfg["run_dir"] / "small/descriptors/final"
    assert not (root / "metadata.json").exists()
    assert json.loads((root / "failure.json").read_bytes())["status"] == "failed"
