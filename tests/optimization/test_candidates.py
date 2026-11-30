import pandas as pd
import pytest

from pharmalab.optimization.candidates import select_candidates
from src.optimize_models import configuration, DEFAULT_CONFIG


def records():
    names = ["extra_trees", "xgboost", "lasso", "mlp_small", "svr", "dummy_median"]
    return pd.DataFrame({
        "model_name": names, "feature_set": "combined", "cv_mae_mean": [.82, .8, 1.2, .9, 1.15, 1.9],
        "cv_rmse_mean": 1.3, "validation_mae": [.7, .9, 1.1, .88, 1.2, 1.8], "status": "success",
        "model_sha256": "model", "dataset_sha256": "source", "cv_folds_sha256": "folds", "artifact_path": names,
    })


def test_four_families_chosen_by_cv():
    selected = select_candidates(records())
    assert selected.model_name.to_list() == ["xgboost", "mlp_small", "svr", "lasso"]
    assert "validation_mae" not in selected


def test_no_failed_candidates_or_controls():
    data = records()
    data.loc[data.model_name.eq("xgboost"), "status"] = "failed"
    assert select_candidates(data).model_name.iloc[0] == "extra_trees"


def test_secondary_fold_rmse_breaks_tie():
    data = records()
    data.loc[:1, "cv_mae_mean"] = .8
    data.loc[0, "cv_rmse_mean"] = 1.0
    assert select_candidates(data).model_name.iloc[0] == "extra_trees"
    pd.testing.assert_frame_equal(select_candidates(data), select_candidates(data.sample(frac=1, random_state=42)))


@pytest.mark.parametrize("column", ["cv_folds_sha256", "dataset_sha256"])
def test_mixed_sources_rejected(column):
    data = records()
    data.loc[0, column] = "old"
    with pytest.raises(ValueError, match=column):
        select_candidates(data)


def test_missing_family_is_reported():
    with pytest.raises(ValueError):
        select_candidates(records().query("model_name != 'lasso'"))


def test_test_partition_locked(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(DEFAULT_CONFIG.read_text().replace('"allow_test_evaluation": false', '"allow_test_evaluation": true'))
    with pytest.raises(ValueError):
        configuration(path)
