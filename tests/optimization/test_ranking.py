import pandas as pd
import pytest

from pharmalab.optimization.ranking import rank_models, shortlist


def candidates():
    return pd.DataFrame({
        "model_id": ["tree", "ridge", "net", "mix", "esol"],
        "model_name": ["xgboost", "ridge", "mlp_large", "ensemble_uniform", "esol_fixed_rdkit_approx"],
        "model_family": ["tree", "linear", "mlp", "ensemble", "baseline"],
        "validation_mae": [.8, .84, .91, .79, .7], "validation_rmse": 1.1, "cv_mae": .9,
        "smiles_inference_p95_ms": [2., .2, .5, 8., .1], "inference_p95_ms": [.1, .12, .13, .20, .09],
        "model_size_bytes": [100, 50, 120, 300, 20], "status": "success",
    })


def test_ranking_is_independent_of_input_order():
    data = candidates()
    pd.testing.assert_frame_equal(rank_models(data), rank_models(data.sample(frac=1, random_state=42)))


def test_external_baseline_is_diagnostic():
    ranking = rank_models(candidates()).set_index("model_id")
    assert pd.isna(ranking.loc["esol", "rank"])
    assert ranking.loc["mix", "rank"] == 1


def test_pareto_requires_no_worse_costs_and_accuracy():
    ranked = rank_models(candidates()).set_index("model_id")
    assert not ranked.loc["net", "pareto_optimal"]
    assert ranked.loc["tree", "pareto_optimal"]


def test_lightweight_uses_smiles_latency_with_mae_budget():
    data = candidates()
    shortlist_df = shortlist(rank_models(data)).set_index("role")
    assert shortlist_df.loc["lightweight", "model_name"] == "ridge"
    data.loc[data.model_id == "ridge", "validation_mae"] = .851
    assert shortlist(rank_models(data)).set_index("role").loc["lightweight", "model_name"] == "xgboost"


def test_ensemble_only_shortlisted_if_error_improves():
    data = candidates()
    data.loc[data.model_id == "mix", "validation_mae"] = .8
    assert "best_ensemble" not in set(shortlist(rank_models(data)).role)


def test_failure_and_nonfinite_costs():
    data = candidates()
    data.loc[0, "smiles_inference_p95_ms"] = float("nan")
    with pytest.raises(ValueError):
        rank_models(data)
    data.loc[0, "status"] = "failed"
    assert not rank_models(data).set_index("model_id").loc["tree", "selection_eligible"]
