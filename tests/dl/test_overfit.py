from pharmalab.dl.overfit import synthetic_overfit


def test_synthetic_small_batch_passes_through_training_loop():
    result = synthetic_overfit()
    assert result["samples"] == 16 and result["updates"] == 500
    assert result["final_mae"] <= 0.05
    assert result["final_mae"] < result["initial_mae"]
    assert result["first_gradient_norm"] > 0
    assert result["minimum_mae_from_identical_features"] == 0
