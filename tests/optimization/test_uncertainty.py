import numpy as np
import pytest

from pharmalab.optimization.uncertainty import evaluate_interval_coverage, fit_residual_intervals, predict_interval


def test_residual_quantile_and_coverage_fallback():
    c = fit_residual_intervals(np.arange(100.), np.zeros(100), np.ones(100), np.ones(100), .9)
    assert c["global_quantile"] == pytest.approx(89.1)
    assert all(b["fallback"] for b in c["bins"])
    np.testing.assert_allclose(predict_interval(5., .9, c), [-84.1, 94.1])


def test_similarity_bins_require_both_group_and_sample_counts():
    y = np.r_[np.zeros(50), np.full(50, 10.), 99.]
    c = fit_residual_intervals(y, y*0, np.r_[np.full(50,.3),np.full(50,.5),.9],
                               np.r_[np.arange(50),np.tile(1,50),9])
    assert not c["bins"][1]["fallback"]
    assert c["bins"][2]["fallback"] and c["bins"][4]["fallback"]
    assert predict_interval(3., .3, c) == (3., 3.)
    assert predict_interval(3., .5, c) == (-7., 13.)


def test_coverage_counts_boundary_and_width():
    result = evaluate_interval_coverage([0.,1.,3.], [-2.,1.,4.], [0.,3.,6.])
    assert result["coverage_probability"] == pytest.approx(2/3)
    assert result["mean_prediction_interval_width"] == 2.


@pytest.mark.parametrize("lo,hi", [([2], [1]), ([np.nan], [3]), ([], []), ([0., 1.], [3.])])
def test_invalid_intervals(lo, hi):
    with pytest.raises(ValueError):
        evaluate_interval_coverage([1], lo, hi)
