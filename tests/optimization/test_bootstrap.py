import numpy as np
import pytest

from pharmalab.optimization.bootstrap import bootstrap_metric, paired_bootstrap_comparison


def test_group_bootstrap_matches_whole_group_draws():
    y, pred, groups = np.zeros(5), [1., 4., 7., 10., 2.], np.array([0, 0, 0, 1, 2])
    n = 257
    r = bootstrap_metric(y, pred, groups, n_resamples=n, seed=12)
    generator = np.random.default_rng(12)
    errors = np.abs(y - pred)
    trials = [np.concatenate([errors[groups == i] for i in generator.integers(3, size=3)]).mean() for _ in range(n)]
    np.testing.assert_allclose([r["ci_lower"], r["ci_upper"]], np.quantile(trials, [.025,.975]))
    assert r["group_macro_mae"] == pytest.approx((4 + 10 + 2) / 3)
    assert r["mae"] == pytest.approx(24/5)
    assert r["n_groups"] == 3


def test_bootstrap_is_reproducible():
    args = ([0., 1., 3., 4.], [9., 2., 0., 1.], [1, 4, 8, 8])
    assert bootstrap_metric(*args, seed=55) == bootstrap_metric(*args, seed=55)


def test_paired_identical_predictions():
    r = paired_bootstrap_comparison([3, 2, 1, 0], [-2, 3, 1, 0], [-2, 3, 1, 0], ["a","a","b","c"])
    assert (r["delta_mae"], r["ci_lower"], r["ci_upper"]) == (0.,0.,0.)


def test_paired_resampling_keeps_group_draws_in_common():
    a = paired_bootstrap_comparison([0.,0.,0.], [4., 8., 2.], [3.,7.,1.], [3,3,2])
    assert (a["delta_mae"], a["ci_lower"], a["ci_upper"]) == (1., 1., 1.)


@pytest.mark.parametrize("args", [([0.], [np.nan], [2]), ([0.], [1.], [np.nan]), ([0.,0.], [1.,2.], [1])])
def test_invalid_bootstrap(args):
    with pytest.raises(ValueError):
        bootstrap_metric(*args)
