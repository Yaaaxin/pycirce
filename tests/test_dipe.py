"""Linearised DIPE and the CIRCE-DIPE comparison."""

from __future__ import annotations

import numpy as np
import pytest

import pycirce as pc
from pycirce.dipe import predictive_interval, predictive_samples


def test_range_is_step_quantile_of_matching_values() -> None:
    r = np.arange(1.0, 101.0)
    data = pc.CirceData.from_arrays(r, np.full((100, 1), 2.0), np.ones(100))
    res = pc.fit_dipe(data)
    theta = r / 2.0
    # smallest theta with empirical CDF >= 2.5 % is theta_(3); >= 97.5 % is theta_(98)
    assert (res.lower[0], res.upper[0]) == (theta[2], theta[97])
    assert res.n_used == (100,)
    assert res.n_excluded == (0,)
    assert res.drivers == (("2", "97"),)  # default test ids are 0-based row numbers
    np.testing.assert_array_equal(res.matching_values[0], theta)
    lin = pc.fit_dipe(data, quantile_method="linear")
    np.testing.assert_allclose([lin.lower[0], lin.upper[0]], np.quantile(theta, [0.025, 0.975]))


@pytest.mark.parametrize("n", [5, 10, 20, 39, 41, 100, 333])
def test_range_bounds_at_least_level_of_the_matching_values(n: int) -> None:
    """Review: linear interpolation bounded only 60 % of the values at n = 5."""
    rng = np.random.default_rng(n)
    data = pc.CirceData.from_arrays(rng.standard_normal(n), rng.uniform(0.5, 2, (n, 1)), np.ones(n))
    res = pc.fit_dipe(data)
    theta = res.matching_values[0]
    inside = np.mean((theta >= res.lower[0]) & (theta <= res.upper[0]))
    assert inside >= 0.95
    if n <= 40:
        assert (res.lower[0], res.upper[0]) == (theta[0], theta[-1])


def test_weakly_sensitive_experiment_does_not_set_the_range() -> None:
    """Review: one experiment with h = 1e-6 and noise 1e-3 pushed the bound to ~90."""
    rng = np.random.default_rng(0)
    h = np.append(rng.uniform(0.5, 1.5, 29), 1e-6)
    r = h * rng.normal(0.1, 0.1, 30) + rng.normal(0, 1e-3, 30)
    data = pc.CirceData.from_arrays(r, h[:, None], np.full(30, 1e-3))
    res = pc.fit_dipe(data)
    assert res.n_excluded == (1,)
    assert res.upper[0] < 1.0
    raw = pc.fit_dipe(data, min_rel_sensitivity=0.0)
    assert max(abs(raw.lower[0]), abs(raw.upper[0])) > 10.0
    assert "29" in raw.drivers[0]  # the culprit is reported


def test_sign_of_sensitivity_does_not_matter() -> None:
    rng = np.random.default_rng(0)
    r = rng.standard_normal(50)
    h = rng.uniform(0.5, 2.0, 50)
    a = pc.fit_dipe(pc.CirceData.from_arrays(r, h[:, None], np.ones(50)))
    b = pc.fit_dipe(pc.CirceData.from_arrays(-r, -h[:, None], np.ones(50)))
    np.testing.assert_allclose([a.lower, a.upper], [b.lower, b.upper])


def test_insensitive_experiments_are_excluded() -> None:
    H = np.array([[1.0, 0.0], [2.0, 0.0], [1.0, 1.0], [0.5, 0.0]])
    data = pc.CirceData.from_arrays([1.0, 2.0, 3.0, 4.0], H, np.ones(4))
    with pytest.raises(pc.CirceDataError, match="p1"):
        pc.fit_dipe(data)
    H[1, 1] = 1.0
    res = pc.fit_dipe(pc.CirceData.from_arrays([1.0, 2.0, 3.0, 4.0], H, np.ones(4)))
    assert res.n_used == (4, 2)
    assert res.n_excluded == (0, 0)


def test_agrees_with_circe_when_dipe_assumptions_hold() -> None:
    """One parameter, constant sensitivity, negligible noise: both give the 95 % band of a."""
    rng = np.random.default_rng(3)
    truth = pc.CirceParams.from_arrays([0.4], [0.25])
    data = pc.simulate(np.ones((5000, 1)), np.full(5000, 1e-4), truth, rng=rng)
    cmp = pc.compare_circe_dipe(data)
    expected = [0.4 - 1.96 * 0.5, 0.4 + 1.96 * 0.5]
    np.testing.assert_allclose(cmp.circe_intervals[0], expected, atol=0.05)
    np.testing.assert_allclose(cmp.dipe_intervals[0], expected, atol=0.05)
    assert cmp.pooled_scores == {}
    assert "No group labels" in cmp.summary()


def test_absolute_scale_and_errors() -> None:
    data = pc.CirceData.from_arrays([1.0, 2.0, 3.0], np.ones((3, 1)), np.ones(3))
    res = pc.fit_dipe(data, level=0.5)
    lo, hi = res.absolute([1.0])
    assert (lo[0], hi[0]) == (res.lower[0] + 1.0, res.upper[0] + 1.0)
    with pytest.raises(pc.CirceDataError):
        res.absolute([1.0, 2.0])
    with pytest.raises(pc.CirceDataError):
        pc.fit_dipe(data, level=1.5)
    for bad in (-1.0, 1.5):
        with pytest.raises(pc.CirceDataError):
            pc.fit_dipe(data, min_rel_sensitivity=bad)


def test_envelope_and_uniform_propagation() -> None:
    res = pc.DipeResult(
        lower=np.array([-1.0, 0.0]),
        upper=np.array([2.0, 1.0]),
        level=0.95,
        n_used=(2, 2),
        n_excluded=(0, 0),
        matching_values=(np.zeros(2), np.zeros(2)),
        drivers=(("a", "b"), ("a", "b")),
    )
    H = np.array([[1.0, 1.0], [-1.0, 2.0]])
    lo, hi = predictive_interval(res, H)
    np.testing.assert_allclose(lo, [-1.0, -2.0])
    np.testing.assert_allclose(hi, [3.0, 3.0])
    x = predictive_samples(res, H, n_samples=5000, rng=0)
    assert x.shape == (5000, 2)
    assert np.all((x >= lo) & (x <= hi))
    np.testing.assert_array_equal(x, predictive_samples(res, H, n_samples=5000, rng=0))
    with pytest.raises(pc.CirceDataError):
        predictive_interval(res, np.ones((2, 3)))
    with pytest.raises(pc.CirceDataError):
        predictive_samples(res, H, n_samples=1, rng=0)


def test_predictors_and_comparison_with_groups() -> None:
    rng = np.random.default_rng(5)
    H, groups = pc.make_grouped_design(4, 20, 2, rng=rng, within_sd=0.3)
    truth = pc.CirceParams.from_arrays([0.1, -0.2], [0.09, 0.04])
    data = pc.simulate(
        H, np.full(80, 0.1), truth, rng=rng, groups=groups, param_names=["htc", "fric"]
    )
    cmp = pc.compare_circe_dipe(data, rng=1)
    assert set(cmp.pooled_scores) == {"CIRCE (MLE, Gaussian)", "DIPE envelope", "DIPE uniform"}
    assert np.isnan(cmp.pooled_scores["DIPE envelope"].crps)
    assert np.isfinite(cmp.pooled_scores["DIPE uniform"].crps)
    # DIPE attributes the whole discrepancy to each parameter: much wider than CIRCE.
    widths = {k: v.mean_width for k, v in cmp.pooled_scores.items()}
    assert widths["DIPE envelope"] > widths["CIRCE (MLE, Gaussian)"]
    text = cmp.summary()
    assert "htc" in text
    assert "Leave-one-group-out" in text
    with pytest.raises(pc.CirceDataError):
        pc.dipe_predictor(mode="box")  # type: ignore[arg-type]
    with pytest.raises(pc.CirceDataError):
        pc.compare_circe_dipe(data, level=0.0)
