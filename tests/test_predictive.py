"""Predictive scores and group-wise validation."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import integrate, stats

import pycirce as pc
from pycirce.predictive import gaussian_predictor


@pytest.mark.parametrize(("y", "mean", "sd"), [(0.0, 0.0, 1.0), (1.3, -0.2, 0.7), (-4.0, 1.0, 2.0)])
def test_gaussian_crps_matches_integral(y: float, mean: float, sd: float) -> None:
    def integrand(x: float) -> float:
        return float((stats.norm.cdf(x, mean, sd) - (x >= y)) ** 2)

    lo, hi = mean - 12 * sd, mean + 12 * sd
    numeric = (
        integrate.quad(integrand, lo, y, limit=200)[0]
        + integrate.quad(integrand, y, hi, limit=200)[0]
    )
    assert pc.gaussian_crps([y], [mean], [sd])[0] == pytest.approx(numeric, rel=1e-6)


def test_sample_crps_exact_and_convergent() -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal((7, 3))
    y = np.array([0.1, -1.0, 2.0])
    naive = np.mean(np.abs(x - y), axis=0) - 0.5 * np.mean(
        np.abs(x[:, None, :] - x[None, :, :]), axis=(0, 1)
    )
    np.testing.assert_allclose(pc.sample_crps(y, x), naive, rtol=1e-12)
    big = rng.normal(0.3, 1.5, size=(200_000, 1))
    assert pc.sample_crps([1.0], big)[0] == pytest.approx(
        pc.gaussian_crps([1.0], [0.3], [1.5])[0], rel=5e-3
    )


def test_evaluate_gaussian_sample_and_interval() -> None:
    rng = np.random.default_rng(1)
    n = 20_000
    y = rng.standard_normal(n)
    g = pc.evaluate(y, pc.GaussianPredictive(np.zeros(n), np.ones(n)))
    assert g.coverage == pytest.approx(0.95, abs=0.01)
    assert g.mean_width == pytest.approx(2 * 1.959964, rel=1e-6)
    assert g.log_score == pytest.approx(0.5 * np.log(2 * np.pi) + 0.5, abs=0.02)
    s = pc.evaluate(y[:200], pc.SamplePredictive(rng.standard_normal((4000, 200))))
    assert s.crps == pytest.approx(g.crps, rel=0.1)
    assert np.isnan(s.log_score)
    i = pc.evaluate([0.0, 2.0], pc.IntervalPredictive(np.array([-1.0, -1.0]), np.ones(2)))
    assert (i.coverage, i.mean_width) == (0.5, 2.0)
    assert np.isnan(i.crps)
    assert set(i.as_dict()) == {"n", "level", "coverage", "mean_width", "crps", "log_score"}


@pytest.mark.parametrize(
    "dist",
    [
        pc.GaussianPredictive(np.zeros(3), np.ones(3)),
        pc.GaussianPredictive(np.zeros(2), np.array([1.0, 0.0])),
        pc.IntervalPredictive(np.array([1.0, 1.0]), np.array([0.0, 2.0])),
        pc.SamplePredictive(np.zeros((1, 2))),
    ],
)
def test_evaluate_rejects_inconsistent_inputs(dist: object) -> None:
    with pytest.raises(pc.CirceDataError):
        pc.evaluate([0.0, 1.0], dist)  # type: ignore[arg-type]


def test_invalid_level_and_sd() -> None:
    with pytest.raises(pc.CirceDataError):
        pc.evaluate([0.0], pc.GaussianPredictive(np.zeros(1), np.ones(1)), level=1.0)
    with pytest.raises(pc.CirceDataError):
        pc.gaussian_crps([0.0], [0.0], [0.0])


def _grouped(seed: int = 0) -> pc.CirceData:
    rng = np.random.default_rng(seed)
    H, groups = pc.make_grouped_design(4, 15, 2, rng=rng, within_sd=0.3)
    truth = pc.CirceParams.from_arrays([0.1, -0.2], [0.09, 0.04])
    return pc.simulate(H, np.full(60, 0.1), truth, rng=rng, groups=groups)


def test_leave_one_group_out_evaluation() -> None:
    data = _grouped()
    per_group, pooled = pc.leave_one_group_out_evaluation(data, gaussian_predictor(pc.fit_mle))
    assert [g.label for g in per_group] == ["g0", "g1", "g2", "g3"]
    assert all(g.n_train == 45 for g in per_group)
    assert pooled.n == 60
    manual = np.mean([g.scores.coverage for g in per_group])  # equal group sizes
    assert pooled.coverage == pytest.approx(manual)
    assert 0.7 <= pooled.coverage <= 1.0


def test_random_split_evaluation() -> None:
    data = _grouped()
    res, pooled = pc.random_split_evaluation(
        data, gaussian_predictor(pc.fit_mle), n_splits=3, test_fraction=0.25, rng=0
    )
    assert len(res) == 3
    assert pooled.n == 45
    with pytest.raises(pc.CirceDataError):
        pc.random_split_evaluation(
            data, gaussian_predictor(pc.fit_mle), n_splits=1, test_fraction=0.001, rng=0
        )
    with pytest.raises(pc.CirceDataError):
        pc.random_split_evaluation(
            data, gaussian_predictor(pc.fit_mle), n_splits=0, test_fraction=0.5, rng=0
        )


def test_gaussian_predictor_requires_fit_result() -> None:
    data = _grouped()
    bad = gaussian_predictor(lambda d: None)
    with pytest.raises(TypeError):
        bad(data, data.H, data.s)
