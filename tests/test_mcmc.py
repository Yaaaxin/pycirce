"""MCMC diagnostics: R-hat and bulk ESS."""

from __future__ import annotations

import numpy as np
import pytest

import pycirce as pc
from pycirce.mcmc import ess_bulk, ess_tail, rhat


def test_iid_draws() -> None:
    x = np.random.default_rng(0).standard_normal((4, 2000))
    assert pc.rhat(x) < 1.01
    assert pc.ess_bulk(x) == pytest.approx(8000, rel=0.15)


def test_non_mixing_chains_are_flagged() -> None:
    rng = np.random.default_rng(1)
    x = rng.standard_normal((4, 1000)) + np.array([0.0, 0.0, 0.0, 2.0])[:, None]
    assert pc.rhat(x) > 1.1


def test_tail_rhat_detects_different_scales() -> None:
    rng = np.random.default_rng(2)
    x = rng.standard_normal((4, 2000)) * np.array([1.0, 1.0, 1.0, 3.0])[:, None]
    assert pc.rhat(x) > 1.01


def test_ess_of_ar1_chain() -> None:
    rng = np.random.default_rng(3)
    rho, n, chains = 0.9, 20_000, 4
    x = np.empty((chains, n))
    x[:, 0] = rng.standard_normal(chains)
    noise = rng.standard_normal((chains, n)) * np.sqrt(1 - rho**2)
    for t in range(1, n):
        x[:, t] = rho * x[:, t - 1] + noise[:, t]
    assert pc.ess_bulk(x) == pytest.approx(chains * n * (1 - rho) / (1 + rho), rel=0.25)


def test_degenerate_and_invalid_inputs() -> None:
    assert np.isnan(pc.rhat(np.ones((2, 10))))
    assert np.isnan(pc.ess_bulk(np.ones((2, 10))))
    with pytest.raises(pc.CirceDataError):
        pc.rhat(np.ones(10))
    with pytest.raises(pc.CirceDataError):
        pc.ess_bulk(np.full((2, 10), np.nan))


def _ar(phi: float, shape: tuple[int, int], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = np.zeros(shape)
    e = rng.standard_normal(shape)
    for t in range(1, shape[1]):
        x[:, t] = phi * x[:, t - 1] + e[:, t]
    return x


def test_split_rhat_detects_a_trend_within_chains() -> None:
    """Review: no test distinguished split from non-split R-hat."""
    rng = np.random.default_rng(1)
    # every chain drifts the same way: chain means agree, halves do not
    x = rng.standard_normal((4, 1000)) + np.linspace(-1.0, 1.0, 1000)[None, :]
    assert rhat(x) > 1.05
    assert ess_bulk(x) < 0.5 * x.size


def test_ess_tail_of_independent_draws() -> None:
    x = np.random.default_rng(2).standard_normal((4, 2000))
    assert 0.8 * x.size < ess_tail(x) < 1.2 * x.size
    assert np.isnan(ess_tail(np.ones((2, 10))))


ARVIZ_CASES = {
    "iid": np.random.default_rng(0).standard_normal((4, 1000)),
    "ar": _ar(0.985, (4, 4000), 0),
    "odd": np.random.default_rng(3).standard_normal((3, 77)).cumsum(axis=1) * 0.1,
    "shifted": np.random.default_rng(4).standard_normal((4, 300)) + np.arange(4)[:, None] * 0.5,
    "cauchy": np.random.default_rng(5).standard_cauchy((4, 1000)),
}


@pytest.mark.parametrize("case", sorted(ARVIZ_CASES))
def test_matches_arviz(case: str) -> None:
    """Exact agreement with ArviZ (Stan's estimators) when ArviZ >= 1 is installed."""
    az = pytest.importorskip("arviz")
    if int(az.__version__.split(".")[0]) < 1:
        pytest.skip("ArviZ >= 1.0 API required")
    x = ARVIZ_CASES[case]
    assert rhat(x) == pytest.approx(float(az.rhat(x)), rel=1e-10)
    assert ess_bulk(x) == pytest.approx(float(az.ess(x, method="bulk")), rel=1e-10)
    assert ess_tail(x) == pytest.approx(
        float(az.ess(x, method="tail", prob=(0.05, 0.95))), rel=1e-10
    )
