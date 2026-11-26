"""Bayesian CIRCE with PyMC NUTS (skipped when PyMC is not installed)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import pycirce as pc
from tests.conftest import make_problem

pymc = pytest.importorskip("pymc")
SLOW_FILTERS = [
    "ignore::UserWarning",
    "ignore::FutureWarning",
    "ignore::DeprecationWarning",
    "ignore::RuntimeWarning",
]


@pytest.mark.slow
@pytest.mark.filterwarnings(*SLOW_FILTERS)
def test_nuts_model_likelihood_equals_pycirce() -> None:
    data = make_problem(2, "diagonal", n=50, seed=9).data
    model = pc.build_nuts_model(data, "diagonal")
    logp = model.compile_logp(vars=[model["r"]], sum=True)
    point = {"b": np.array([0.1, -0.2]), "sd_log__": np.log(np.array([0.3, 0.4]))}
    params = pc.CirceParams.from_arrays([0.1, -0.2], [0.09, 0.16])
    assert float(logp(point)) == pytest.approx(pc.log_likelihood(data, params), rel=1e-10)


@pytest.mark.slow
@pytest.mark.filterwarnings(*SLOW_FILTERS)
@pytest.mark.parametrize("structure", ["diagonal", "full"])
def test_nuts_posterior_is_close_to_mle(structure: str) -> None:
    prob = make_problem(2, structure, n=400, seed=10)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        post = pc.sample_nuts(
            prob.data, structure, chains=2, draws=500, tune=500, random_seed=11, cores=1
        )
    mle = pc.fit_mle(prob.data, structure)
    nat = post.natural().reshape(-1, post.natural().shape[-1])
    z = (nat.mean(axis=0) - mle.params.natural()) / nat.std(axis=0)
    assert np.all(np.abs(z) < 1.0), z
    rh, ess, tail = post.diagnostics()
    assert np.all(rh < 1.02)
    assert np.all(ess > 100)
    assert np.all(tail > 100)
    assert post.n_divergences == 0
    assert "HalfNormal" in post.summary()


@pytest.mark.slow
@pytest.mark.filterwarnings(*SLOW_FILTERS)
def test_nuts_full_loglik_matches_package() -> None:
    """Review: only the diagonal structure was checked against log_likelihood."""
    prob = make_problem(3, "full", n=40, seed=5)
    model = pc.build_nuts_model(prob.data, "full")
    rng = np.random.default_rng(0)
    A = rng.standard_normal((3, 3)) * 0.3
    C = A @ A.T + 0.01 * np.eye(3)
    b = rng.standard_normal(3) * 0.1
    L = np.linalg.cholesky(C)
    rows, cols = np.tril_indices(3)
    packed = L[rows, cols].copy()
    diag = rows == cols  # PyMC stores the diagonal of the packed factor on the log scale
    packed[diag] = np.log(packed[diag])
    point = model.initial_point()
    point["b"] = b
    point["C_cholesky-cov-packed__"] = packed
    ll = float(model.compile_logp(vars=[model["r"]], sum=True)(point))
    ref = pc.log_likelihood(prob.data, pc.CirceParams.from_arrays(b, C, "full"))
    assert ll == pytest.approx(ref, rel=1e-9)


def test_nuts_default_priors_are_unit_free() -> None:
    data = make_problem(2, "diagonal", n=10).data
    sc = np.array([100.0, 0.01])
    other = pc.CirceData.from_arrays(data.r, data.H / sc, data.s)
    b0, s0 = pc.nuts_prior_scales(data, None, None)
    b1, s1 = pc.nuts_prior_scales(other, None, None)
    np.testing.assert_allclose(b1, b0 * sc)
    np.testing.assert_allclose(s1, s0 * sc)
    np.testing.assert_allclose(pc.nuts_prior_scales(data, 2.0, [1.0, 3.0])[1], [1.0, 3.0])


def test_nuts_argument_validation() -> None:
    data = make_problem(1, "diagonal", n=10).data
    with pytest.raises(pc.CirceDataError):
        pc.build_nuts_model(data, b_sd=0.0)
    with pytest.raises(pc.CirceDataError, match="scalar or 1"):
        pc.build_nuts_model(data, b_sd=[1.0, 2.0])
    with pytest.raises(pc.CirceDataError, match="two parameters"):
        pc.build_nuts_model(data, "full")
    with pytest.raises(pc.CirceDataError):
        pc.build_nuts_model(data, eta=0.0)
    with pytest.raises(pc.CirceDataError):
        pc.sample_nuts(data, target_accept=1.5, random_seed=0)
