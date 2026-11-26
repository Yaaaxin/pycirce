"""Bayesian CIRCE: Gibbs sampler (fast tests) and PyMC NUTS (slow tests)."""

from __future__ import annotations

import numpy as np
import pytest

import pycirce as pc
from tests.conftest import make_problem


def test_prior_validation() -> None:
    mean, prec, shape, rate = pc.NIGPrior().arrays(3)
    assert mean.shape == prec.shape == shape.shape == rate.shape == (3,)
    with pytest.raises(pc.CirceDataError):
        pc.NIGPrior(shape=0.0).arrays(1)
    with pytest.raises(pc.CirceDataError):
        pc.NIGPrior(mean=float("nan")).arrays(1)
    with pytest.raises(pc.CirceDataError, match="scalar or 3"):
        pc.NIGPrior(rate=(0.1, 0.2)).arrays(3)
    with pytest.raises(pc.CirceDataError):
        pc.NIGPrior.unit_free(make_problem(1, "diagonal").data, epsilon=0.0)


def test_gibbs_matches_closed_form_when_latents_are_observed() -> None:
    """With s -> 0 and h = 1, a_i = r_i and the posterior is normal-inverse-gamma."""
    rng = np.random.default_rng(0)
    n = 40
    r = 0.3 + 0.5 * rng.standard_normal(n)
    data = pc.CirceData.from_arrays(r, np.ones((n, 1)), np.full(n, 1e-6))
    prior = pc.NIGPrior(mean=0.0, precision=1.0, shape=3.0, rate=0.5)
    post = pc.sample_gibbs(data, prior=prior, chains=4, draws=5000, warmup=500, rng=1)
    a_n, g_n = 1.0 + n, 3.0 + n / 2
    rbar = r.mean()
    mu_n = n * rbar / a_n
    psi_n = 0.5 + 0.5 * np.sum((r - rbar) ** 2) + 0.5 * n * rbar**2 / a_n
    var_mean = psi_n / (g_n - 1)
    var_sd = var_mean / np.sqrt(g_n - 2)
    b_sd = np.sqrt(var_mean / a_n)
    rh, ess, _ = post.diagnostics()
    assert np.all(rh < 1.01)
    assert post.b.mean() == pytest.approx(mu_n, abs=4 * b_sd / np.sqrt(ess[0]))
    assert post.b.std() == pytest.approx(np.sqrt(psi_n / (g_n - 1) / a_n), rel=0.05)
    assert post.C[..., 0, 0].mean() == pytest.approx(var_mean, abs=4 * var_sd / np.sqrt(ess[1]))


def test_gibbs_matches_grid_posterior_with_measurement_noise() -> None:
    """Independent check of the latent conditioning: d = 1, mixed-sign h, real noise.

    The exact posterior of (b, v) is computed on a grid from the marginal likelihood
    ``r_i ~ N(h_i b, h_i^2 v + s_i^2)`` and the normal-inverse-gamma prior.
    """
    rng = np.random.default_rng(11)
    n = 12
    h = rng.uniform(0.5, 1.5, n) * rng.choice([-1.0, 1.0], n)
    s = np.full(n, 0.2)
    truth = pc.CirceParams.from_arrays([0.3], [0.09])
    data = pc.simulate(h[:, None], s, truth, rng=rng)
    prior = pc.NIGPrior(mean=0.0, precision=1.0, shape=3.0, rate=0.3)
    b = np.linspace(-1.5, 2.0, 701)[:, None]
    v = np.linspace(1e-4, 1.5, 900)[None, :]
    var = h[:, None, None] ** 2 * v[None] + s[:, None, None] ** 2
    loglik = -0.5 * np.sum(
        np.log(var) + (data.r[:, None, None] - h[:, None, None] * b[None]) ** 2 / var, axis=0
    )
    logprior = -(3.0 + 1.0) * np.log(v) - 0.3 / v - 0.5 * np.log(v) - 0.5 * 1.0 * b**2 / v
    w = np.exp(loglik + logprior - np.max(loglik + logprior))
    w /= w.sum()
    eb = float(np.sum(w * b))
    sdb = float(np.sqrt(np.sum(w * (b - eb) ** 2)))
    ev = float(np.sum(w * v))
    cdf_v = np.cumsum(w.sum(axis=0))
    q95_v = float(v[0, np.searchsorted(cdf_v, 0.95)])
    post = pc.sample_gibbs(data, prior=prior, chains=4, draws=10_000, warmup=1000, rng=12)
    assert post.problems() == []
    draws_v = post.C[..., 0, 0].ravel()
    assert post.b.mean() == pytest.approx(eb, abs=0.01)
    assert post.b.std() == pytest.approx(sdb, rel=0.03)
    assert draws_v.mean() == pytest.approx(ev, rel=0.03)
    assert np.quantile(draws_v, 0.95) == pytest.approx(q95_v, rel=0.05)


def test_default_gibbs_prior_is_unit_free() -> None:
    """Review: the default prior used to dominate when the parameter changed units."""
    prob = make_problem(2, "diagonal", n=8, seed=3)
    sc = np.array([100.0, 0.01])
    other = pc.CirceData.from_arrays(prob.data.r, prob.data.H / sc, prob.data.s)
    a = pc.sample_gibbs(prob.data, chains=2, draws=200, warmup=50, rng=4)
    b = pc.sample_gibbs(other, chains=2, draws=200, warmup=50, rng=4)
    np.testing.assert_allclose(b.b, a.b * sc, rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(
        b.C[..., [0, 1], [0, 1]], a.C[..., [0, 1], [0, 1]] * sc**2, rtol=1e-8
    )
    assert "InvGamma" in a.summary()


def test_gibbs_posterior_is_close_to_mle_at_large_n() -> None:
    prob = make_problem(2, "diagonal", n=2000, seed=4)
    post = pc.sample_gibbs(prob.data, chains=4, draws=3000, warmup=1000, rng=2)
    mle = pc.fit_mle(prob.data)
    nat = post.natural().reshape(-1, 4)
    z = (nat.mean(axis=0) - mle.params.natural()) / nat.std(axis=0)
    assert np.all(np.abs(z) < 0.5)
    assert post.problems() == []


def test_gibbs_is_reproducible_and_validated() -> None:
    data = make_problem(1, "diagonal", n=30).data
    a = pc.sample_gibbs(data, chains=1, draws=20, warmup=5, rng=3)
    b = pc.sample_gibbs(data, chains=1, draws=20, warmup=5, rng=3)
    np.testing.assert_array_equal(a.b, b.b)
    thinned = pc.sample_gibbs(data, chains=1, draws=10, warmup=0, thin=3, rng=3)
    assert thinned.b.shape == (1, 10, 1)
    with pytest.raises(pc.CirceDataError):
        pc.sample_gibbs(data, draws=2, rng=0)


def _fake_posterior(structure: str, shift: float = 0.0) -> pc.PosteriorSamples:
    rng = np.random.default_rng(0)
    b = rng.standard_normal((4, 2000, 2)) * 0.1 + np.array([shift, 0.0, 0.0, 0.0])[:, None, None]
    C = np.tile(np.array([[0.04, 0.01], [0.01, 0.09]]), (4, 2000, 1, 1))
    if structure == "diagonal":
        C[..., 0, 1] = C[..., 1, 0] = 0.0
    return pc.PosteriorSamples(
        b=b,
        C=C,
        structure=pc.CovarianceStructure(structure),
        method="test",
        param_names=("u", "w"),
        n_divergences=0,
    )


def test_posterior_containers() -> None:
    full = _fake_posterior("full")
    assert full.natural().shape == (4, 2000, 5)
    assert full.labels[2:] == ("C[u,u]", "C[w,u]", "C[w,w]")
    np.testing.assert_allclose(full.natural()[0, 0, 2:], [0.04, 0.01, 0.09])
    diag = _fake_posterior("diagonal")
    assert diag.natural().shape == (4, 2000, 4)
    assert diag.problems() == []  # constant variance draws are skipped
    assert "WARNING" not in diag.summary()
    shifted = _fake_posterior("diagonal", shift=3.0)
    assert "R-hat" in shifted.problems()[0]
    assert "WARNING" in shifted.summary()
    with pytest.raises(pc.CirceDataError):
        diag.summary(level=2.0)


def test_low_effective_sample_size_is_reported() -> None:
    """Review: AR(0.985) chains have R-hat < 1.01 but only ~100 effective draws."""
    rng = np.random.default_rng(0)
    x = np.zeros((4, 4000))
    e = rng.standard_normal((4, 4000))
    for t in range(1, 4000):
        x[:, t] = 0.985 * x[:, t - 1] + e[:, t]
    post = pc.PosteriorSamples(
        b=x[..., None],
        C=np.tile(np.abs(rng.standard_normal((4, 4000)))[..., None, None] + 0.1, (1, 1, 1, 1)),
        structure=pc.CovarianceStructure.DIAGONAL,
        method="test",
        param_names=("u",),
        n_divergences=2,
    )
    _, eb, _ = post.diagnostics()
    assert eb[0] < 400  # R-hat alone can pass on such chains (1.0085 in the review)
    problems = post.problems()
    assert any("ESS" in p and "b[u]" in p for p in problems)
    assert any("divergent" in p for p in problems)


def test_posterior_predictive() -> None:
    post = _fake_posterior("full")
    H = np.array([[1.0, 0.0], [0.5, 2.0]])
    x = post.predictive_samples(H, [0.1, 0.1], rng=1)
    assert x.shape == (8000, 2)
    thin = post.predictive_samples(H, [0.1, 0.1], rng=1, max_draws=10)
    assert thin.shape == (10, 2)
    with pytest.raises(pc.CirceDataError):
        post.predictive_samples(np.ones((2, 3)), [0.1, 0.1], rng=1)
    with pytest.raises(pc.CirceDataError, match="max_draws"):
        post.predictive_samples(H, [0.1, 0.1], rng=1, max_draws=1)
    with pytest.raises(pc.CirceDataError, match="max_draws"):
        pc.bayes_predictor(lambda d: post, rng=0, max_draws=0)


def test_bayes_predictor_in_group_validation() -> None:
    rng = np.random.default_rng(5)
    H, groups = pc.make_grouped_design(3, 20, 1, rng=rng, within_sd=0.5)
    truth = pc.CirceParams.from_arrays([0.2], [0.09])
    data = pc.simulate(H, np.full(60, 0.1), truth, rng=rng, groups=groups)
    pred = pc.bayes_predictor(
        lambda d: pc.sample_gibbs(d, chains=2, draws=2000, warmup=300, rng=6), rng=7
    )
    _, pooled = pc.leave_one_group_out_evaluation(data, pred)
    assert np.isfinite(pooled.crps)
    assert 0.6 <= pooled.coverage <= 1.0


def test_bayes_predictor_warns_on_failed_checks() -> None:
    bad = _fake_posterior("diagonal", shift=3.0)
    pred = pc.bayes_predictor(lambda d: bad, rng=0)
    data = make_problem(2, "diagonal", n=10).data
    with pytest.warns(pc.ConvergenceWarning, match="R-hat"):
        pred(data, data.H, data.s)
