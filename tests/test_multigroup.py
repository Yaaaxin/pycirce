"""Multi-group CIRCE: estimation, Fisher information, Wald tests, NEC, AIC, identifiability."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize

import pycirce as pc
from pycirce.multigroup import _holm


def _data(variances: list[list[float]], per_group: int, seed: int) -> pc.CirceData:
    rng = np.random.default_rng(seed)
    q = len(variances)
    H, groups = pc.make_grouped_design(q, per_group, 2, rng=rng, within_sd=0.6)
    b = np.array([0.2, -0.1])
    r = np.empty(H.shape[0])
    for g in range(q):
        idx = slice(g * per_group, (g + 1) * per_group)
        truth = pc.CirceParams.from_arrays(b, variances[g])
        r[idx] = pc.simulate(H[idx], np.full(per_group, 0.05), truth, rng=rng).r
    return pc.CirceData.from_arrays(
        r, H, np.full(H.shape[0], 0.05), groups=groups, param_names=["x", "y"]
    )


def _gidx(data: pc.CirceData) -> tuple[list[str], np.ndarray]:
    labels = sorted(set(data.groups or ()))
    return labels, np.array([labels.index(g) for g in data.groups or ()])


def _nll(data: pc.CirceData, b: np.ndarray, V: np.ndarray) -> float:
    """Independent negative log-likelihood of the multi-group model."""
    _, gidx = _gidx(data)
    v = np.sum(data.H**2 * V[gidx], axis=1) + data.s**2
    return float(0.5 * np.sum(np.log(2 * np.pi * v) + (data.r - data.H @ b) ** 2 / v))


def _reference_mle(data: pc.CirceData, n_starts: int = 20) -> tuple[np.ndarray, np.ndarray, float]:
    """Independent MLE: L-BFGS-B on (b, V >= 0) with numerical gradients, multi-start."""
    labels, _ = _gidx(data)
    q, d = len(labels), data.d
    rng = np.random.default_rng(0)
    best = None
    for _ in range(n_starts):
        x0 = np.concatenate([rng.normal(0, 0.3, d), np.exp(rng.normal(-2, 1.5, q * d))])
        res = minimize(
            lambda x: _nll(data, x[:d], x[d:].reshape(q, d)),
            x0,
            method="L-BFGS-B",
            bounds=[(None, None)] * d + [(0.0, None)] * (q * d),
            options={"ftol": 1e-15, "gtol": 1e-11, "maxiter": 50_000},
        )
        if best is None or -res.fun > best[2]:
            best = (res.x[:d], res.x[d:].reshape(q, d), -float(res.fun))
    assert best is not None
    return best


# ----------------------------------------------------------------------------- estimation
def test_ecme_and_direct_match_independent_reference() -> None:
    data = _data([[0.09, 0.04], [0.25, 0.01], [0.04, 0.09]], per_group=60, seed=1)
    b, V, ll = _reference_mle(data)
    for method in ("ecme", "direct-mle"):
        fit = pc.fit_multigroup(data, method=method)
        assert fit.converged
        assert fit.method == method
        assert fit.log_likelihood >= ll - 1e-7
        np.testing.assert_allclose(fit.b, b, atol=1e-4)
        np.testing.assert_allclose(fit.variances, V, atol=1e-4)
        assert fit.identifiable.all()
        assert fit.mean_identifiable.all()
    ecme = pc.fit_multigroup(data, n_starts=1)
    trace = ecme.loglik_trace
    assert np.all(np.diff(trace) >= -1e-12 * (1 + np.abs(trace[:-1])))
    assert pc.fit_multigroup(data, method="direct-mle").loglik_trace.size == 0


def test_direct_and_ecme_agree_in_standard_errors() -> None:
    data = _data([[0.09, 0.04], [0.25, 0.01], [0.04, 0.09]], per_group=60, seed=1)
    ecme = pc.fit_multigroup(data)
    direct = pc.fit_multigroup(data, method="direct-mle")
    _, blocks = pc.multigroup_fisher_information(data, direct)
    se = np.sqrt(np.array([np.diag(np.linalg.inv(B)) for B in blocks]))
    assert np.max(np.abs(ecme.variances - direct.variances) / se) < 1e-3
    assert ecme.log_likelihood == pytest.approx(direct.log_likelihood, abs=1e-7)


def test_identical_groups_reduce_to_pooled() -> None:
    rng = np.random.default_rng(6)
    H = pc.make_design(40, 2, rng=rng)
    truth = pc.CirceParams.from_arrays([0.1, 0.2], [0.09, 0.04])
    one = pc.simulate(H, np.full(40, 0.05), truth, rng=rng)
    two = pc.CirceData.from_arrays(
        np.tile(one.r, 2), np.tile(H, (2, 1)), np.full(80, 0.05), groups=["a"] * 40 + ["b"] * 40
    )
    pooled = pc.fit_mle(one)
    fit = pc.fit_multigroup(two, method="direct-mle")
    np.testing.assert_allclose(fit.b, pooled.params.b, atol=1e-5)
    np.testing.assert_allclose(fit.variances, np.tile(pooled.params.variances, (2, 1)), atol=1e-5)


def test_boundary_variances_are_exact_zero_for_both_methods() -> None:
    data = _data([[0.09, 0.04], [0.09, 0.0]], per_group=12, seed=7)
    fits = [pc.fit_multigroup(data), pc.fit_multigroup(data, method="direct-mle")]
    assert fits[0].log_likelihood == pytest.approx(fits[1].log_likelihood, abs=1e-7)
    np.testing.assert_array_equal(fits[0].at_boundary, fits[1].at_boundary)
    assert fits[0].at_boundary.any()
    for fit in fits:
        assert np.all(fit.variances[fit.at_boundary] == 0.0)
        assert np.isinf(pc.nec_indicator(data, fit)[fit.at_boundary]).all()
        assert "(boundary)" in fit.summary()


def test_many_small_groups_run_without_numerical_warnings() -> None:
    """Review: random starts with q=25 used to overflow in the direct objective."""
    rng = np.random.default_rng(12)
    H, groups = pc.make_grouped_design(25, 3, 2, rng=rng)
    truth = pc.CirceParams.from_arrays([0.1, -0.1], [0.04, 0.02])
    sim = pc.simulate(H, np.full(H.shape[0], 0.1), truth, rng=rng)
    data = pc.CirceData.from_arrays(sim.r, H, sim.s, groups=groups)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        direct = pc.fit_multigroup(data, method="direct-mle")
        ecme = pc.fit_multigroup(data)
    assert direct.converged
    assert ecme.converged
    assert direct.log_likelihood == pytest.approx(ecme.log_likelihood, abs=1e-6)


def test_multistart_reports_disagreement_and_keeps_the_best() -> None:
    data = _data([[0.09, 0.04], [0.25, 0.01], [0.04, 0.2]], per_group=5, seed=13)
    fit = pc.fit_multigroup(data, n_starts=10, rng=1)
    assert fit.start_logliks.size == 10
    assert fit.log_likelihood == pytest.approx(np.max(fit.start_logliks), abs=1e-12)
    ref = _reference_mle(data, n_starts=40)
    assert fit.log_likelihood >= ref[2] - 1e-6


# ----------------------------------------------------------------------------- identifiability
def test_group_with_one_experiment_is_flagged() -> None:
    base = _data([[0.09, 0.04], [0.25, 0.01]], per_group=20, seed=2)
    rng = np.random.default_rng(0)
    data = pc.CirceData.from_arrays(
        np.append(base.r, 0.3),
        np.vstack([base.H, rng.standard_normal((1, 2))]),
        np.append(base.s, 0.05),
        groups=[*(base.groups or ()), "solo"],
        param_names=["x", "y"],
    )
    for method in ("ecme", "direct-mle"):
        with pytest.warns(pc.IdentifiabilityWarning, match=r"var\[solo\]\[x\], var\[solo\]\[y\]"):
            fit = pc.fit_multigroup(data, method=method)
        assert fit.converged
        np.testing.assert_array_equal(fit.identifiable[fit.groups.index("solo")], [False, False])
        assert fit.identifiable[:2].all()
        assert not fit.at_boundary[fit.groups.index("solo")].any()
        nec = pc.nec_indicator(data, fit)
        assert np.isnan(nec[fit.groups.index("solo")]).all()
        assert not np.isnan(nec[:2]).any()
        tests = pc.wald_homogeneity_tests(data, fit)
        for t in tests:
            assert np.isnan(t.statistic) == ("solo" in (t.group_a, t.group_b))
        joint = pc.wald_joint_tests(data, fit)
        assert all(t.df == 1 for t in joint)
        with pytest.warns(pc.IdentifiabilityWarning):
            fit.params_for_group("solo")


def test_zero_sensitivity_within_a_group_is_flagged_not_boundary() -> None:
    data = _data([[0.09, 0.04], [0.25, 0.01], [0.04, 0.09]], per_group=20, seed=3)
    H = np.array(data.H)
    in_g1 = np.array([g == "g1" for g in data.groups or ()])
    H[in_g1, 0] = 0.0
    data = pc.CirceData.from_arrays(data.r, H, data.s, groups=data.groups, param_names=["x", "y"])
    with pytest.warns(pc.IdentifiabilityWarning, match=r"var\[g1\]\[x\]"):
        fit = pc.fit_multigroup(data)
    assert fit.converged
    assert not fit.identifiable[1, 0]
    assert not fit.at_boundary[1, 0]
    assert np.isnan(pc.nec_indicator(data, fit)[1, 0])
    assert "not identifiable" in fit.summary()


# ----------------------------------------------------------------------------- inference
def test_fisher_blocks_match_pooled_formula() -> None:
    data = _data([[0.09, 0.04], [0.25, 0.01]], per_group=30, seed=2)
    fit = pc.fit_multigroup(data)
    I_b, blocks = pc.multigroup_fisher_information(data, fit)
    total = np.zeros((2, 2))
    for g, block in zip(fit.groups, blocks, strict=True):
        sub = data.subset(np.array([x == g for x in data.groups or ()]))
        info = pc.fisher_information(sub, fit.params_for_group(g))
        np.testing.assert_allclose(block, info[2:, 2:], rtol=1e-12)
        total += info[:2, :2]
    np.testing.assert_allclose(I_b, total, rtol=1e-12)


def test_wald_variances_match_observed_information() -> None:
    """Independent check: inverse of the numerical Hessian of the log-likelihood."""
    data = _data([[0.09, 0.04], [0.25, 0.02]], per_group=400, seed=3)
    fit = pc.fit_multigroup(data, method="direct-mle")
    d, q = 2, 2
    x0 = np.concatenate([fit.b, fit.variances.ravel()])

    def f(x: np.ndarray) -> float:
        return _nll(data, x[:d], x[d:].reshape(q, d))

    hess = np.empty((x0.size, x0.size))
    h = 1e-4 * np.maximum(np.abs(x0), 1e-2)
    for i in range(x0.size):
        for j in range(x0.size):
            ei, ej = np.eye(x0.size)[i] * h[i], np.eye(x0.size)[j] * h[j]
            hess[i, j] = (f(x0 + ei + ej) - f(x0 + ei - ej) - f(x0 - ei + ej) + f(x0 - ei - ej)) / (
                4 * h[i] * h[j]
            )
    observed_var = np.diag(np.linalg.inv(hess))
    I_b, blocks = pc.multigroup_fisher_information(data, fit)
    expected_var = np.concatenate(
        [np.diag(np.linalg.inv(I_b))] + [np.diag(np.linalg.inv(B)) for B in blocks]
    )
    np.testing.assert_allclose(expected_var, observed_var, rtol=0.25)
    nec = pc.nec_indicator(data, fit)
    np.testing.assert_allclose(
        nec, np.sqrt(observed_var[:d])[None, :] / np.sqrt(fit.variances), rtol=0.15
    )


def test_joint_test_with_two_groups_equals_pairwise_test() -> None:
    data = _data([[0.09, 0.04], [0.25, 0.02]], per_group=40, seed=3)
    fit = pc.fit_multigroup(data)
    pair = {t.parameter: t for t in pc.wald_homogeneity_tests(data, fit)}
    for joint in pc.wald_joint_tests(data, fit):
        assert joint.df == 1
        assert joint.statistic == pytest.approx(pair[joint.parameter].statistic, rel=1e-10)
        assert joint.p_value == pytest.approx(pair[joint.parameter].p_value, rel=1e-8)


def test_holm_adjustment() -> None:
    p = np.array([0.01, 0.04, 0.03, np.nan, 0.5])
    np.testing.assert_allclose(_holm(p), [0.04, 0.09, 0.09, np.nan, 0.5])
    assert np.isnan(_holm(np.array([np.nan]))).all()


def test_wald_tests_detect_clearly_different_variances() -> None:
    data = _data([[0.01, 0.04], [0.49, 0.04], [0.01, 0.04]], per_group=150, seed=4)
    fit = pc.fit_multigroup(data)
    tests = pc.wald_homogeneity_tests(data, fit)
    assert len(tests) == 6
    x = [t for t in tests if t.parameter == "x" and "g1" in (t.group_a, t.group_b)]
    assert all(t.p_holm < 1e-3 for t in x)
    assert all(t.p_holm >= t.p_value for t in tests)
    joint = {t.parameter: t for t in pc.wald_joint_tests(data, fit)}
    assert joint["x"].df == 2
    assert joint["x"].p_value < 1e-3


def test_comparison_aic_and_summary() -> None:
    data = _data([[0.09, 0.04], [0.09, 0.04]], per_group=40, seed=5)
    for method in ("ecme", "direct-mle"):
        cmp = pc.compare_pooled_multigroup(data, method=method)
        assert cmp.aic_pooled == pytest.approx(8 - 2 * cmp.pooled.log_likelihood)
        assert cmp.aic_multigroup == pytest.approx(2 * 6 - 2 * cmp.multigroup.log_likelihood)
        assert cmp.multigroup.log_likelihood >= cmp.pooled.log_likelihood - 1e-7  # nested
        text = cmp.summary()
        assert "AIC pooled" in text
        assert "joint Wald" in text
        assert "p_holm" in text


# ----------------------------------------------------------------------------- validation
def test_validation() -> None:
    data = _data([[0.09, 0.04], [0.25, 0.01]], per_group=20, seed=8)
    fit = pc.fit_multigroup(data)
    assert fit.n_starts == 10
    assert "x" in fit.summary()
    for kwargs in ({"n_starts": 0}, {"max_iter": 0}, {"score_tol": 0.0}, {"method": "gibbs"}):
        with pytest.raises(pc.CirceDataError):
            pc.fit_multigroup(data, **kwargs)
    with pytest.raises(pc.CirceDataError, match="unknown group"):
        fit.params_for_group("zzz")
    with pytest.warns(pc.ConvergenceWarning):
        pc.fit_multigroup(data, max_iter=1, n_starts=1)
    no_groups = pc.CirceData.from_arrays(data.r, data.H, data.s)
    with pytest.raises(pc.CirceDataError, match="group labels"):
        pc.fit_multigroup(no_groups)
    one_group = pc.CirceData.from_arrays(data.r, data.H, data.s, groups=["a"] * data.n)
    with pytest.raises(pc.CirceDataError, match="two groups"):
        pc.fit_multigroup(one_group)
    zero = pc.CirceData.from_arrays(data.r, np.zeros_like(data.H), data.s, groups=data.groups)
    with pytest.raises(pc.CirceDataError, match="sensitivities are zero"):
        pc.fit_multigroup(zero)
    other = _data([[0.09, 0.04], [0.25, 0.01], [0.1, 0.1]], per_group=20, seed=8)
    with pytest.raises(pc.CirceDataError, match="does not match"):
        pc.multigroup_fisher_information(other, fit)
