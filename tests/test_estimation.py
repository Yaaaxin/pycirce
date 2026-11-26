"""Estimators: EM, ECME and direct maximisation must agree, recover the truth, and only
report convergence at a certified maximum."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize

import pycirce as pc
from tests.conftest import Problem, make_problem

ALGORITHMS = ["em", "ecme"]


def reference_mle(
    data: pc.CirceData, *, n_starts: int = 30, seed: int = 0
) -> tuple[float, pc.CirceParams]:
    """Independent diagonal MLE: L-BFGS-B on (b, C_kk >= 0) in the original units.

    Uses only :func:`pycirce.log_likelihood` and :func:`pycirce.score`, none of the
    package's estimation code. Only meaningful on reasonably scaled problems.
    """
    d = data.d
    rng = np.random.default_rng(seed)

    def nll(x: np.ndarray) -> tuple[float, np.ndarray]:
        p = pc.CirceParams.from_arrays(x[:d], np.maximum(x[d:], 0.0))
        g_b, G = pc.score(data, p)
        return -pc.log_likelihood(data, p), -np.concatenate([g_b, np.diag(G)])

    best: tuple[float, pc.CirceParams] | None = None
    for _ in range(n_starts):
        x0 = np.concatenate([rng.normal(0, 0.5, d), np.exp(rng.normal(-2, 2, d))])
        res = minimize(
            nll,
            x0,
            jac=True,
            method="L-BFGS-B",
            bounds=[(None, None)] * d + [(0.0, None)] * d,
            options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 20_000},
        )
        ll = -float(res.fun)
        if best is None or ll > best[0]:
            best = (ll, pc.CirceParams.from_arrays(res.x[:d], np.maximum(res.x[d:], 0.0)))
    assert best is not None
    return best


def small_problem(seed: int) -> pc.CirceData:
    """Random small problem (6-19 experiments, 2-4 parameters, ~30 % zero variances)."""
    rng = np.random.default_rng(seed)
    n, d = int(rng.integers(6, 20)), int(rng.integers(2, 5))
    H = rng.standard_normal((n, d))
    sd = rng.uniform(0, 0.6, d) * rng.choice([0, 1], size=d, p=[0.3, 0.7])
    truth = pc.CirceParams.from_arrays(rng.standard_normal(d) * 0.3, sd**2)
    return pc.simulate(H, rng.uniform(0.1, 0.4, n), truth, rng=rng)


def assert_kkt(data: pc.CirceData, fit: pc.FitResult, tol: float = 2e-4) -> None:
    """Independent first-order check of a diagonal fit in the original units.

    Certification with ``score_tol = 1e-8`` bounds each information-scaled gradient
    component by ``sqrt(1e-8) = 1e-4``; the check allows twice that.
    """
    g_b, G = pc.score(data, fit.params)
    info = pc.fisher_information(data, fit.params)
    d = data.d
    scale = np.sqrt(np.diag(info))
    np.testing.assert_array_less(np.abs(g_b) / scale[:d], tol)
    for k in range(d):
        g = G[k, k] / scale[d + k]
        if fit.params.variances[k] == 0.0:
            assert g <= tol
        else:
            assert abs(g) <= tol


# ----------------------------------------------------------------------------- interior
@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_em_matches_direct_mle(problem: Problem, structure: str, algorithm: str) -> None:
    """EM/ECME and direct maximisation agree to 1e-3 standard errors."""
    em = pc.fit_em(problem.data, structure, algorithm=algorithm)  # type: ignore[arg-type]
    mle = pc.fit_mle(problem.data, structure)
    for fit in (em, mle):
        assert fit.converged
        assert fit.score_statistic <= 1e-8
        assert not any(fit.at_boundary)
    se = pc.standard_errors(problem.data, mle.params)
    diff = (em.params.natural() - mle.params.natural()) / se
    assert np.max(np.abs(diff)) < 1e-3
    assert abs(em.log_likelihood - mle.log_likelihood) <= 1e-7


def test_matches_independent_reference_optimiser() -> None:
    for seed in range(12):
        data = small_problem(seed)
        ref_ll, _ = reference_mle(data)
        for fit in (pc.fit_mle(data), pc.fit_em(data), pc.fit_em(data, algorithm="em")):
            assert fit.converged
            assert fit.log_likelihood >= ref_ll - 1e-7, (seed, fit.method)
            assert_kkt(data, fit)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_loglik_is_monotone(problem: Problem, structure: str, algorithm: str) -> None:
    fit = pc.fit_em(problem.data, structure, algorithm=algorithm, n_starts=1)  # type: ignore[arg-type]
    trace = fit.loglik_trace
    assert trace.size == fit.n_iter + 1
    assert np.all(np.diff(trace) >= -1e-12 * (1 + np.abs(trace[:-1])))
    assert trace[-1] == pytest.approx(fit.log_likelihood, abs=1e-12)
    assert not trace.flags.writeable


@pytest.mark.parametrize(
    ("d", "structure"), [(2, "diagonal"), (2, "full"), (3, "diagonal"), (3, "full")]
)
def test_recovers_truth_within_standard_errors(d: int, structure: str) -> None:
    prob = make_problem(d, structure, n=4000, seed=7 + d)
    fit = pc.fit_em(prob.data, structure, algorithm="ecme")
    se = pc.standard_errors(prob.data, fit.params)
    z = (fit.params.natural() - prob.truth.natural()) / se
    assert np.all(np.abs(z) < 4.0), z


# ----------------------------------------------------------------------------- boundary
@pytest.fixture
def boundary_data() -> pc.CirceData:
    # Sample variance of r (0.0175) is below the noise variance (1): the MLE of the
    # parameter variance is exactly 0 and the MLE of b is the mean of r, i.e. 0.
    r = np.array([0.1, -0.1, 0.2, -0.2, 0.05, -0.05])
    return pc.CirceData.from_arrays(r, np.ones((6, 1)), np.ones(6))


@pytest.mark.parametrize("method", ["em", "ecme", "direct-mle"])
def test_exact_boundary_maximum(boundary_data: pc.CirceData, structure: str, method: str) -> None:
    if method == "direct-mle":
        fit = pc.fit_mle(boundary_data, structure)
    else:
        fit = pc.fit_em(boundary_data, structure, algorithm=method)  # type: ignore[arg-type]
    assert fit.converged
    assert fit.at_boundary == (True,)
    assert fit.params.C[0, 0] == 0.0
    assert fit.params.b[0] == pytest.approx(0.0, abs=1e-12)
    assert fit.n_iter < 200
    assert "boundary" in fit.message


@pytest.mark.parametrize("method", ["em", "ecme", "direct-mle"])
def test_mixed_boundary_problem(method: str) -> None:
    """One variance at zero, the other interior: the methods agree."""
    rng = np.random.default_rng(0)
    H = pc.make_design(100, 2, rng=rng)
    truth = pc.CirceParams.from_arrays([0.2, -0.3], [0.25, 0.0])
    data = pc.simulate(H, np.full(100, 0.3), truth, rng=rng)
    ref_ll, ref = reference_mle(data)
    fit = pc.fit_mle(data) if method == "direct-mle" else pc.fit_em(data, algorithm=method)  # type: ignore[arg-type]
    assert fit.converged
    assert fit.at_boundary == (False, True)
    assert fit.params.variances[1] == 0.0
    assert fit.log_likelihood >= ref_ll - 1e-8
    np.testing.assert_allclose(fit.params.b, ref.b, atol=1e-5)
    np.testing.assert_allclose(fit.params.variances, ref.variances, atol=1e-5)
    assert_kkt(data, fit)


def test_full_structure_singular_maximum() -> None:
    """Perfectly correlated parameters: the MLE of C is singular."""
    rng = np.random.default_rng(4)
    H = pc.make_design(400, 2, rng=rng)
    truth = pc.CirceParams.from_arrays([0.1, 0.2], [[0.09, 0.06], [0.06, 0.04]], "full")
    data = pc.simulate(H, np.full(400, 0.05), truth, rng=rng)
    fits = [
        pc.fit_em(data, "full"),
        pc.fit_em(data, "full", algorithm="em"),
        pc.fit_mle(data, "full"),
    ]
    lls = [f.log_likelihood for f in fits]
    assert max(lls) - min(lls) < 1e-7
    for f in fits:
        assert f.converged
        if f.at_boundary == (True,):
            assert f.min_eigenvalue <= 1e-12 * np.max(f.params.C)


# ----------------------------------------------------------------------------- robustness
@pytest.mark.parametrize("method", ["em", "ecme", "direct-mle"])
def test_full_structure_from_a_nearly_singular_start(method: str) -> None:
    prob = make_problem(2, "full", n=200, seed=8)
    best = pc.fit_mle(prob.data, "full")
    init = pc.CirceParams.from_arrays([0.0, 0.0], [[1e-12, 0.0], [0.0, 0.2]], "full")
    if method == "direct-mle":
        fit = pc.fit_mle(prob.data, "full", init=init, n_starts=1)
    else:
        fit = pc.fit_em(prob.data, "full", init=init, n_starts=1, algorithm=method)  # type: ignore[arg-type]
    assert fit.converged
    assert fit.log_likelihood == pytest.approx(best.log_likelihood, abs=1e-6)


def test_tiny_starting_variance_is_reset() -> None:
    """Review repro A: a 1e-12 starting variance must not be reported as converged."""
    rng = np.random.default_rng(3)
    H = pc.make_design(100, 2, rng=rng)
    truth = pc.CirceParams.from_arrays([0.1, -0.2], [0.09, 0.04])
    data = pc.simulate(H, np.full(100, 0.1), truth, rng=rng)
    best = pc.fit_mle(data)
    init = pc.CirceParams.from_arrays([0.2, -0.2], [1e-12, 0.05])
    for fit in (
        pc.fit_em(data, init=init, n_starts=1),
        pc.fit_em(data, init=init, n_starts=1, algorithm="em"),
        pc.fit_mle(data, init=init, n_starts=1),
    ):
        assert fit.converged
        assert fit.log_likelihood == pytest.approx(best.log_likelihood, abs=1e-7)


@pytest.mark.parametrize("method", ["em", "ecme", "direct-mle"])
def test_estimates_are_equivariant_under_change_of_units(method: str) -> None:
    """Review repro B and property: rescaling columns of H rescales the estimates."""
    rng = np.random.default_rng(3)
    H = pc.make_design(100, 3, rng=rng)
    truth = pc.CirceParams.from_arrays([0.1, -0.2, 0.0], [0.09, 0.04, 0.0])
    data = pc.simulate(H, np.full(100, 0.1), truth, rng=rng)

    def run(d: pc.CirceData) -> pc.FitResult:
        if method == "direct-mle":
            return pc.fit_mle(d)
        return pc.fit_em(d, algorithm=method)  # type: ignore[arg-type]

    ref = run(data)
    for scale in ([1e4, 1.0, 1.0], [1e-3, 1e3, 1.0], [1.0, 1.0, 1e-3]):
        sc = np.array(scale)
        fit = run(pc.CirceData.from_arrays(data.r, data.H * sc, data.s))
        assert fit.converged
        assert fit.log_likelihood == pytest.approx(ref.log_likelihood, abs=1e-8)
        np.testing.assert_allclose(fit.params.b * sc, ref.params.b, rtol=1e-5, atol=1e-9)
        np.testing.assert_allclose(
            fit.params.variances * sc**2, ref.params.variances, rtol=1e-4, atol=1e-9
        )
        assert fit.at_boundary == ref.at_boundary
    # change of units of the response: r, H, s all multiplied by t (extreme t would
    # underflow or overflow without the internal residual unit)
    for t in (1e-5, 1e-100, 1e100):
        fit = run(pc.CirceData.from_arrays(data.r * t, data.H * t, data.s * t))
        assert fit.converged
        assert fit.log_likelihood == pytest.approx(
            ref.log_likelihood - data.n * np.log(t), rel=1e-10, abs=1e-6
        )
        np.testing.assert_allclose(fit.params.natural(), ref.params.natural(), rtol=1e-5, atol=1e-9)


@pytest.mark.parametrize("seed", [20855, 70091])
def test_direct_mle_does_not_overflow(seed: int) -> None:
    """Review: BFGS used to step to huge log standard deviations and crash."""
    data = small_problem(seed)
    fit = pc.fit_mle(data)
    assert fit.converged
    assert np.isfinite(fit.log_likelihood)
    ref_ll, _ = reference_mle(data)
    assert fit.log_likelihood >= ref_ll - 1e-7


def test_multistart_finds_the_better_maximum() -> None:
    """Seed 11: two certified local maxima; one start from the default ends at the lower."""
    data = small_problem(11)
    single = pc.fit_em(data, n_starts=1)
    multi = pc.fit_em(data)
    mle = pc.fit_mle(data)
    assert single.converged
    assert multi.converged
    assert multi.log_likelihood > single.log_likelihood + 0.1
    assert multi.log_likelihood == pytest.approx(mle.log_likelihood, abs=1e-7)
    assert multi.start_logliks.size == 10
    assert "lower value" in multi.message
    assert multi.log_likelihood == pytest.approx(np.max(multi.start_logliks), abs=1e-12)


def test_random_starts_are_reproducible() -> None:
    data = small_problem(5)
    a, b = pc.fit_mle(data, rng=3), pc.fit_mle(data, rng=3)
    np.testing.assert_array_equal(a.start_logliks, b.start_logliks)
    c, d = pc.fit_mle(data), pc.fit_mle(data)  # default: fixed seed
    np.testing.assert_array_equal(c.start_logliks, d.start_logliks)


# ----------------------------------------------------------------------------- identifiability
def test_zero_sensitivity_column_is_not_reported_as_boundary() -> None:
    rng = np.random.default_rng(0)
    H = np.column_stack([rng.standard_normal(40), np.zeros(40)])
    data = pc.simulate(
        H, np.full(40, 0.1), pc.CirceParams.from_arrays([0.1, 0.0], [0.04, 0.01]), rng=rng
    )
    for fn in (pc.fit_mle, pc.fit_em):
        with pytest.warns(pc.IdentifiabilityWarning, match=r"b\[p1\].*C\[p1,p1\]"):
            fit = fn(data)
        assert fit.converged
        assert fit.at_boundary == (False, False)
        assert fit.identifiability.unidentified == ("b[p1]", "C[p1,p1]")
        assert "not identifiable" in fit.summary()


def test_collinear_columns_warn_and_still_converge() -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal(50)
    H = np.column_stack([x, 2.0 * x])
    data = pc.simulate(
        H, np.full(50, 0.1), pc.CirceParams.from_arrays([0.1, 0.1], [0.04, 0.04]), rng=rng
    )
    with pytest.warns(pc.IdentifiabilityWarning):
        fits = [pc.fit_em(data), pc.fit_mle(data)]
    for fit in fits:
        assert fit.converged
    # identified combinations agree: the fitted marginal moments are the same
    m0, v0 = pc.predictive_moments(data.H, data.s, fits[0].params)
    m1, v1 = pc.predictive_moments(data.H, data.s, fits[1].params)
    np.testing.assert_allclose(m0, m1, atol=1e-6)
    np.testing.assert_allclose(v0, v1, rtol=1e-5)
    with pytest.raises(pc.IdentifiabilityError):
        pc.standard_errors(data, fits[0].params)


def test_full_structure_unidentified_direction_is_not_boundary() -> None:
    rng = np.random.default_rng(1)
    H = np.column_stack([rng.standard_normal(60), np.zeros(60)])
    data = pc.simulate(
        H, np.full(60, 0.1), pc.CirceParams.from_arrays([0.0, 0.0], [0.04, 0.01]), rng=rng
    )
    with pytest.warns(pc.IdentifiabilityWarning):
        fit = pc.fit_mle(data, "full")
    assert fit.converged
    assert fit.at_boundary == (False,)


@pytest.mark.parametrize("n", [1, 2])
def test_fewer_experiments_than_parameters(n: int) -> None:
    rng = np.random.default_rng(n)
    data = pc.CirceData.from_arrays(
        rng.standard_normal(n), rng.standard_normal((n, 3)), np.full(n, 0.2)
    )
    for fn in (pc.fit_mle, pc.fit_em):
        with pytest.warns(pc.IdentifiabilityWarning):
            fit = fn(data)
        assert fit.converged
        assert np.isfinite(fit.log_likelihood)
    assert not pc.check_identifiability(data).identifiable


# ----------------------------------------------------------------------------- API
def test_alpha_star_shifts_mu_only() -> None:
    prob = make_problem(2, "diagonal", seed=11)
    shifted = pc.CirceData.from_arrays(
        prob.data.r, prob.data.H, prob.data.s, alpha_star=[1.0, -2.0]
    )
    fit0 = pc.fit_em(prob.data)
    fit1 = pc.fit_em(shifted)
    np.testing.assert_allclose(fit1.params.natural(), fit0.params.natural())
    np.testing.assert_allclose(fit1.mu(), fit0.params.b + np.array([1.0, -2.0]))
    np.testing.assert_allclose(fit1.mu([0.0, 0.0]), fit0.params.b)


def test_user_init_is_used_and_validated() -> None:
    prob = make_problem(2, "diagonal", seed=5)
    start = pc.CirceParams.from_arrays([0.0, 0.0], [0.2, 0.2])
    fit = pc.fit_em(prob.data, init=start, n_starts=1)
    ref = pc.fit_em(prob.data)
    np.testing.assert_allclose(fit.params.natural(), ref.params.natural(), atol=1e-5)
    with pytest.raises(pc.CirceDataError, match="positive definite"):
        pc.fit_em(prob.data, init=pc.CirceParams.from_arrays([0.0, 0.0], [0.2, 0.0]))
    with pytest.raises(pc.CirceDataError, match="structure"):
        pc.fit_em(prob.data, "full", init=start)
    with pytest.raises(pc.CirceDataError, match="d="):
        pc.fit_mle(prob.data, init=pc.CirceParams.from_arrays([0.0], [0.2]))


def test_default_initial_params_is_equivariant() -> None:
    from pycirce.fitting import default_initial_params

    prob = make_problem(2, "diagonal", seed=2)
    sc = np.array([1e3, 1e-2])
    p0 = default_initial_params(prob.data, pc.CovarianceStructure.DIAGONAL)
    p1 = default_initial_params(
        pc.CirceData.from_arrays(prob.data.r, prob.data.H * sc, prob.data.s),
        pc.CovarianceStructure.DIAGONAL,
    )
    np.testing.assert_allclose(p1.b * sc, p0.b, rtol=1e-10)
    np.testing.assert_allclose(p1.variances * sc**2, p0.variances, rtol=1e-10)
    assert np.all(p0.variances > 0.0)


def test_invalid_options_are_rejected() -> None:
    data = make_problem(1, "diagonal").data
    with pytest.raises(pc.CirceDataError, match="algorithm"):
        pc.fit_em(data, algorithm="gibbs")  # type: ignore[arg-type]
    for kwargs in ({"max_iter": 0}, {"score_tol": 0.0}, {"n_starts": 0}):
        with pytest.raises(pc.CirceDataError):
            pc.fit_em(data, **kwargs)
        with pytest.raises(pc.CirceDataError):
            pc.fit_mle(data, **kwargs)
    with pytest.raises(pc.CirceDataError, match="structure"):
        pc.fit_em(data, "banded")
    with pytest.raises(TypeError):
        pc.fit_em(data, rng="seed")  # type: ignore[arg-type]


def test_non_convergence_warns() -> None:
    data = make_problem(2, "diagonal").data
    with pytest.warns(pc.ConvergenceWarning, match="certified"):
        fit = pc.fit_em(data, max_iter=1, n_starts=1)
    assert not fit.converged
    assert fit.n_iter == 1
    assert "not converged" in fit.message
    with pytest.warns(pc.ConvergenceWarning):
        multi = pc.fit_em(data, max_iter=1, n_starts=3)
    assert "3/3 starts not certified" in multi.message


def test_all_zero_sensitivities_are_rejected() -> None:
    data = pc.CirceData.from_arrays([0.1, 0.2], np.zeros((2, 1)), [1.0, 1.0])
    with pytest.raises(pc.CirceDataError, match="sensitivities are zero"):
        pc.fit_em(data)
    with pytest.raises(pc.CirceDataError, match="sensitivities are zero"):
        pc.fit_mle(data)


def test_summary_lists_every_parameter() -> None:
    prob = make_problem(2, "full", seed=1)
    names = ("htc", "friction")
    fit = pc.fit_em(prob.data, "full")
    for text in (fit.summary(names), fit.summary()):
        assert "converged=True" in text
    for label in pc.natural_parameter_labels(names, "full"):
        assert label in fit.summary(names)


def test_no_warning_on_a_regular_problem() -> None:
    prob = make_problem(2, "diagonal", seed=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pc.fit_em(prob.data)
        pc.fit_mle(prob.data)


# ----------------------------------------------------------------------------- review 3
def _exact_score_b(data: pc.CirceData, fit: pc.FitResult) -> float:
    """Independent score statistic of b: projection on the whitened design (QR)."""
    p = fit.params
    v = np.einsum("ij,jk,ik->i", data.H, p.C, data.H) + data.s**2
    e = data.r - data.H @ p.b
    A = data.H / np.sqrt(v)[:, None]
    Q, _ = np.linalg.qr(A / np.linalg.norm(A, axis=0))
    return float(np.sum((Q.T @ (e / np.sqrt(v))) ** 2))


def test_weakly_identified_direction_is_certified_or_rejected() -> None:
    """Review 3: the certificate ignored directions with condition number above ~1e6."""
    rng = np.random.default_rng(0)
    d, n = int(rng.integers(1, 6)), int(rng.integers(2, 25))
    H = rng.normal(size=(n, d))
    H[:, 1] = H[:, 0] * (1 + 1e-6 * rng.normal(size=n))
    s = np.exp(rng.normal(0, 0.5, n))
    var = np.where(rng.random(d) < 0.4, 0.0, np.exp(rng.normal(0, 1, d)))
    b = rng.normal(size=d)
    r = np.sum(H * (b + rng.normal(size=(n, d)) * np.sqrt(var)), axis=1) + s * rng.normal(size=n)
    data = pc.CirceData.from_arrays(r, H, s)
    best = pc.fit_mle(data, n_starts=20)
    assert best.converged
    for fit in (
        pc.fit_em(data, algorithm="em", n_starts=1),
        pc.fit_em(data, n_starts=1),
        pc.fit_mle(data, n_starts=1),
    ):
        assert fit.converged
        assert _exact_score_b(data, fit) <= 1e-6
        assert fit.log_likelihood >= best.log_likelihood - 1e-6


def test_variance_converging_to_zero_from_above_threshold() -> None:
    """Review 3: EM/ECME ran 1e5 iterations (projected steps were missing)."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=20)
    H = np.column_stack([x, x * (1 + 1e-4 * rng.normal(size=20)), rng.normal(size=20)])
    a = np.array([1.0, 2.0, 0.5]) + rng.normal(size=(20, 3)) * np.sqrt([1.0, 0.5, 0.3])
    r = np.sum(H * a, 1) + rng.normal(size=20)
    data = pc.CirceData.from_arrays(r, H, np.ones(20))
    best = pc.fit_mle(data, n_starts=1)
    for alg in ("ecme", "em"):
        fit = pc.fit_em(data, n_starts=1, algorithm=alg, max_iter=20_000)
        assert fit.converged
        assert fit.log_likelihood == pytest.approx(best.log_likelihood, abs=1e-7)


@pytest.mark.parametrize("seed", [9, 18])
def test_full_covariance_whose_maximum_is_zero(seed: int) -> None:
    """Review 3: only relative zero tests, so C ~ 1e-40 was never recognised as 0."""
    rng = np.random.default_rng(seed)
    H = rng.normal(size=(15, 3))
    data = pc.CirceData.from_arrays(H @ np.ones(3) + 0.5 * rng.normal(size=15), H, np.ones(15))
    fits = [pc.fit_mle(data, "full"), pc.fit_em(data, "full")]
    for fit in fits:
        assert fit.converged
        assert fit.at_boundary == (True,)
        assert np.all(fit.params.C == 0.0)
    assert fits[0].log_likelihood == pytest.approx(fits[1].log_likelihood, abs=1e-9)


def test_full_singular_maximum_needs_the_low_rank_polish() -> None:
    """Full-stress seed 0: one ECME start used to stall (wrong face, 6 resets)."""
    rng = np.random.default_rng(0)
    n, d = int(rng.integers(8, 30)), int(rng.integers(2, 4))
    H = rng.standard_normal((n, d))
    A = rng.standard_normal((d, d)) * 0.3
    if rng.random() < 0.4:
        A[:, 0] = 0.0
    truth = pc.CirceParams.from_arrays(rng.standard_normal(d) * 0.3, A @ A.T, "full")
    data = pc.simulate(H, rng.uniform(0.1, 0.4, n), truth, rng=rng)
    best = pc.fit_mle(data, "full")
    for alg in ("ecme", "em"):
        fit = pc.fit_em(data, "full", algorithm=alg, n_starts=1, max_iter=5000)
        assert fit.converged
        assert fit.log_likelihood == pytest.approx(best.log_likelihood, abs=1e-7)


def test_unidentified_zero_variance_is_not_a_boundary_estimate() -> None:
    """One experiment, two parameters: only h1^2 V1 + h2^2 V2 is identified.

    The residual is much smaller than the noise, so that combination is at zero; both
    variances become exactly 0, but neither may be reported as a boundary estimate.
    """
    data = pc.CirceData.from_arrays([0.01], [[1.0, 2.0]], [1.0])
    for fn in (pc.fit_mle, pc.fit_em):
        with pytest.warns(pc.IdentifiabilityWarning):
            fit = fn(data)
        assert fit.converged
        np.testing.assert_array_equal(fit.params.variances, [0.0, 0.0])
        assert fit.at_boundary == (False, False)


def test_full_em_with_a_nearly_singular_start() -> None:
    """Review-3 follow-up (seed 24): classical EM froze the mean along a direction of
    tiny variance; the mean-only scoring step (exact GLS) frees it."""
    rng = np.random.default_rng(24)
    H = rng.normal(size=(15, 3))
    s = np.exp(rng.normal(0, 0.3, 15))
    a = rng.normal(size=3) + rng.normal(size=(15, 3)) * np.sqrt([2.0, 1.0, 0.5])
    data = pc.CirceData.from_arrays(np.sum(H * a, 1) + s * rng.normal(size=15), H, s)
    init = pc.CirceParams.from_arrays(np.zeros(3), np.diag([1e-12, 1.0, 1.0]), "full")
    fit = pc.fit_em(data, "full", algorithm="em", init=init, n_starts=1, max_iter=5000)
    assert fit.converged
