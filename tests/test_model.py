"""Model quantities: likelihood, score, Fisher information, parameter validation."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

import pycirce as pc
from pycirce._linalg import tril_indices
from pycirce.model import boundary_derivative, marginal_moments
from tests.conftest import Problem, make_problem


def _with_natural(params: pc.CirceParams, theta: np.ndarray) -> pc.CirceParams:
    d = params.d
    b = theta[:d]
    if params.structure is pc.CovarianceStructure.DIAGONAL:
        return pc.CirceParams.from_arrays(b, theta[d:], params.structure)
    C = np.zeros((d, d))
    C[tril_indices(d)] = theta[d:]
    C = C + np.tril(C, -1).T
    return pc.CirceParams.from_arrays(b, C, params.structure)


def test_log_likelihood_matches_scipy(problem: Problem) -> None:
    mean, var = marginal_moments(problem.data, problem.truth)
    expected = stats.norm.logpdf(problem.data.r, loc=mean, scale=np.sqrt(var)).sum()
    assert pc.log_likelihood(problem.data, problem.truth) == pytest.approx(expected, rel=1e-12)


def test_score_matches_finite_differences(problem: Problem) -> None:
    params = problem.truth
    theta = params.natural()
    grad_b, G = pc.score(problem.data, params)
    d = params.d
    if params.structure is pc.CovarianceStructure.DIAGONAL:
        grad_c = np.diag(G)
    else:
        rows, cols = tril_indices(d)
        grad_c = np.where(rows == cols, 1.0, 2.0) * G[rows, cols]
    analytic = np.concatenate([grad_b, grad_c])
    h = 1e-6
    numeric = np.empty_like(theta)
    for j in range(theta.size):
        e = np.zeros_like(theta)
        e[j] = h
        numeric[j] = (
            pc.log_likelihood(problem.data, _with_natural(params, theta + e))
            - pc.log_likelihood(problem.data, _with_natural(params, theta - e))
        ) / (2 * h)
    np.testing.assert_allclose(analytic, numeric, rtol=1e-6, atol=1e-6)


def test_fisher_information_is_expected_negative_hessian(problem: Problem) -> None:
    """Compare with the Hessian of E_theta0[loglik(theta)], which is available in closed form."""
    data, p0 = problem.data, problem.truth
    m0, v0 = pc.predictive_moments(data.H, data.s, p0)

    def expected_loglik(theta: np.ndarray) -> float:
        m, v = pc.predictive_moments(data.H, data.s, _with_natural(p0, theta))
        return float(-0.5 * np.sum(np.log(2 * np.pi * v) + (v0 + (m0 - m) ** 2) / v))

    theta0 = p0.natural()
    k = theta0.size
    h = 1e-4
    hess = np.empty((k, k))
    for i in range(k):
        for j in range(k):
            ei = np.zeros(k)
            ej = np.zeros(k)
            ei[i] = h
            ej[j] = h
            hess[i, j] = (
                expected_loglik(theta0 + ei + ej)
                - expected_loglik(theta0 + ei - ej)
                - expected_loglik(theta0 - ei + ej)
                + expected_loglik(theta0 - ei - ej)
            ) / (4 * h * h)
    info = pc.fisher_information(data, p0)
    np.testing.assert_allclose(info, -hess, rtol=1e-4, atol=1e-3 * np.max(np.abs(info)))


def test_standard_errors_positive_and_singular_case() -> None:
    prob = make_problem(2, "full", seed=2)
    se = pc.standard_errors(prob.data, prob.truth)
    assert se.shape == (5,)
    assert np.all(se > 0)
    axis_H = np.array([[1.0, 0.0], [0.0, 1.0]] * 10)
    data = pc.CirceData.from_arrays(np.zeros(20), axis_H, np.ones(20))
    with pytest.raises(pc.IdentifiabilityError):
        pc.standard_errors(data, pc.CirceParams.from_arrays([0, 0], np.eye(2), "full"))


def test_natural_labels_follow_natural_order() -> None:
    names = ("a", "b", "c")
    labels = pc.natural_parameter_labels(names, "full")
    assert labels == (
        "b[a]",
        "b[b]",
        "b[c]",
        "C[a,a]",
        "C[b,a]",
        "C[b,b]",
        "C[c,a]",
        "C[c,b]",
        "C[c,c]",
    )
    C = np.array([[1.0, 0.1, 0.2], [0.1, 2.0, 0.3], [0.2, 0.3, 3.0]])
    p = pc.CirceParams.from_arrays([0, 0, 0], C, "full")
    np.testing.assert_array_equal(p.natural()[3:], [1.0, 0.1, 2.0, 0.2, 0.3, 3.0])
    assert pc.natural_parameter_labels(names, "diagonal")[3:] == ("C[a,a]", "C[b,b]", "C[c,c]")


class TestParamsValidation:
    def test_valid_and_read_only(self) -> None:
        p = pc.CirceParams.from_arrays([0.1, 0.2], [[0.04, 0.01], [0.01, 0.09]], "full")
        assert p.d == 2
        with pytest.raises(ValueError, match="read-only"):
            p.b[0] = 1.0
        np.testing.assert_allclose(p.std, [0.2, 0.3])
        np.testing.assert_allclose(p.correlation[0, 1], 0.01 / 0.06)
        np.testing.assert_allclose(p.mu([1.0, 1.0]), [1.1, 1.2])

    def test_correlation_is_nan_for_zero_variance(self) -> None:
        p = pc.CirceParams.from_arrays([0.0, 0.0], [0.0, 1.0])
        corr = p.correlation
        assert np.isnan(corr[0, 1])
        assert np.isnan(corr[0, 0])
        assert corr[1, 1] == 1.0

    @pytest.mark.parametrize(
        ("b", "C", "structure", "match"),
        [
            ([0.0], [[1.0, 0.0], [0.0, 1.0]], "full", "shape"),
            ([[0.0]], [[1.0]], "full", "1-D"),
            ([np.nan], [[1.0]], "full", "NaN"),
            ([0.0, 0.0], [[1.0, 0.5], [0.4, 1.0]], "full", "symmetric"),
            ([0.0, 0.0], [[1.0, 2.0], [2.0, 1.0]], "full", "semi-definite"),
            ([0.0, 0.0], [[1.0, 0.1], [0.1, 1.0]], "diagonal", "off-diagonal"),
            ([0.0, 0.0], [1.0, 1.0], "full", "only valid"),
            ([0.0], [-1.0], "diagonal", "semi-definite"),
        ],
    )
    def test_invalid(self, b: object, C: object, structure: str, match: str) -> None:
        with pytest.raises(pc.CirceDataError, match=match):
            pc.CirceParams.from_arrays(b, C, structure)  # type: ignore[arg-type]

    def test_psd_check_does_not_depend_on_units(self) -> None:
        """Review: tiny-scale indefinite matrices used to pass (absolute tolerance floor)."""
        with pytest.raises(pc.CirceDataError, match="semi-definite"):
            pc.CirceParams.from_arrays([0.0, 0.0], [[1e-14, 3e-14], [3e-14, 1e-14]], "full")
        tiny = pc.CirceParams.from_arrays([0.0, 0.0], [[1e-14, 5e-15], [5e-15, 1e-14]], "full")
        assert tiny.d == 2
        D = np.diag([1e-8, 1e8])
        R = np.array([[1.0, 0.99], [0.99, 1.0]])
        pc.CirceParams.from_arrays([0.0, 0.0], D @ R @ D, "full")  # valid, badly scaled
        with pytest.raises(pc.CirceDataError, match="semi-definite"):
            pc.CirceParams.from_arrays(
                [0.0, 0.0], D @ np.array([[1.0, 1.01], [1.01, 1.0]]) @ D, "full"
            )
        with pytest.raises(pc.CirceDataError, match="symmetric"):
            pc.CirceParams.from_arrays([0.0, 0.0], [[1e-14, 1e-14], [2e-14, 1e-14]], "full")

    def test_direct_construction_requires_read_only(self) -> None:
        with pytest.raises(pc.CirceDataError, match="read-only"):
            pc.CirceParams(np.zeros(1), np.eye(1), pc.CovarianceStructure.FULL)

    def test_mu_shape_is_checked(self) -> None:
        with pytest.raises(pc.CirceDataError, match="alpha_star"):
            pc.CirceParams.from_arrays([0.0], [1.0]).mu([0.0, 0.0])


def test_predictive_moments_rejects_invalid_noise() -> None:
    p = pc.CirceParams.from_arrays([0.0], [1.0])
    with pytest.raises(pc.CirceDataError, match="non-negative"):
        pc.predictive_moments(np.ones((2, 1)), [0.1, -0.1], p)
    with pytest.raises(pc.CirceDataError, match="finite"):
        pc.predictive_moments(np.ones((2, 1)), [0.1, np.nan], p)
    _, var = pc.predictive_moments(np.ones((1, 1)), [0.0], p)  # s = 0 is allowed
    assert var[0] == 1.0


def test_standard_errors_do_not_depend_on_units() -> None:
    """Review: the singularity test compared eigenvalues across parameters of different units."""
    prob = make_problem(2, "diagonal", seed=4)
    fit = pc.fit_mle(prob.data)
    se = pc.standard_errors(prob.data, fit.params)
    sc = np.array([1e6, 1e-6])
    data2 = pc.CirceData.from_arrays(prob.data.r, prob.data.H * sc, prob.data.s)
    p2 = pc.CirceParams.from_arrays(fit.params.b / sc, fit.params.variances / sc**2)
    se2 = pc.standard_errors(data2, p2)
    np.testing.assert_allclose(se2, se / np.concatenate([sc, sc**2]), rtol=1e-6)


def test_dimension_mismatch_is_rejected() -> None:
    data = make_problem(2, "diagonal").data
    with pytest.raises(pc.CirceDataError, match="d="):
        pc.log_likelihood(data, pc.CirceParams.from_arrays([0.0], [1.0]))
    with pytest.raises(pc.CirceDataError):
        pc.predictive_moments(
            np.ones((3, 2)), np.ones(2), pc.CirceParams.from_arrays([0.0, 0.0], [1.0, 1.0])
        )


def test_boundary_derivative_sign_and_structure() -> None:
    data = pc.CirceData.from_arrays([0.1, -0.1, 0.2, -0.2], np.ones((4, 1)), np.ones(4))
    p = pc.CirceParams.from_arrays([0.0], [0.5])
    assert boundary_derivative(data, p)[0] < 0  # mean square 0.025 < noise variance 1
    wide = pc.CirceData.from_arrays([3.0, -3.0, 2.0, -2.0], np.ones((4, 1)), np.ones(4))
    assert boundary_derivative(wide, p)[0] > 0
    with pytest.raises(pc.CirceDataError, match="diagonal"):
        boundary_derivative(data, pc.CirceParams.from_arrays([0.0], [[0.5]], "full"))
