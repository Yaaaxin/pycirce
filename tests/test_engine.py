"""Internal estimation engine: scaling, likelihood, gradients, steps and certificate."""

from __future__ import annotations

import numpy as np
import pytest

import pycirce as pc
from pycirce import _engine as eng
from tests.conftest import make_problem


def _problem(structure: str, q: int = 1, seed: int = 0) -> tuple[pc.CirceData, eng.Problem]:
    prob = make_problem(3, structure, n=60, seed=seed)
    data = prob.data
    gidx = np.arange(data.n) % q
    P = eng.make_problem(data.r, data.H, data.s, gidx=gidx, q=q, full=structure == "full")
    return data, P


@pytest.mark.parametrize(("structure", "q"), [("diagonal", 1), ("diagonal", 3), ("full", 1)])
def test_standardised_loglik_matches_model(structure: str, q: int) -> None:
    data, P = _problem(structure, q)
    rng = np.random.default_rng(1)
    b = rng.standard_normal(3) * 0.2
    if structure == "full":
        A = rng.standard_normal((3, 3)) * 0.3
        V = A @ A.T
        ll_model = pc.log_likelihood(data, pc.CirceParams.from_arrays(b, V, "full"))
    else:
        V = rng.uniform(0.01, 0.2, (q, 3))
        gidx = np.arange(data.n) % q
        v = np.sum(data.H**2 * V[gidx], axis=1) + data.s**2
        e = data.r - data.H @ b
        ll_model = float(-0.5 * np.sum(np.log(2 * np.pi * v) + e**2 / v))  # independent
    bt, Vt = eng.to_std(P, b, V)
    assert eng.loglik(P, bt, Vt) + P.loglik_offset == pytest.approx(ll_model, rel=1e-12)
    np.testing.assert_allclose(P.scaling.b_from_std(bt), b)
    np.testing.assert_allclose(P.scaling.var_from_std(Vt, structure == "full"), V)


@pytest.mark.parametrize(("structure", "q"), [("diagonal", 1), ("diagonal", 3), ("full", 1)])
def test_objective_gradient_matches_finite_differences(structure: str, q: int) -> None:
    _, P = _problem(structure, q, seed=2)
    rng = np.random.default_rng(3)
    b = rng.standard_normal(3) * 0.2
    basis: np.ndarray | None
    if structure == "full":
        A = rng.standard_normal((3, 3)) * 0.5
        V, basis = A @ A.T + 0.1 * np.eye(3), np.eye(3)
    else:
        V, basis = rng.uniform(0.05, 1.0, (q, 3)), None
        V[0, 1] = 0.0  # a fixed zero: excluded from the vector
    x = eng._pack(P, b, V, basis)
    _, grad = eng._objective(x, P, V, basis)
    num = np.empty_like(x)
    for j in range(x.size):
        h = 1e-6 * max(1.0, abs(x[j]))
        xp, xm = x.copy(), x.copy()
        xp[j] += h
        xm[j] -= h
        num[j] = (eng._objective(xp, P, V, basis)[0] - eng._objective(xm, P, V, basis)[0]) / (2 * h)
    np.testing.assert_allclose(grad, num, rtol=1e-5, atol=1e-6)


def test_objective_is_finite_at_the_bounds() -> None:
    _, P = _problem("diagonal")
    V = np.full((1, 3), 0.1)
    for val in eng.LOG_SD_BOUNDS:
        x = np.concatenate([np.zeros(3), np.full(3, val)])
        f, g = eng._objective(x, P, V, None)
        assert np.isfinite(f)
        assert np.all(np.isfinite(g))


@pytest.mark.parametrize("em", [True, False])
def test_iteration_increases_loglik_and_keeps_zeros(em: bool) -> None:
    _, P = _problem("diagonal")
    b, V = np.zeros(3), np.array([[0.5, 0.0, 0.2]])
    ll = eng.loglik(P, b, V)
    for _ in range(20):
        b, V = eng._ecme_or_em_step(P, b, V, em)
        new = eng.loglik(P, b, V)
        assert new >= ll - 1e-12
        ll = new
    assert V[0, 1] == 0.0


def test_em_updates_mean_along_zero_variance_directions() -> None:
    """Without the GLS correction the mean of a zero-variance parameter would be frozen."""
    _, P = _problem("diagonal")
    b, V = np.zeros(3), np.array([[0.5, 0.0, 0.2]])
    b1, _ = eng._ecme_or_em_step(P, b, V, em=True)
    assert b1[1] != 0.0


def test_scoring_step_increases_loglik_and_stays_feasible() -> None:
    _, P = _problem("diagonal", q=3)
    b, V = np.zeros(3), np.full((3, 3), 5.0)
    ll = eng.loglik(P, b, V)
    _, V1, ll1, stepped = eng._scoring_step(P, b, V, ll)
    assert stepped
    assert ll1 > ll
    assert np.all(V1 >= 0.0)


def test_score_statistic_is_invariant_to_units() -> None:
    data, P = _problem("diagonal")
    b, V = np.full(3, 0.05), np.full((1, 3), 0.3)
    c1 = eng._certify(P, b, V, 1e-8, set())
    sc = np.array([1e3, 1.0, 1e-2])
    P2 = eng.make_problem(data.r, data.H * sc, data.s)
    bo, Vo = P.scaling.b_from_std(b), P.scaling.var_from_std(V, False)
    c2 = eng._certify(P2, *eng.to_std(P2, bo / sc, Vo / sc**2), 1e-8, set())
    assert c2.score_stat == pytest.approx(c1.score_stat, rel=1e-8)


def test_design_statistics_handle_zero_and_weak_columns() -> None:
    A = np.array([[2.0, 0.0], [0.0, 0.0]])
    np.testing.assert_allclose(eng.design_pinv_diag(A), [0.25, 0.0])
    assert eng._projection_stat(A, np.array([3.0, 1.0])) == pytest.approx(9.0)
    assert eng._projection_stat(np.empty((2, 0)), np.ones(2)) == 0.0
    assert eng._ls_step(np.empty((2, 0)), np.ones(2)).size == 0
    # nearly collinear columns (condition ~1e7) are still resolved
    rng = np.random.default_rng(0)
    x = rng.standard_normal(50)
    W = np.column_stack([x, x + 1e-7 * rng.standard_normal(50)])
    u = rng.standard_normal(50)
    Q, _ = np.linalg.qr(W)  # stable reference: projection on the column space
    exact = float(np.sum((Q.T @ u) ** 2))
    assert eng._projection_stat(W, u) == pytest.approx(exact, rel=1e-6)


def test_full_structure_requires_single_group() -> None:
    data, _ = _problem("full")
    with pytest.raises(ValueError, match="single group"):
        eng.make_problem(
            data.r, data.H, data.s, gidx=np.zeros(data.n, dtype=np.intp), q=2, full=True
        )


def _stationary_on_face(P: eng.Problem, V: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ECME iterations: (near-)zero directions stay (near) zero, the rest converges."""
    b = np.zeros(P.d)
    for _ in range(3000):
        b, V = eng._ecme_or_em_step(P, b, V, em=False)
    return b, V


def test_full_structure_kkt_violation_gives_a_reset_direction() -> None:
    """A singular C whose null direction has an ascent direction is not certified."""
    _, P = _problem("full")
    b, V = _stationary_on_face(P, np.diag([0.0, 0.5, 0.5]))  # truth has variance in e_0
    cert = eng._certify(P, b, V, 1e-8, set())
    assert not cert.ok
    assert len(cert.violations) == 1
    x = cert.violations[0]
    assert isinstance(x, np.ndarray)
    assert abs(abs(x[0]) - 1.0) < 1e-12
    from collections import Counter

    counter: Counter[int] = Counter()
    V2, n = eng._apply_resets(P, V, cert.violations, 0.3, counter)
    assert n == 1
    assert V2[0, 0] == pytest.approx(V[0, 0] + 0.3 * x[0] ** 2)
    counter[-1] = eng.MAX_RESETS * P.d  # budget exhausted: no more resets
    _, n = eng._apply_resets(P, V, cert.violations, 0.3, counter)
    assert n == 0


def test_full_structure_tiny_direction_is_reset() -> None:
    _, P = _problem("full")
    b, V = _stationary_on_face(P, np.diag([1e-14, 0.5, 0.5]))
    cert = eng._certify(P, b, V, 1e-8, set())
    assert not cert.ok
    assert len(cert.violations) == 1


def test_full_polish_respects_exhausted_budget() -> None:
    _, P = _problem("full")
    V = np.diag([1e-9, 0.5, 0.5])
    b = np.zeros(3)
    ll = eng.loglik(P, b, V)
    out = eng._boundary_polish(P, b, V, ll, {-1})
    assert out[3] is False
    np.testing.assert_array_equal(out[1], V)


def test_direct_from_all_zero_full_covariance() -> None:
    r = np.array([0.1, -0.1, 0.2, -0.2, 0.05, -0.05])
    P = eng.make_problem(r, np.ones((6, 1)), np.ones(6), full=True)
    out = eng._run_direct(P, np.zeros(1), np.zeros((1, 1)), eng.Options("direct-mle"), 0.1)
    assert out.certified
    assert out.V[0, 0] == 0.0


def test_objective_returns_a_large_value_when_not_finite() -> None:
    _, P = _problem("diagonal")
    f, g = eng._objective(np.full(6, np.nan), P, np.full((1, 3), 0.1), None)
    assert f == 1e300
    assert np.all(g == 0.0)


# ----------------------------------------------------------------------------- review 3
def _block_design_problem(seed: int = 0) -> tuple[pc.CirceData, eng.Problem]:
    """Experiments sensitive either to parameter 0 or to parameters 1-2, never both.

    Then ``G_0k = sum_i w_i h_i0 h_ik = 0`` for ``k != 0`` at every point: the cross block
    of the gradient between e_0 and the rest vanishes identically.
    """
    rng = np.random.default_rng(seed)
    H = np.zeros((60, 3))
    H[:20, 0] = rng.uniform(0.5, 1.5, 20)
    H[20:, 1:] = rng.standard_normal((40, 2))
    truth = pc.CirceParams.from_arrays([0.1, 0.0, -0.1], np.diag([0.5, 0.3, 0.2]), "full")
    data = pc.simulate(H, np.full(60, 0.2), truth, rng=rng)
    return data, eng.make_problem(data.r, data.H, data.s, full=True)


def test_full_null_block_violation_alone_is_detected() -> None:
    _, P = _block_design_problem()
    b, V = _stationary_on_face(P, np.diag([0.0, 0.3, 0.2]))
    v = eng._variances(P, V)
    _, w = eng._weights(P, b, v)
    G = (P.H * w[:, None]).T @ P.H
    assert np.max(np.abs(G[0, 1:])) < 1e-12  # no cross-block violation by construction
    assert G[0, 0] > 0.0
    cert = eng._certify(P, b, V, 1e-8, set())
    assert not cert.ok
    assert len(cert.violations) == 1
    x = cert.violations[0]
    assert isinstance(x, np.ndarray)
    assert abs(abs(x[0]) - 1.0) < 1e-9


def test_full_cross_block_violation_alone_is_detected() -> None:
    """Seed 15: the null block is negative definite, only the cross block is non-zero."""
    rng = np.random.default_rng(15)
    H = rng.standard_normal((40, 2))
    th = rng.uniform(0.2, 1.3)
    u = np.array([np.cos(th), np.sin(th)])
    data = pc.simulate(
        H,
        np.full(40, 0.2),
        pc.CirceParams.from_arrays([0.1, 0.0], 0.5 * np.outer(u, u), "full"),
        rng=rng,
    )
    P = eng.make_problem(data.r, data.H, data.s, full=True)
    b, V = _stationary_on_face(P, np.diag([0.0, 0.5]))
    v = eng._variances(P, V)
    _, w = eng._weights(P, b, v)
    G = (P.H * w[:, None]).T @ P.H
    assert G[0, 0] < 0.0
    assert abs(G[0, 1]) > 0.1
    cert = eng._certify(P, b, V, 1e-8, set())
    assert not cert.ok
    assert cert.violations


def test_diagonal_kkt_violation_at_zero_is_detected() -> None:
    _, P = _problem("diagonal")
    b, V = np.zeros(3), np.array([[0.0, 0.3, 0.2]])
    for _ in range(3000):  # stationary on the face {V_0 = 0}
        b, V = eng._ecme_or_em_step(P, b, V, em=False)
    cert = eng._certify(P, b, V, 1e-8, set())
    assert not cert.ok
    assert cert.violations == [0]
    assert eng._certify(P, b, V, 1e-8, {0}).violations == []  # frozen: no reset


def test_diagonal_tiny_variance_with_ascent_is_a_reset_candidate() -> None:
    _, P = _problem("diagonal")
    b, V = np.zeros(3), np.array([[1e-14, 0.3, 0.2]])
    for _ in range(3000):  # EM steps are proportional to the variance: it stays tiny
        b, V = eng._ecme_or_em_step(P, b, V, em=False)
    assert V[0, 0] < 1e-9
    cert = eng._certify(P, b, V, 1e-8, set())
    assert cert.violations == [0]


def test_polish_keeps_a_small_variance_with_an_ascent_direction() -> None:
    _, P = _problem("diagonal")
    b, V = np.zeros(3), np.array([[1e-5, 0.3, 0.2]])  # below the polishing threshold
    ll = eng.loglik(P, b, V)
    _, V2, _, changed = eng._boundary_polish(P, b, V, ll, set())
    assert V2[0, 0] == 1e-5
    assert not changed


@pytest.mark.parametrize("method", ["ecme", "em", "direct-mle"])
def test_exact_zero_start_needs_a_reset(method: str) -> None:
    """Zeros are absorbing for EM-type steps and fixed for L-BFGS-B: only a reset helps."""
    _, P = _problem("diagonal")
    b0, c0 = eng._default_start(P)
    V0 = np.array([[0.0, c0, c0]])
    opts = eng.Options(method)  # type: ignore[arg-type]
    runner = eng._run_direct if method == "direct-mle" else eng._run_iterative
    out = runner(P, b0, V0, opts, c0)
    assert out.certified
    assert out.n_resets >= 1
    assert out.V[0, 0] > 0.0


def test_exact_zero_direction_start_needs_a_reset_full() -> None:
    """Direct maximisation keeps a zero direction fixed: only a reset can free it.

    (For EM/ECME with the full structure the Fisher-scoring step acts on all entries of
    C and can leave a zero direction by itself.)
    """
    _, P = _block_design_problem()
    b0, c0 = eng._default_start(P)
    out = eng._run_direct(P, b0, np.diag([0.0, c0, c0]), eng.Options("direct-mle"), c0)
    assert out.certified
    assert out.n_resets >= 1
    assert out.V[0, 0] > 0.0
    ecme = eng._run_iterative(P, b0, np.diag([0.0, c0, c0]), eng.Options("ecme"), c0)
    assert ecme.certified
    assert ecme.ll == pytest.approx(out.ll, abs=1e-8)


def test_cross_block_reset_direction_is_a_null_direction() -> None:
    """Review-3 follow-up: the reset direction for a cross-block violation was sometimes a
    direction of the range of C, so the null direction was never freed."""
    rng = np.random.default_rng(15)
    H = rng.standard_normal((40, 2))
    th = rng.uniform(0.2, 1.3)
    u = np.array([np.cos(th), np.sin(th)])
    truth = pc.CirceParams.from_arrays([0.1, 0.0], 0.5 * np.outer(u, u), "full")
    data = pc.simulate(H, np.full(40, 0.2), truth, rng=rng)
    P = eng.make_problem(data.r, data.H, data.s, full=True)
    b, V = _stationary_on_face(P, np.diag([0.0, 0.5]))
    cert = eng._certify(P, b, V, 1e-8, set())
    x = cert.violations[0]
    assert isinstance(x, np.ndarray)
    assert float(x @ V @ x) <= 1e-12  # in the null space of C


def test_full_direct_from_a_nearly_singular_start() -> None:
    """Review 3 repros: direct full MLE from an init with a 1e-12 eigenvalue."""
    for seed in (2, 4, 6):
        rng = np.random.default_rng(seed)
        H = rng.normal(size=(15, 3))
        s = np.exp(rng.normal(0, 0.3, 15))
        a = rng.normal(size=3) + rng.normal(size=(15, 3)) * np.sqrt([2.0, 1.0, 0.5])
        data = pc.CirceData.from_arrays(np.sum(H * a, 1) + s * rng.normal(size=15), H, s)
        init = pc.CirceParams.from_arrays(np.zeros(3), np.diag([1e-12, 1.0, 1.0]), "full")
        fit = pc.fit_mle(data, "full", init=init, n_starts=1)
        assert fit.converged


def test_cross_block_reset_with_two_null_directions() -> None:
    """With two null directions the range direction has the largest cross statistic
    (it touches every cross entry); the reset must still pick a null direction."""
    rng = np.random.default_rng(44)
    H = rng.standard_normal((60, 3))
    v = np.array([rng.uniform(0.2, 0.6), rng.uniform(0.2, 0.6), 1.0])
    v /= np.linalg.norm(v)
    truth = pc.CirceParams.from_arrays([0.1, 0.0, 0.0], 0.8 * np.outer(v, v), "full")
    data = pc.simulate(H, np.full(60, 0.2), truth, rng=rng)
    P = eng.make_problem(data.r, data.H, data.s, full=True)
    b, V = _stationary_on_face(P, np.diag([0.0, 0.0, 0.5]))
    vv = eng._variances(P, V)
    _, w = eng._weights(P, b, vv)
    G = (P.H * w[:, None]).T @ P.H
    assert np.linalg.eigvalsh(G[:2, :2])[-1] < 0.0  # only the cross block is violated
    cert = eng._certify(P, b, V, 1e-8, set())
    x = cert.violations[0]
    assert isinstance(x, np.ndarray)
    assert float(x @ V @ x) <= 1e-12


def test_projection_must_satisfy_kkt_at_zero() -> None:
    """A Newton step that overshoots below zero must not zero a variance whose derivative
    at zero is positive (it would be reset at the next check, again and again)."""
    rng = np.random.default_rng(2)
    H = rng.standard_normal((30, 2))
    data = pc.simulate(
        H, np.full(30, 0.3), pc.CirceParams.from_arrays([0.1, 0.0], [0.5, 0.3]), rng=rng
    )
    P = eng.make_problem(data.r, data.H, data.s)
    b = eng._gls(P, P.s2 + 1.0, np.zeros(2))
    V = np.array([[20.0, 0.4]])
    v = eng._variances(P, V)
    A, u, B, z = eng._whitened(P, b, v, P.Dv)
    step = eng._ls_step(B, z)
    assert step[0] < -20.0  # the full step overshoots
    projected = np.maximum(V.ravel() + step, 0.0).reshape(V.shape)
    assert not eng._projection_admissible(
        P, b + eng._ls_step(A, u), V, projected, frozenset(), 1e-8
    )
    _, V1, _, _ = eng._scoring_step(P, b, V, eng.loglik(P, b, V))
    assert V1[0, 0] > 0.0


def test_full_polish_keeps_a_tiny_direction_with_an_ascent_direction() -> None:
    """Below ~1e-8 the likelihood check cannot tell; the derivative check must."""
    _, P = _block_design_problem()
    b, V = _stationary_on_face(P, np.diag([1e-12, 0.3, 0.2]))
    ll = eng.loglik(P, b, V)
    _, V2, _, changed = eng._boundary_polish(P, b, V, ll, set())
    assert not changed
    assert V2[0, 0] > 0.0
