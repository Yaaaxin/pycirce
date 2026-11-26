"""Estimation engine shared by :func:`fit_em`, :func:`fit_mle` and :func:`fit_multigroup`.

Private module. Two variance models are covered, both with the common mean
``m_i = h_i^T b``:

* ``diagonal`` with ``q >= 1`` groups: ``v_i = sum_k h_ik^2 V[g_i, k] + s_i^2``;
  classical CIRCE is ``q = 1`` and multi-group CIRCE is ``q >= 2``;
* ``full`` (single group): ``v_i = h_i^T C h_i + s_i^2``.

In the natural coordinates ``theta = vec(V)`` (row-major, group by group) or
``theta = vech(C)`` the variances are linear, ``v = Dv theta + s^2``, where ``Dv`` is the
variance design. Score and expected Fisher information follow directly:
``d loglik / d theta = Dv^T w`` with ``w_i = (e_i^2 / v_i^2 - 1 / v_i) / 2`` and
``I_theta = Dv^T diag(1 / (2 v_i^2)) Dv``; the mean block is ``H^T diag(1/v) H``.

Every fit runs on standardised data (:class:`Scaling`): residuals in a common unit and
sensitivity columns scaled so that ``h_ik / s_i`` has unit root-mean-square. Starting
values, bounds and thresholds are therefore unit-free, and estimates are equivariant
under a change of units of any parameter or of the response.

Convergence is *certified*, not inferred from small steps:

1. Boundary polishing: a variance coordinate (or, for ``full``, an eigen-direction of
   ``C``) that the iterations have brought near zero (``POLISH_THRESHOLD``) is set to
   zero when the derivative of the log-likelihood at zero is ``<= 0`` and the
   log-likelihood does not decrease; ``b`` is then re-maximised by generalised least
   squares. For ``full``, the reduced-rank face is curved (its null space is itself a
   parameter), so the fit is then maximised over ``C = F F^T`` with ``F`` of reduced
   rank (Burer-Monteiro) before the face is fixed.
2. Certification at the polished point: the Rao score statistic
   ``S = g_F^T I_FF^+ g_F`` over the free coordinates ``F`` must be ``<= score_tol``
   (``S`` is invariant to linear reparameterisations; ``S = 1e-6`` means a distance of
   about ``1e-3`` standard errors to the stationary point) and the first-order (KKT)
   condition must hold for every coordinate at zero: ``g_j <= 0`` up to
   ``g_j^2 <= score_tol * I_jj``. For ``full``, the KKT condition is that the block of
   the matrix gradient on the null space of ``C`` is negative semi-definite.
3. Reset: a coordinate at (or numerically near) zero whose KKT condition fails is set
   back to the starting variance and the optimisation resumes (at most
   ``MAX_RESETS`` times per coordinate; afterwards it is no longer polished).
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

from pycirce._linalg import RANK_RTOL, FloatArray, tril_indices, variance_design, whitened_svd
from pycirce.identifiability import design_identifiability

__all__ = [
    "EngineResult",
    "Problem",
    "Scaling",
    "fit",
    "make_problem",
]

_LOG_2PI = float(np.log(2.0 * np.pi))
START_FLOOR = 0.1
"""Lower bound of the default starting variance, in standardised units."""
START_SPREAD = 2.0
"""Standard deviation of the log of the random starting variances (around ``c0``)."""
DEFAULT_N_STARTS = 10
MAX_RESETS = 2
POLISH_THRESHOLD = 1e-3
"""Only variances below this fraction of ``max(1, largest variance)`` (standardised units)
are candidates for an exact zero: larger ones are left to the iterations, so that the
boundary step does not jump between basins of attraction."""
ZERO_ABS = 1e-14
"""Covariance eigenvalues (standardised units) at or below this value count as zero."""
RESET_GATE = 1e-6
"""Score statistic below which the remaining free parameters count as nearly stationary."""
RESET_THRESHOLD = 1e-6
"""Free variances below this fraction of ``max(1, largest variance)`` (standardised units)
with an ascent direction are reset to the starting value."""
PROJECTION_BURN_IN = 64
"""EM/ECME iterations before scoring steps may project variances onto zero (earlier
projections can jump between basins of attraction)."""
MAX_CHECK_GAP = 32
"""Largest number of EM/ECME iterations between two convergence checks."""
LOG_SD_BOUNDS = (-20.0, 15.0)
"""Bounds of the log standard deviations (standardised units) in direct maximisation."""

Method = Literal["em", "ecme", "direct-mle"]


# --------------------------------------------------------------------------- scaling
@dataclass(frozen=True)
class Scaling:
    """Change of units ``r~ = r / t``, ``s~ = s / t``, ``H~ = H / (t sigma)``.

    ``sigma_k = sqrt(mean_i (h_ik / s_i)^2)`` (1 for an all-zero column) and ``t`` is the
    geometric mean of ``s``. Then ``b~ = sigma * b`` and ``C~ = D C D`` with
    ``D = diag(sigma)``; the log-likelihood changes by ``-n log t``.
    """

    col: FloatArray
    unit: float

    @classmethod
    def from_data(cls, H: FloatArray, s: FloatArray) -> Scaling:
        """Scaling of a data set."""
        col = np.sqrt(np.mean((H / s[:, None]) ** 2, axis=0))
        col = np.where(col > 0.0, col, 1.0)
        return cls(col=col, unit=float(np.exp(np.mean(np.log(s)))))

    def b_from_std(self, b: FloatArray) -> FloatArray:
        """Mean in original units."""
        return b / self.col

    def b_to_std(self, b: FloatArray) -> FloatArray:
        """Mean in standardised units."""
        return b * self.col

    def var_from_std(self, V: FloatArray, full: bool) -> FloatArray:
        """Variances ``(q, d)`` or covariance ``(d, d)`` in original units."""
        if full:
            out = V / np.outer(self.col, self.col)
            return 0.5 * (out + out.T)
        return V / self.col**2

    def var_to_std(self, V: FloatArray, full: bool) -> FloatArray:
        """Variances ``(q, d)`` or covariance ``(d, d)`` in standardised units."""
        if full:
            out = V * np.outer(self.col, self.col)
            return 0.5 * (out + out.T)
        return V * self.col**2


# --------------------------------------------------------------------------- problem
@dataclass(frozen=True, eq=False)
class Problem:
    """Standardised data and the designs of the mean and of the variances."""

    r: FloatArray
    H: FloatArray
    s2: FloatArray
    gidx: NDArray[np.intp]
    q: int
    full: bool
    counts: FloatArray
    Dv: FloatArray
    scaling: Scaling
    mean_identified: NDArray[np.bool_]
    var_identified: NDArray[np.bool_]
    var_informed: NDArray[np.bool_]
    """Variance coordinates on which at least one experiment depends."""

    @property
    def n(self) -> int:
        """Number of experiments."""
        return int(self.r.size)

    @property
    def d(self) -> int:
        """Number of parameters."""
        return int(self.H.shape[1])

    @property
    def p(self) -> int:
        """Number of variance coordinates."""
        return int(self.Dv.shape[1])

    @property
    def loglik_offset(self) -> float:
        """Original-units log-likelihood minus standardised log-likelihood."""
        return -self.n * math.log(self.scaling.unit)


def make_problem(
    r: FloatArray,
    H: FloatArray,
    s: FloatArray,
    *,
    gidx: NDArray[np.intp] | None = None,
    q: int = 1,
    full: bool = False,
) -> Problem:
    """Standardise the data and build the designs."""
    if full and q != 1:
        raise ValueError("the full structure is only available for a single group")
    scaling = Scaling.from_data(H, s)
    t = scaling.unit
    Ht = H / (t * scaling.col)
    rt, st = r / t, s / t
    g = np.zeros(r.size, dtype=np.intp) if gidx is None else gidx
    if full:
        Dv = variance_design(Ht, True)
    else:
        d = H.shape[1]
        Dv = np.zeros((r.size, q * d))
        for gg in range(q):
            rows = g == gg
            Dv[rows, gg * d : (gg + 1) * d] = Ht[rows] ** 2
    _, _, mean_ok = design_identifiability(Ht)
    _, _, var_ok = design_identifiability(Dv)
    for arr in (rt, Ht, st, Dv):
        arr.setflags(write=False)
    return Problem(
        r=rt,
        H=Ht,
        s2=st**2,
        gidx=g,
        q=q,
        full=full,
        counts=np.bincount(g, minlength=q).astype(np.float64),
        Dv=Dv,
        scaling=scaling,
        mean_identified=mean_ok,
        var_identified=var_ok,
        var_informed=np.any(Dv != 0.0, axis=0),
    )


# --------------------------------------------------------------------------- basic maps
def _theta(P: Problem, V: FloatArray) -> FloatArray:
    """Natural variance coordinates of ``V`` (``(q, d)`` variances or ``(d, d)`` matrix)."""
    return V[tril_indices(P.d)] if P.full else V.ravel()


def _variances(P: Problem, V: FloatArray) -> FloatArray:
    return P.Dv @ _theta(P, V) + P.s2


def _loglik_v(P: Problem, b: FloatArray, v: FloatArray) -> float:
    e = P.r - P.H @ b
    return float(-0.5 * np.sum(_LOG_2PI + np.log(v) + e**2 / v))


def loglik(P: Problem, b: FloatArray, V: FloatArray) -> float:
    """Standardised log-likelihood."""
    return _loglik_v(P, b, _variances(P, V))


def _weights(P: Problem, b: FloatArray, v: FloatArray) -> tuple[FloatArray, FloatArray]:
    e = P.r - P.H @ b
    return e, 0.5 * (e**2 / v**2 - 1.0 / v)


def _gls(P: Problem, v: FloatArray, b_old: FloatArray) -> FloatArray:
    """Maximiser over ``b`` for fixed variances (minimum-norm change from ``b_old``)."""
    w = 1.0 / np.sqrt(v)
    delta, *_ = np.linalg.lstsq(P.H * w[:, None], (P.r - P.H @ b_old) * w, rcond=None)
    return b_old + delta


def _psd_project(C: FloatArray) -> FloatArray:
    C = 0.5 * (C + C.T)
    w, U = np.linalg.eigh(C)
    if w[0] < 0.0:
        C = (U * np.maximum(w, 0.0)) @ U.T
        C = 0.5 * (C + C.T)
    return C


def _whitened_svd(
    A: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Column-scaled, rank-truncated SVD (:func:`pycirce._linalg.whitened_svd`)."""
    return whitened_svd(A, RANK_RTOL)


def _projection_stat(A: FloatArray, u: FloatArray) -> float:
    """Score statistic ``g^T I^+ g`` with ``g = A^T u`` and ``I = A^T A``.

    Equal to the squared norm of the projection of ``u`` on the column space of ``A``;
    computed from the design, never from ``I``, so directions are resolved up to the
    same condition number as the identifiability check (about ``1 / RANK_RTOL``).
    """
    if A.shape[1] == 0:
        return 0.0
    U, _, _, _ = _whitened_svd(A)
    return float(np.sum((U.T @ u) ** 2))


def _ls_step(A: FloatArray, u: FloatArray) -> FloatArray:
    """Fisher-scoring step ``I^+ g`` (least-squares solution of ``A x = u``)."""
    if A.shape[1] == 0:
        return np.zeros(0)
    U, sv, Vt, scale = _whitened_svd(A)
    return np.asarray(scale * (Vt.T @ ((U.T @ u) / sv)), dtype=np.float64)


def design_pinv_diag(A: FloatArray) -> FloatArray:
    """Diagonal of ``(A^T A)^+``: asymptotic variances from a whitened design."""
    if A.shape[1] == 0:
        return np.zeros(0)
    _, sv, Vt, scale = _whitened_svd(A)
    return np.asarray(scale**2 * np.sum((Vt / sv[:, None]) ** 2, axis=0), dtype=np.float64)


def _whitened(
    P: Problem, b: FloatArray, v: FloatArray, Dv: FloatArray
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Whitened mean and variance designs and residuals.

    ``g_b = A^T u`` and ``I_b = A^T A`` with ``A = H / sqrt(v)``, ``u = e / sqrt(v)``;
    ``g_theta = B^T z`` and ``I_theta = B^T B`` with ``B = Dv / (sqrt(2) v)`` and
    ``z = (e^2 / v - 1) / sqrt(2)``.
    """
    e = P.r - P.H @ b
    sv = np.sqrt(v)
    A = P.H / sv[:, None]
    B = Dv / (math.sqrt(2.0) * v)[:, None]
    return A, e / sv, B, (e**2 / v - 1.0) / math.sqrt(2.0)


def _zero_eigen(eigval: FloatArray) -> NDArray[np.bool_]:
    """Eigenvalues of a standardised covariance that count as zero.

    Relative to the largest eigenvalue (``1e-14``, round-off of the eigendecomposition),
    with an absolute floor ``ZERO_ABS`` in standardised units (variance relative to the
    measurement noise), so that a covariance whose maximum-likelihood value is ``0`` is
    recognised as such.
    """
    lam_max = max(float(eigval[-1]), 0.0)
    return np.asarray(eigval <= max(1e-14 * lam_max, ZERO_ABS), dtype=bool)


def _scoring_step(
    P: Problem,
    b: FloatArray,
    V: FloatArray,
    ll: float,
    *,
    project: bool = True,
    frozen: frozenset[int] = frozenset(),
    score_tol: float = 1e-8,
) -> tuple[FloatArray, FloatArray, float, bool]:
    """Safeguarded Fisher-scoring step on the free coordinates.

    Variances at zero stay at zero. If the full step leaves the feasible set
    (non-negative variances, or positive semi-definite ``C``), three candidates are
    compared: the step halved until feasible; and, with ``project=True`` (diagonal
    structure only), the full step projected on the feasible set and the step truncated
    where it leaves the feasible set (the binding variance becomes exactly zero). The latter
    matters along weakly identified directions, where the likelihood is nearly linear
    and the Newton step is far too long. Candidates that set variances to zero are
    admissible only if zero satisfies the first-order condition there (derivative
    ``<= 0``, as in the boundary step) and no frozen coordinate is zeroed; otherwise the
    move would be undone by a reset at the next check. A mean-only step (exact GLS at
    the current variances) is always a candidate. A candidate is accepted only if it
    increases the log-likelihood; the best one is returned.
    """
    v = _variances(P, V)
    theta = _theta(P, V)
    free = theta != 0.0 if not P.full else np.ones(theta.size, dtype=bool)
    A, u, B, z = _whitened(P, b, v, P.Dv[:, free])
    step_b = _ls_step(A, u)
    step_v = np.zeros_like(theta)
    step_v[free] = _ls_step(B, z)

    def as_matrix(th: FloatArray) -> FloatArray:
        if P.full:
            C = np.zeros((P.d, P.d))
            C[tril_indices(P.d)] = th
            return C + np.tril(C, -1).T
        return th.reshape(V.shape)

    def feasible(Vm: FloatArray) -> bool:
        if P.full:
            return bool(np.linalg.eigvalsh(Vm)[0] >= 0.0)
        return bool(np.all(Vm >= 0.0))

    # For the full structure a projected or truncated step would fix a null direction
    # whose orientation is not optimised (the face is curved); boundaries of C are
    # reached through the boundary step and its low-rank polish instead.
    project = project and not P.full
    best: tuple[FloatArray, FloatArray, float] | None = None
    V_full = as_matrix(theta + step_v)
    if feasible(V_full):
        b_new = b + step_b
        ll_new = loglik(P, b_new, V_full)
        if ll_new > ll:
            return b_new, V_full, ll_new, True
    elif project:
        V_proj = np.maximum(V_full, 0.0)
        t_max = _feasible_step(theta, step_v)
        flat = (theta + t_max * step_v).copy()
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(step_v < 0.0, -theta / step_v, np.inf)
        flat[int(np.argmin(ratio))] = 0.0  # the binding variance, exactly
        V_trunc = np.maximum(flat, 0.0).reshape(V.shape)
        for b_c, V_c in ((b + step_b, V_proj), (b + t_max * step_b, V_trunc)):
            ll_c = loglik(P, b_c, V_c)
            if (
                ll_c > ll
                and (best is None or ll_c > best[2])
                and _projection_admissible(P, b_c, V, V_c, frozen, score_tol)
            ):
                best = (b_c, V_c, ll_c)
    t = 0.5
    for _ in range(20):
        V_new = as_matrix(theta + t * step_v)
        if feasible(V_new):
            b_new = b + t * step_b
            ll_new = loglik(P, b_new, V_new)
            if ll_new > ll:
                if best is None or ll_new > best[2]:
                    best = (b_new, V_new, ll_new)
                break
        t *= 0.5
    # mean-only step: with the variances fixed, the scoring step of b is the exact GLS
    # solution; always feasible, and it frees b along directions where the variance is
    # (nearly) zero, where the EM update of the mean is degenerate
    ll_b = loglik(P, b + step_b, V)
    if ll_b > ll and (best is None or ll_b > best[2]):
        best = (b + step_b, V, ll_b)
    if best is None:
        return b, V, ll, False
    return best[0], best[1], best[2], True


def _feasible_step(theta: FloatArray, step: FloatArray) -> float:
    """Largest ``t`` in ``[0, 1]`` with ``theta + t * step >= 0`` (diagonal structure)."""
    neg = step < 0.0
    if not np.any(neg):
        return 1.0
    return float(min(1.0, np.min(-theta[neg] / step[neg])))


def _projection_admissible(
    P: Problem,
    b: FloatArray,
    V_old: FloatArray,
    V_new: FloatArray,
    frozen: frozenset[int],
    score_tol: float,
) -> bool:
    """First-order condition at zero for the variances a projection sets to zero.

    Diagonal structure only (projected steps are not used for the full structure).
    """
    v = _variances(P, V_new)
    _, w = _weights(P, b, v)
    new_zero = (V_new.ravel() == 0.0) & (V_old.ravel() != 0.0)
    if not np.any(new_zero):
        return True
    if any(int(j) in frozen for j in np.flatnonzero(new_zero)):
        return False
    g = P.Dv[:, new_zero].T @ w
    info = np.sum((P.Dv[:, new_zero] / (math.sqrt(2.0) * v)[:, None]) ** 2, axis=0)
    return bool(np.all((g <= 0.0) | (g**2 <= score_tol * info)))


# --------------------------------------------------------------------------- iterations
def _ecme_or_em_step(
    P: Problem, b: FloatArray, V: FloatArray, em: bool
) -> tuple[FloatArray, FloatArray]:
    """One EM (``em=True``, single group only) or ECME iteration."""
    e = P.r - P.H @ b
    if P.full:
        HC = P.H @ V
        v = np.einsum("ij,ij->i", HC, P.H) + P.s2
        k = HC / v[:, None]
        delta = k * e[:, None]  # m_i - b
        P_mean = V - (k.T @ HC) / P.n
        if em:
            b_new = b + delta.mean(axis=0)
            delta = delta - (b_new - b)
        V_new = _psd_project(delta.T @ delta / P.n + P_mean)
    else:
        S = V[P.gidx]
        v = np.sum(P.H**2 * S, axis=1) + P.s2
        delta = S * P.H * (e / v)[:, None]
        post_var = S - S**2 * P.H**2 / v[:, None]
        if em:
            b_new = b + delta.mean(axis=0)
            delta = delta - (b_new - b)
        acc = np.zeros_like(V)
        np.add.at(acc, P.gidx, delta**2 + post_var)
        V_new = np.maximum(acc / P.counts[:, None], 0.0)
        V_new[V == 0.0] = 0.0  # exact zeros are absorbing (round-off safety)
    if not em:
        b_new = _gls(P, _variances(P, V_new), b)
    else:
        Z = _zero_variance_basis(P, V)
        if Z.shape[1]:
            # The EM mean update is degenerate along zero-variance directions (the
            # posterior mean equals the prior mean there): maximise along them by GLS.
            v_new = _variances(P, V_new)
            w = 1.0 / np.sqrt(v_new)
            HZ = P.H @ Z
            delta_z, *_ = np.linalg.lstsq(HZ * w[:, None], (P.r - P.H @ b_new) * w, rcond=None)
            b_new = b_new + Z @ delta_z
    return b_new, V_new


def _zero_variance_basis(P: Problem, V: FloatArray) -> FloatArray:
    """Orthonormal basis of the parameter directions with zero variance (single group)."""
    if P.full:
        eigval, U = np.linalg.eigh(V)
        return U[:, _zero_eigen(eigval)]
    return np.eye(P.d)[:, V[0] == 0.0]


# --------------------------------------------------------------------------- analysis
@dataclass
class _Certificate:
    score_stat: float
    ok: bool
    violations: list[int | FloatArray] = field(default_factory=list)
    """Coordinates (diagonal) or directions (full) to reset."""


def _boundary_polish(
    P: Problem, b: FloatArray, V: FloatArray, ll: float, frozen: set[int]
) -> tuple[FloatArray, FloatArray, float, bool]:
    """Set to zero the variances whose maximum is on the boundary (module docstring)."""
    tol = 1e-10 * (1.0 + abs(ll))
    V = V.copy()
    changed = False
    if P.full:
        if -1 in frozen:
            return b, V, ll, False
        eigval, U = np.linalg.eigh(V)
        lam_max = max(float(eigval[-1]), 0.0)
        already_zero = _zero_eigen(eigval)
        for j in range(P.d):
            lam, u = float(eigval[j]), U[:, j]
            if already_zero[j] or not _informed(P, u):
                continue
            if lam > POLISH_THRESHOLD * max(lam_max, 1.0):
                break
            V_try = _psd_project(V - lam * np.outer(u, u))
            v_try = _variances(P, V_try)
            ll_try = _loglik_v(P, b, v_try)
            _, w = _weights(P, b, v_try)
            deriv = float(np.sum(w * (P.H @ u) ** 2))
            if deriv <= 0.0 and ll_try >= ll - tol:
                V, ll, changed = V_try, ll_try, True
            # otherwise try the next near-zero direction: eigen-directions are tested
            # independently (a tiny direction with an ascent direction must not block
            # larger near-zero directions)
    else:
        theta = V.ravel()
        limit = POLISH_THRESHOLD * max(float(np.max(theta)), 1.0)
        for j in (int(i) for i in np.argsort(theta)):
            if theta[j] == 0.0 or not P.var_informed[j] or j in frozen:
                continue
            if theta[j] > limit:
                break
            trial = theta.copy()
            trial[j] = 0.0
            v_try = P.Dv @ trial + P.s2
            ll_try = _loglik_v(P, b, v_try)
            _, w = _weights(P, b, v_try)
            if float(P.Dv[:, j] @ w) <= 0.0 and ll_try >= ll - tol:
                theta, ll, changed = trial, ll_try, True
        V = theta.reshape(V.shape)
    if changed:
        if P.full:
            b, V, ll = _low_rank_polish(P, b, V)
        else:
            b = _gls(P, _variances(P, V), b)
            ll = loglik(P, b, V)
    return b, V, ll, changed


def _low_rank_polish(
    P: Problem, b: FloatArray, V: FloatArray, max_iter: int = 2000
) -> tuple[FloatArray, FloatArray, float]:
    """Maximise over ``C = F F^T`` with ``F`` of the rank of ``V`` (full structure).

    A singular ``C`` lies on a curved face of the positive semi-definite cone: its null
    space is itself a parameter. Fixing the null direction found by the iterations
    would leave the fit on a wrong face (with a non-zero gradient between null space and
    range); optimising ``F`` with free orientation (Burer-Monteiro) moves the range to
    its optimum, where that cross gradient vanishes.
    """
    eigval, U = np.linalg.eigh(V)
    keep = ~_zero_eigen(eigval)
    if not np.any(keep):
        b = _gls(P, P.s2, b)
        return b, np.zeros_like(V), loglik(P, b, np.zeros_like(V))
    F0 = U[:, keep] * np.sqrt(eigval[keep])
    d, r = P.d, int(keep.sum())

    def objective(x: FloatArray) -> tuple[float, FloatArray]:
        bb, F = x[:d], x[d:].reshape(d, r)
        HF = P.H @ F
        v = np.sum(HF**2, axis=1) + P.s2
        e, w = _weights(P, bb, v)
        nll = 0.5 * float(np.sum(_LOG_2PI + np.log(v) + e**2 / v))
        G = (P.H * w[:, None]).T @ P.H
        return nll, -np.concatenate([P.H.T @ (e / v), (2.0 * G @ F).ravel()])

    ll0 = loglik(P, b, V)
    res = minimize(
        objective,
        np.concatenate([b, F0.ravel()]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": max_iter, "ftol": 1e-15, "gtol": 1e-12},
    )
    x = np.asarray(res.x, dtype=np.float64)
    F = x[d:].reshape(d, r)
    C = F @ F.T
    C = 0.5 * (C + C.T)
    ll = loglik(P, x[:d], C)
    if not np.isfinite(ll) or ll < ll0:
        return b, V, ll0
    return x[:d], C, ll


def _informed(P: Problem, u: FloatArray) -> bool:
    """Whether direction ``u`` of the parameter space is seen by the experiments."""
    norm_h = float(np.sqrt(np.sum(P.H**2)))
    return bool(np.linalg.norm(P.H @ u) > 1e-8 * norm_h)


def _certify(
    P: Problem, b: FloatArray, V: FloatArray, score_tol: float, frozen: set[int]
) -> _Certificate:
    """Score statistic, KKT check and reset candidates at ``(b, V)`` (module docstring).

    Reset candidates are coordinates (directions for ``full``) at zero whose KKT
    condition fails, and free coordinates numerically near zero with an ascent
    direction. They are returned only when the other free parameters are nearly
    stationary (score statistic over them ``<= RESET_GATE``): far from stationarity the
    sign of a derivative at the boundary says nothing about the maximum on that face.
    """
    v = _variances(P, V)
    _, w = _weights(P, b, v)
    A, u, _, z = _whitened(P, b, v, P.Dv[:, :0])
    stat_b = _projection_stat(A, u)
    candidates: list[int | FloatArray] = []
    if P.full:
        eigval, U = np.linalg.eigh(V)
        lam_max = max(float(eigval[-1]), 0.0)
        Br = variance_design(P.H @ U, True) / (math.sqrt(2.0) * v)[:, None]
        informed = np.array([_informed(P, U[:, j]) for j in range(P.d)])
        zero = _zero_eigen(eigval) & informed
        G = (P.H * w[:, None]).T @ P.H
        tiny = np.zeros(P.d, dtype=bool)
        for j in range(P.d):  # smallest free informed direction only
            if zero[j] or not informed[j]:
                continue
            x = U[:, j]
            if eigval[j] <= RESET_THRESHOLD * max(lam_max, 1.0):
                curv = float(x @ G @ x)
                if curv > 0.0 and curv**2 > score_tol * _direction_info(P, x, v):
                    tiny[j] = True
                    candidates.append(x)
            break
        rows, cols = tril_indices(P.d)
        free = ~(zero[rows] & zero[cols])
        # entries between two directions of the range of C (neither null nor tiny)
        rest = ~(zero[rows] | zero[cols] | tiny[rows] | tiny[cols])
        stat = stat_b + _projection_stat(Br[:, free], z)
        stat_rest = stat_b + _projection_stat(Br[:, rest], z)
        kkt_ok = True
        if np.any(zero):
            # KKT on the PSD cone: G = -Psi with Psi >= 0 and Psi C = 0, i.e. the block of G
            # on the null space is negative semi-definite and the cross block vanishes.
            Uz = U[:, zero]
            gam, Wz = np.linalg.eigh(Uz.T @ G @ Uz)
            x = Uz @ Wz[:, -1]
            if gam[-1] > 0.0 and gam[-1] ** 2 > score_tol * _direction_info(P, x, v):
                kkt_ok = False
                candidates.append(x)
            cross = zero[rows] ^ zero[cols]
            if np.any(cross) and _projection_stat(Br[:, cross], z) > score_tol:
                kkt_ok = False
                if not candidates:  # the null direction with the largest cross statistic
                    per_dir = [
                        _projection_stat(Br[:, cross & ((rows == j) | (cols == j))], z)
                        if zero[j]
                        else -np.inf
                        for j in range(P.d)
                    ]
                    candidates.append(U[:, int(np.argmax(per_dir))])
    else:
        theta = V.ravel()
        B = P.Dv / (math.sqrt(2.0) * v)[:, None]
        g_v = B.T @ z
        info_diag = np.sum(B**2, axis=0)
        zero = (theta == 0.0) & P.var_informed
        ascent = (g_v > 0.0) & (g_v**2 > score_tol * info_diag)
        tiny = (
            ~zero
            & P.var_informed
            & ascent
            & (theta <= RESET_THRESHOLD * max(float(np.max(theta)), 1.0))
        )
        free = ~zero
        rest = free & ~tiny
        stat = stat_b + _projection_stat(B[:, free], z)
        stat_rest = stat_b + _projection_stat(B[:, rest], z)
        bad_zero = zero & ascent
        kkt_ok = not bool(np.any(bad_zero))
        candidates.extend(int(j) for j in np.flatnonzero(bad_zero | tiny) if int(j) not in frozen)
    ok = bool(kkt_ok and np.isfinite(stat) and stat <= score_tol)
    if ok or not stat_rest <= RESET_GATE:
        candidates = []
    return _Certificate(score_stat=float(stat), ok=ok, violations=candidates)


def _direction_info(P: Problem, x: FloatArray, v: FloatArray) -> float:
    """Return the expected information along ``C -> C + t x x^T``."""
    return float(np.sum((P.H @ x) ** 4 / (2.0 * v**2)))


# --------------------------------------------------------------------------- one start
@dataclass
class _Outcome:
    b: FloatArray
    V: FloatArray
    ll: float
    certified: bool
    score_stat: float
    n_iter: int
    trace: list[float]
    n_resets: int
    n_decrease: int


@dataclass(frozen=True)
class Options:
    """Tuning constants of :func:`fit`."""

    method: Method
    score_tol: float = 1e-8
    max_iter: int = 100_000
    gtol: float = 1e-9


def _apply_resets(
    P: Problem, V: FloatArray, resets: list[int | FloatArray], c0: float, counter: Counter[int]
) -> tuple[FloatArray, int]:
    V = V.copy()
    n = 0
    if P.full:
        for x in resets:
            if counter[-1] >= MAX_RESETS * P.d:
                break
            assert isinstance(x, np.ndarray)
            V = V + c0 * np.outer(x, x)
            counter[-1] += 1
            n += 1
        return 0.5 * (V + V.T), n
    flat = V.ravel()
    for j in resets:
        assert isinstance(j, int)
        if counter[j] < MAX_RESETS:
            flat[j] = c0
            counter[j] += 1
            n += 1
    return flat.reshape(V.shape), n


def _frozen(P: Problem, counter: Counter[int]) -> set[int]:
    """Coordinates that may no longer be set to zero (``-1``: all directions, full)."""
    if P.full:
        return {-1} if counter[-1] >= MAX_RESETS * P.d else set()
    return {j for j, c in counter.items() if c >= MAX_RESETS}


def _run_iterative(P: Problem, b: FloatArray, V: FloatArray, opts: Options, c0: float) -> _Outcome:
    em = opts.method == "em"
    ll = loglik(P, b, V)
    trace = [ll]
    counter: Counter[int] = Counter()
    n_resets = n_decrease = 0
    certified = False
    stat = float("inf")
    gap, next_check, it = 1, 1, 0
    recent: list[float] = []
    while it < opts.max_iter:
        it += 1
        b_new, V_new = _ecme_or_em_step(P, b, V, em)
        ll_new = loglik(P, b_new, V_new)
        if ll_new < ll - 1e-9 * (1.0 + abs(ll)):
            n_decrease += 1
        b, V, ll = b_new, V_new, ll_new
        trace.append(ll)
        if it < next_check:
            continue
        frozen = _frozen(P, counter)
        bp, Vp, llp, changed = _boundary_polish(P, b, V, ll, frozen)
        cert = _certify(P, bp, Vp, opts.score_tol, frozen)
        stat = cert.score_stat
        b, V, ll = bp, Vp, llp  # zeros are absorbing: continue on the reduced problem
        trace[-1] = ll
        if cert.ok:
            certified = True
            break
        V, k = _apply_resets(P, V, cert.violations, c0, counter)
        n_resets += k
        if k:
            ll = loglik(P, b, V)
        else:
            b, V, ll, stepped = _scoring_step(
                P,
                b,
                V,
                ll,
                project=it >= PROJECTION_BURN_IN,
                frozen=frozenset(_frozen(P, counter)),
                score_tol=opts.score_tol,
            )
            changed = changed or stepped
        trace[-1] = ll
        gap = 1 if (k or changed) else min(2 * gap, MAX_CHECK_GAP)
        next_check = it + gap
        # stop early when the log-likelihood has stopped moving over the last 8 checks
        # (e.g. a KKT violation that can no longer be reset): reported as not converged
        recent = [*recent[-7:], ll] if not k else []
        if len(recent) == 8 and recent[-1] - recent[0] <= 1e-10 * (1.0 + abs(ll)):
            break
    if not certified:  # final check at the last iterate
        bp, Vp, llp, _ = _boundary_polish(P, b, V, ll, _frozen(P, counter))
        cert = _certify(P, bp, Vp, opts.score_tol, _frozen(P, counter))
        stat = cert.score_stat
        if cert.ok:
            b, V, ll, certified = bp, Vp, llp, True
            trace[-1] = ll
    return _Outcome(b, V, ll, certified, stat, it, trace, n_resets, n_decrease)


def _pack(P: Problem, b: FloatArray, V: FloatArray, basis: FloatArray | None) -> FloatArray:
    lo, hi = LOG_SD_BOUNDS
    if P.full:
        assert basis is not None
        M = basis.T @ V @ basis
        w, Q = np.linalg.eigh(0.5 * (M + M.T))
        floor = max(math.exp(2.0 * lo), 1e-12 * max(float(w[-1]), 0.0))
        L = np.linalg.cholesky((Q * np.maximum(w, floor)) @ Q.T)
        rows, cols = tril_indices(M.shape[0])
        vals = L[rows, cols].copy()
        diag = rows == cols
        vals[diag] = np.clip(np.log(vals[diag]), lo, hi)
        return np.concatenate([b, vals])
    theta = V.ravel()
    free = theta > 0.0
    eta = 0.5 * np.log(theta[free])
    return np.concatenate([b, np.clip(eta, lo, hi)])


def _unpack(
    P: Problem, x: FloatArray, V_template: FloatArray, basis: FloatArray | None
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return ``(b, V, L)`` (``L`` is the Cholesky factor, full structure only)."""
    d = P.d
    b = x[:d]
    if P.full:
        assert basis is not None
        r = basis.shape[1]
        rows, cols = tril_indices(r)
        vals = x[d:].copy()
        diag = rows == cols
        vals[diag] = np.exp(vals[diag])
        L = np.zeros((r, r))
        L[rows, cols] = vals
        V = basis @ (L @ L.T) @ basis.T
        return b, 0.5 * (V + V.T), L
    theta = V_template.ravel().copy()
    free = theta > 0.0
    theta[free] = np.exp(2.0 * x[d:])
    return b, theta.reshape(V_template.shape), np.empty(0)


def _bounds(
    P: Problem, x0: FloatArray, basis: FloatArray | None
) -> list[tuple[float | None, float | None]]:
    lo, hi = LOG_SD_BOUNDS
    out: list[tuple[float | None, float | None]] = [(None, None)] * P.d
    if P.full:
        assert basis is not None
        rows, cols = tril_indices(basis.shape[1])
        big = math.exp(hi)
        out += [(lo, hi) if rr == cc else (-big, big) for rr, cc in zip(rows, cols, strict=True)]
    else:
        out += [(lo, hi)] * (x0.size - P.d)
    return out


def _objective(
    x: FloatArray, P: Problem, V_template: FloatArray, basis: FloatArray | None
) -> tuple[float, FloatArray]:
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        b, V, L = _unpack(P, x, V_template, basis)
        v = _variances(P, V)
        e, w = _weights(P, b, v)
        nll = 0.5 * float(np.sum(_LOG_2PI + np.log(v) + e**2 / v))
        g_b = P.H.T @ (e / v)
        if P.full:
            assert basis is not None
            G = (P.H * w[:, None]).T @ P.H
            dL = 2.0 * (basis.T @ G @ basis) @ L
            rows, cols = tril_indices(L.shape[0])
            g_c = dL[rows, cols].copy()
            diag = rows == cols
            g_c[diag] *= L[rows[diag], cols[diag]]
        else:
            theta = V.ravel()
            free = V_template.ravel() > 0.0
            g_c = 2.0 * theta[free] * (P.Dv[:, free].T @ w)
        grad = -np.concatenate([g_b, g_c])
    if not (np.isfinite(nll) and np.all(np.isfinite(grad))):
        return 1e300, np.zeros_like(x)
    return nll, grad


def _null_basis(P: Problem, V: FloatArray) -> FloatArray:
    """Orthonormal basis of the directions of ``C`` that are not fixed at zero."""
    eigval, U = np.linalg.eigh(V)
    zero = _zero_eigen(eigval)
    fixed = np.array([zero[j] and _informed(P, U[:, j]) for j in range(P.d)])
    return U[:, ~fixed] if np.any(~fixed) else U[:, :0]


def _run_direct(P: Problem, b: FloatArray, V: FloatArray, opts: Options, c0: float) -> _Outcome:
    counter: Counter[int] = Counter()
    n_resets = n_iter = 0
    stat = float("inf")
    certified = False
    stalls = 0
    ll = loglik(P, b, V)
    for _ in range(4 * (MAX_RESETS + 2) + P.p):
        basis = _null_basis(P, V) if P.full else None
        if P.full and basis is not None and basis.shape[1] == 0:
            b = _gls(P, _variances(P, V), b)
        else:
            x0 = _pack(P, b, V, basis)
            res = minimize(
                _objective,
                x0,
                args=(P, V, basis),
                jac=True,
                method="L-BFGS-B",
                bounds=_bounds(P, x0, basis),
                options={
                    "maxiter": opts.max_iter,
                    "ftol": 1e-15,
                    "gtol": opts.gtol,
                    "maxcor": 20,
                },
            )
            n_iter += int(res.nit)
            b, V, _ = _unpack(P, np.asarray(res.x, dtype=np.float64), V, basis)
        ll_prev, ll = ll, loglik(P, b, V)
        frozen = _frozen(P, counter)
        bp, Vp, llp, changed = _boundary_polish(P, b, V, ll, frozen)
        cert = _certify(P, bp, Vp, opts.score_tol, frozen)
        stat = cert.score_stat
        b, V, ll = bp, Vp, llp
        if cert.ok:
            certified = True
            break
        V, k = _apply_resets(P, V, cert.violations, c0, counter)
        n_resets += k
        if k:
            ll = loglik(P, b, V)
            stalls = 0
            continue
        for _ in range(10):
            b, V, ll, stepped = _scoring_step(
                P, b, V, ll, frozen=frozenset(_frozen(P, counter)), score_tol=opts.score_tol
            )
            if not stepped:
                break
            changed = True
        if not changed and ll <= ll_prev + 1e-12 * (1.0 + abs(ll)):
            stalls += 1
            if stalls >= 3:
                break
    return _Outcome(b, V, ll, certified, stat, n_iter, [], n_resets, 0)


# --------------------------------------------------------------------------- starts
def _default_start(P: Problem) -> tuple[FloatArray, float]:
    w = 1.0 / np.sqrt(P.s2)
    b0, *_ = np.linalg.lstsq(P.H * w[:, None], P.r * w, rcond=None)
    e = P.r - P.H @ b0
    total = float(np.sum(P.H**2))
    moment = float(np.sum(e**2 - P.s2)) / total
    scale = float(np.sum(e**2)) / total
    c0 = max(moment, 0.1 * scale, START_FLOOR)
    return b0, c0


def _starts(
    P: Problem, n_starts: int, rng: np.random.Generator
) -> tuple[list[tuple[FloatArray, FloatArray]], float]:
    """Deterministic start, then random ones (standardised units).

    Random starts shift ``b`` by about one standard deviation and draw variances
    log-normally around ``c0``. For the full structure the eigen-directions are also
    random (Haar-distributed rotation): local maxima of the full model often differ by
    their correlation structure, which diagonal starts do not explore.
    """
    b0, c0 = _default_start(P)
    size = P.d if P.full else P.q * P.d
    starts = [(b0.copy(), np.eye(P.d) * c0 if P.full else np.full((P.q, P.d), c0))]
    for _ in range(n_starts - 1):
        c = c0 * np.exp(rng.normal(0.0, START_SPREAD, size=size))
        b = b0 + math.sqrt(c0) * rng.standard_normal(P.d)
        if P.full:
            Q, R = np.linalg.qr(rng.standard_normal((P.d, P.d)))
            Q = Q * np.sign(np.diag(R))
            V = (Q * c) @ Q.T
            starts.append((b, 0.5 * (V + V.T)))
        else:
            starts.append((b, c.reshape(P.q, P.d)))
    return starts, c0


# --------------------------------------------------------------------------- driver
@dataclass(frozen=True, eq=False)
class EngineResult:
    """Result in original units (log-likelihood included)."""

    b: FloatArray
    V: FloatArray
    """Variances ``(q, d)`` (diagonal) or covariance ``(d, d)`` (full)."""
    loglik: float
    converged: bool
    score_statistic: float
    n_iter: int
    trace: FloatArray
    at_boundary: NDArray[np.bool_]
    """Diagonal: ``(q, d)`` mask of variances at zero; full: shape ``(1,)``."""
    start_logliks: FloatArray
    n_resets: int
    n_decrease: int
    message: str


def to_std(P: Problem, b: FloatArray, V: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Map a user-supplied start to standardised units."""
    return P.scaling.b_to_std(b), P.scaling.var_to_std(V, P.full)


def fit(
    P: Problem,
    opts: Options,
    *,
    n_starts: int,
    rng: np.random.Generator,
    init: tuple[FloatArray, FloatArray] | None = None,
) -> EngineResult:
    """Fit from ``n_starts`` starting points and return the best certified result."""
    starts, c0 = _starts(P, n_starts, rng)
    if init is not None:
        starts[0] = to_std(P, *init)
    runner = _run_direct if opts.method == "direct-mle" else _run_iterative
    outcomes = [runner(P, b, V.copy(), opts, c0) for b, V in starts]
    certified = [o for o in outcomes if o.certified]
    pool = certified or outcomes
    best = max(pool, key=lambda o: o.ll)
    off = P.loglik_offset
    if P.full:  # report zero eigen-directions as exact zeros (as for the diagonal case)
        eigval, U = np.linalg.eigh(best.V)
        drop = _zero_eigen(eigval) & np.array([_informed(P, U[:, j]) for j in range(P.d)])
        if np.any(drop):
            # rebuild as F F^T from the kept components: every entry is then a dot product
            # of two rows, so implied correlations stay within [-1, 1] up to round-off
            F = U[:, ~drop] * np.sqrt(np.maximum(eigval[~drop], 0.0))
            best.V = F @ F.T
            best.ll = loglik(P, best.b, best.V)
    b = P.scaling.b_from_std(best.b)
    V = P.scaling.var_from_std(best.V, P.full)
    if P.full:
        eigval, U = np.linalg.eigh(best.V)
        zero = _zero_eigen(eigval)
        flag = any(zero[j] and _informed(P, U[:, j]) for j in range(P.d))
        at_boundary = np.array([flag])
    else:
        at_boundary = ((best.V.ravel() == 0.0) & P.var_identified).reshape(best.V.shape)
    lls = np.array([o.ll + off for o in outcomes])
    parts = ["converged (certified stationary point)" if best.certified else "not converged"]
    parts.append(f"score statistic {best.score_stat:.2e}")
    if n_starts > 1:
        gap_tol = 1e-6 * (1.0 + abs(best.ll))
        lower = [o.ll for o in outcomes if o.ll < best.ll - gap_tol]
        if lower:
            parts.append(
                f"{len(lower)}/{n_starts} starts ended at a lower value "
                f"(largest gap {best.ll - min(lower):.3g})"
            )
        n_uncert = sum(not o.certified for o in outcomes)
        if n_uncert:
            parts.append(f"{n_uncert}/{n_starts} starts not certified")
    if best.n_resets:
        parts.append(f"{best.n_resets} variance reset(s) after a failed KKT check")
    if at_boundary.any():
        parts.append("maximum on the boundary of the parameter space (see at_boundary)")
    trace = np.asarray(best.trace, dtype=np.float64) + off
    for arr in (b, V, trace, lls, at_boundary):
        arr.setflags(write=False)
    return EngineResult(
        b=b,
        V=V,
        loglik=best.ll + off,
        converged=best.certified,
        score_statistic=best.score_stat,
        n_iter=best.n_iter,
        trace=trace,
        at_boundary=at_boundary,
        start_logliks=lls,
        n_resets=best.n_resets,
        n_decrease=best.n_decrease,
        message="; ".join(parts),
    )
