"""Shared pieces of the single-group estimators: result container and fitting driver."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from pycirce import _engine
from pycirce._linalg import FloatArray, min_eigenvalue
from pycirce.data import CirceData
from pycirce.exceptions import (
    CirceDataError,
    ConvergenceWarning,
    IdentifiabilityWarning,
    NumericalWarning,
)
from pycirce.identifiability import IdentifiabilityReport, check_identifiability
from pycirce.model import CirceParams, CovarianceStructure, natural_parameter_labels
from pycirce.simulate import as_generator

__all__ = ["FitResult", "default_initial_params", "validate_start"]


@dataclass(frozen=True, eq=False)
class FitResult:
    """Outcome of a fit.

    Attributes
    ----------
    params : CirceParams
        Estimated ``(b, C)``.
    log_likelihood : float
        Marginal log-likelihood at ``params``.
    method : str
        ``"em"``, ``"ecme"`` or ``"direct-mle"``.
    converged : bool
        True when the estimate is a *certified* stationary point: the score statistic
        over the free parameters is at most ``score_tol`` and the first-order (KKT)
        condition holds for every variance at zero (see ``pycirce._engine``). With
        several starts, the best certified result is returned.
    n_iter : int
        Iterations of the selected start (EM/ECME iterations or L-BFGS-B iterations).
    message : str
        Human-readable status, including disagreements between starts and resets.
    loglik_trace : ndarray
        Log-likelihood after each EM/ECME iteration of the selected start (starting
        value first; after a reset or boundary step, the entry of that iteration holds
        the value after the change). Empty for direct maximisation. Read-only.
    at_boundary : tuple of bool
        Diagonal structure: one flag per parameter, True when the maximum-likelihood
        variance is exactly zero (the reported variance is then 0). Full structure:
        one flag, True when the maximum-likelihood ``C`` is singular along an
        identifiable direction. Never set for non-identifiable parameters.
    min_eigenvalue : float
        Smallest eigenvalue of the fitted ``C``.
    score_statistic : float
        Rao score statistic of the reported estimate over the free parameters
        (dimensionless; about the squared distance to the stationary point in
        standard errors).
    identifiability : IdentifiabilityReport
        Rank conditions of the data (see :func:`pycirce.check_identifiability`).
    start_logliks : ndarray
        Final log-likelihood reached from each start (first: deterministic start).
    param_names : tuple of str
    alpha_star : ndarray
        Expansion point of the data, used by :meth:`mu`.
    """

    params: CirceParams
    log_likelihood: float
    method: str
    converged: bool
    n_iter: int
    message: str
    loglik_trace: FloatArray
    at_boundary: tuple[bool, ...]
    min_eigenvalue: float
    score_statistic: float
    identifiability: IdentifiabilityReport
    start_logliks: FloatArray
    param_names: tuple[str, ...]
    alpha_star: FloatArray

    def mu(self, alpha_star: ArrayLike | None = None) -> FloatArray:
        """Estimated mean of the (log-)parameter: ``b + alpha_star`` (default: the data's)."""
        return self.params.mu(self.alpha_star if alpha_star is None else alpha_star)

    def summary(self, param_names: tuple[str, ...] | None = None) -> str:
        """Plain-text summary of the estimates."""
        names = param_names or self.param_names
        labels = natural_parameter_labels(names, self.params.structure)
        lines = [
            f"method={self.method} structure={self.params.structure.value} "
            f"converged={self.converged} n_iter={self.n_iter}",
            f"log-likelihood={self.log_likelihood:.10g}",
        ]
        unident = set(self.identifiability.unidentified)
        own_labels = natural_parameter_labels(self.param_names, self.params.structure)
        for lab, own, val in zip(labels, own_labels, self.params.natural(), strict=True):
            note = "  (not identifiable)" if own in unident else ""
            lines.append(f"  {lab:<24s} {val: .8g}{note}")
        if self.params.structure is CovarianceStructure.DIAGONAL:
            flagged = [n for n, flag in zip(names, self.at_boundary, strict=True) if flag]
            if flagged:
                lines.append(f"  variance at boundary (MLE = 0): {', '.join(flagged)}")
        elif any(self.at_boundary):
            lines.append("  covariance at boundary (MLE of C is singular)")
        lines.append(f"  status: {self.message}")
        return "\n".join(lines)


def _problem(data: CirceData, structure: CovarianceStructure) -> _engine.Problem:
    return _engine.make_problem(data.r, data.H, data.s, full=structure is CovarianceStructure.FULL)


def default_initial_params(data: CirceData, structure: CovarianceStructure) -> CirceParams:
    """Deterministic, strictly positive-definite starting point, equivariant in the units.

    In standardised units (each sensitivity column scaled so that ``h_ik / s_i`` has unit
    root-mean-square), ``b0`` is the weighted least-squares fit of ``r`` on ``H``
    (minimum-norm when ``H`` is rank deficient) and ``C0 = c0 I`` with ``c0`` the moment
    estimate of a common variance, floored at 10 % of the residual scale and at 0.1 (a
    parameter contributing 10 % of the measurement variance). The result is mapped back
    to the original units.
    """
    if not np.any(data.H != 0.0):
        raise CirceDataError("all sensitivities are zero: no parameter can be estimated")
    P = _problem(data, structure)
    b0, c0 = _engine._default_start(P)
    full = structure is CovarianceStructure.FULL
    V = np.eye(data.d) * c0 if full else np.full((1, data.d), c0)
    b = P.scaling.b_from_std(b0)
    C = P.scaling.var_from_std(V, full)
    return CirceParams.from_arrays(b, C if full else C[0], structure)


def validate_start(data: CirceData, init: CirceParams, structure: CovarianceStructure) -> None:
    """Check that a user-supplied start matches the data and is strictly positive definite."""
    if init.d != data.d:
        raise CirceDataError(f"init has d={init.d} but data has d={data.d}")
    if init.structure is not structure:
        raise CirceDataError(
            f"init structure {init.structure.value!r} differs from {structure.value!r}"
        )
    if np.any(np.diag(init.C) <= 0.0) or min_eigenvalue(init.C) <= 0.0:
        raise CirceDataError("init.C must be strictly positive definite")


def resolve_rng(rng: np.random.Generator | int | None) -> np.random.Generator:
    """Return the generator of random starts; ``None`` means the fixed seed 0."""
    return np.random.default_rng(0) if rng is None else as_generator(rng)


def fit_single_group(
    data: CirceData,
    structure: CovarianceStructure,
    opts: _engine.Options,
    *,
    init: CirceParams | None,
    n_starts: int,
    rng: np.random.Generator | int | None,
    stacklevel: int = 3,
) -> FitResult:
    """Run the engine on one group and wrap the result (warnings included)."""
    if n_starts < 1:
        raise CirceDataError("n_starts must be >= 1")
    if not np.any(data.H != 0.0):
        raise CirceDataError("all sensitivities are zero: no parameter can be estimated")
    if init is not None:
        validate_start(data, init, structure)
    full = structure is CovarianceStructure.FULL
    P = _problem(data, structure)
    report = check_identifiability(data, structure)
    start = None
    if init is not None:
        start = (init.b, init.C if full else init.variances[None, :])
    res = _engine.fit(P, opts, n_starts=n_starts, rng=resolve_rng(rng), init=start)
    C = res.V if full else res.V[0]
    if not (np.all(np.isfinite(res.b)) and np.all(np.isfinite(C))):
        raise CirceDataError(
            "the estimate is out of floating-point range; express r, H and s in other units"
        )
    params = CirceParams.from_arrays(res.b, C, structure)
    at_boundary = tuple(bool(x) for x in (res.at_boundary if full else res.at_boundary[0]))
    if report.unidentified:
        warnings.warn(
            "parameters not identifiable from these experiments (their estimates are "
            f"arbitrary): {', '.join(report.unidentified)}",
            IdentifiabilityWarning,
            stacklevel=stacklevel,
        )
    if res.n_decrease:
        warnings.warn(
            f"{opts.method.upper()}: log-likelihood decreased in {res.n_decrease} "
            "iteration(s); this indicates severe ill-conditioning",
            NumericalWarning,
            stacklevel=stacklevel,
        )
    if not res.converged:
        warnings.warn(
            f"{opts.method} did not reach a certified maximum: {res.message}",
            ConvergenceWarning,
            stacklevel=stacklevel,
        )
    return FitResult(
        params=params,
        log_likelihood=res.loglik,
        method=opts.method,
        converged=res.converged,
        n_iter=res.n_iter,
        message=res.message,
        loglik_trace=res.trace,
        at_boundary=at_boundary,
        min_eigenvalue=min_eigenvalue(params.C),
        score_statistic=res.score_statistic,
        identifiability=report,
        start_logliks=res.start_logliks,
        param_names=data.param_names,
        alpha_star=data.alpha_star,
    )
