"""Maximum-likelihood estimation of the linear CIRCE model by EM and ECME.

EM (Dempster, Laird & Rubin, 1977) treats ``a_i`` as missing data.

E-step, with the current ``(b, C)``::

    v_i = h_i^T C h_i + s_i^2,   k_i = C h_i / v_i,
    m_i = E[a_i | r_i] = b + k_i (r_i - h_i^T b),
    P_i = Cov[a_i | r_i] = C - k_i h_i^T C.

M-step::

    b <- mean_i m_i,
    C <- mean_i [(m_i - b)(m_i - b)^T + P_i]    (keep the diagonal only for "diagonal").

ECME (Liu & Rubin, 1994) splits the M-step into two conditional maximisations:
``C`` maximises the expected complete-data log-likelihood at the current ``b``
(same formula with ``m_i - b_old``), then ``b`` maximises the *observed*
log-likelihood for the new ``C`` (generalised least squares with weights ``1/v_i``).
Both algorithms increase the log-likelihood at every iteration; ECME is usually much
faster and is the default. CEA's reference implementation is reported to use ECME.

Convergence and boundary maxima
-------------------------------
Iterations run on standardised data (unit-free start and thresholds; estimates are
equivariant under a change of units). The estimate is checked after iterations 1, 2,
4, ... (at most every 32 iterations); convergence is reported when it is certified:
score statistic over the free parameters below ``score_tol`` and first-order (KKT)
condition for every variance at zero. Variances whose maximum is at zero, which EM-type methods
approach only sublinearly, are set exactly to zero when the derivative at zero is
``<= 0`` and the likelihood does not decrease (for ECME the fit then continues on the
reduced problem, zero being an absorbing value). A variance at, or numerically near,
zero whose KKT condition fails is reset to the starting value (at most twice); this
also recovers from starts with tiny variances, from which EM-type steps are too small
to escape.

Along a direction of zero variance the EM update of the mean is degenerate (the
posterior mean equals the prior mean), so classical EM updates the mean along such
directions by generalised least squares; elsewhere it is the textbook EM. For the full
structure, a singular ``C`` is reached through a reduced-rank maximisation over
``C = F F^T`` (the null space of a singular ``C`` is a parameter that EM-type
iterations cannot rotate once a direction is at zero). The iterations are also
interleaved with safeguarded Fisher-scoring steps, accepted only if they keep the
variances feasible and increase the likelihood. These steps change the path, not the
target: the result is the certified maximum-likelihood estimate.

The likelihood can be multimodal with few experiments: use ``n_starts > 1`` (the
message reports when starts disagree).
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from pycirce import _engine
from pycirce.data import CirceData
from pycirce.exceptions import CirceDataError
from pycirce.fitting import FitResult, fit_single_group
from pycirce.model import CirceParams, CovarianceStructure, as_structure

__all__ = ["fit_em"]


def fit_em(
    data: CirceData,
    structure: CovarianceStructure | str = CovarianceStructure.DIAGONAL,
    *,
    algorithm: Literal["em", "ecme"] = "ecme",
    init: CirceParams | None = None,
    n_starts: int = _engine.DEFAULT_N_STARTS,
    rng: np.random.Generator | int | None = None,
    score_tol: float = 1e-8,
    max_iter: int = 100_000,
) -> FitResult:
    """Fit ``(b, C)`` by maximum likelihood with ECME (default) or EM.

    Parameters
    ----------
    data : CirceData
    structure : {"diagonal", "full"}
        ``"diagonal"`` is classical CIRCE (independent parameters).
    algorithm : {"ecme", "em"}
        See the module docstring.
    init : CirceParams, optional
        First starting point; ``C`` must be strictly positive definite. Defaults to
        :func:`pycirce.fitting.default_initial_params`.
    n_starts : int
        Number of starting points (default 10); the first is ``init`` (or the default
        start), the others are random perturbations of the default start drawn from
        ``rng`` (variances log-normal around the default, ``b`` shifted by about one
        standard deviation). The best certified fit is returned; with few experiments the
        likelihood is often multimodal, so a single start is not recommended.
    rng : numpy.random.Generator or int, optional
        Source of the random starts; ``None`` means the fixed seed 0.
    score_tol : float
        Certification threshold of the score statistic (module docstring); the default
        ``1e-8`` puts the estimate within about ``1e-4`` standard errors of the
        stationary point.
    max_iter : int
        Maximum number of iterations per start. A :class:`ConvergenceWarning` is issued
        if no certified estimate is found.

    Returns
    -------
    FitResult

    Warns
    -----
    ConvergenceWarning
        No start reached a certified maximum.
    IdentifiabilityWarning
        Some parameters are not identifiable (their estimates are arbitrary).
    NumericalWarning
        The log-likelihood decreased during the iterations (severe ill-conditioning).
    """
    struct = as_structure(structure)
    if algorithm not in ("em", "ecme"):
        raise CirceDataError(f"unknown algorithm {algorithm!r}; use 'em' or 'ecme'")
    if max_iter < 1 or score_tol <= 0.0:
        raise CirceDataError("max_iter must be >= 1 and score_tol > 0")
    opts = _engine.Options(method=algorithm, score_tol=score_tol, max_iter=max_iter)
    return fit_single_group(data, struct, opts, init=init, n_starts=n_starts, rng=rng)
