"""Direct maximisation of the marginal likelihood (independent of EM).

The objective is the exact marginal log-likelihood, maximised with L-BFGS-B and its
analytic gradient on standardised data, in an unconstrained-by-construction
parameterisation with bounds:

* diagonal: log standard deviations ``eta_k`` with ``C_kk = exp(2 eta_k)``;
* full: Cholesky factor ``L`` of ``C`` with log-diagonal entries.

Bounds on the log standard deviations (``[-20, 15]`` in standardised units, where 0
means a parameter contributing as much variance as the measurement noise) prevent
overflow. Variances whose maximum is at zero, which the log parameterisation cannot
represent, are set exactly to zero when the derivative at zero is ``<= 0`` and the
likelihood does not decrease, and the maximisation continues over the remaining
parameters. Convergence is certified as for :func:`pycirce.fit_em` (score statistic and
KKT conditions); a failed KKT condition resets the variance and restarts.
"""

from __future__ import annotations

import numpy as np

from pycirce import _engine
from pycirce.data import CirceData
from pycirce.exceptions import CirceDataError
from pycirce.fitting import FitResult, fit_single_group
from pycirce.model import CirceParams, CovarianceStructure, as_structure

__all__ = ["fit_mle"]


def fit_mle(
    data: CirceData,
    structure: CovarianceStructure | str = CovarianceStructure.DIAGONAL,
    *,
    init: CirceParams | None = None,
    n_starts: int = _engine.DEFAULT_N_STARTS,
    rng: np.random.Generator | int | None = None,
    score_tol: float = 1e-8,
    max_iter: int = 10_000,
) -> FitResult:
    """Maximise the marginal likelihood directly (L-BFGS-B, analytic gradient).

    Parameters
    ----------
    data : CirceData
    structure : {"diagonal", "full"}
    init : CirceParams, optional
        Strictly positive-definite first start; defaults to the same deterministic
        start as :func:`pycirce.fit_em`.
    n_starts : int
        Number of starting points (see :func:`pycirce.fit_em`).
    rng : numpy.random.Generator or int, optional
        Source of the random starts; ``None`` means the fixed seed 0.
    score_tol : float
        Certification threshold of the score statistic.
    max_iter : int
        Maximum number of L-BFGS-B iterations per run.

    Returns
    -------
    FitResult
        ``loglik_trace`` is empty.
    """
    struct = as_structure(structure)
    if max_iter < 1 or score_tol <= 0.0:
        raise CirceDataError("max_iter must be >= 1 and score_tol > 0")
    opts = _engine.Options(method="direct-mle", score_tol=score_tol, max_iter=max_iter)
    return fit_single_group(data, struct, opts, init=init, n_starts=n_starts, rng=rng)
