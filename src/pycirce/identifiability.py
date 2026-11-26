"""Identifiability of the linear CIRCE model from the sensitivity matrix alone.

With known measurement variances, the distribution of the data is determined by the
means ``m_i = h_i^T b`` and the variances ``v_i = h_i^T C h_i + s_i^2``. Both are
linear in the parameters, so (for parameters in the interior of the parameter space)

* ``b`` is identifiable iff ``H`` has rank ``d``;
* a diagonal ``C`` is identifiable iff the matrix with rows ``(h_i1^2, ..., h_id^2)``
  has rank ``d``;
* a full ``C`` is identifiable iff the matrix with rows ``h_ij h_ik`` (``j >= k``) has
  rank ``d (d + 1) / 2``.

These conditions need no measurement and can be checked on a planned test matrix.
Full rank does not guarantee *practical* identifiability: a large condition number
means that some combinations are estimated with large uncertainty.

When a rank condition fails, a single parameter is still identifiable when its
coordinate vector is orthogonal to the null space of the design; the report lists the
parameters that are not (for example the variance of a parameter to which no
experiment is sensitive). Columns are scaled to unit norm before the singular value
decomposition, so ranks, conditions and the list do not depend on the units of the
parameters.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from pycirce._linalg import RANK_RTOL, FloatArray, column_norms, variance_design
from pycirce.data import CirceData
from pycirce.exceptions import CirceDataError
from pycirce.model import CovarianceStructure, as_structure, natural_parameter_labels

__all__ = [
    "RANK_RTOL",
    "IdentifiabilityReport",
    "check_identifiability",
    "design_identifiability",
    "predictable_rows",
]


@dataclass(frozen=True)
class IdentifiabilityReport:
    """Rank and conditioning of the mean and covariance designs.

    Attributes
    ----------
    structure : CovarianceStructure
    n : int
        Number of experiments.
    mean_rank, mean_required : int
        Numerical rank of ``H`` and the rank needed (``d``).
    mean_condition : float
        Ratio of extreme singular values of ``H`` (``inf`` if rank deficient).
    cov_rank, cov_required : int
        Numerical rank of the covariance design and the rank needed.
    cov_condition : float
        Ratio of extreme singular values of the covariance design.
    unidentified : tuple of str
        Labels (natural parameterisation, see
        :func:`pycirce.natural_parameter_labels`) of the parameters that are not
        identifiable individually.
    """

    structure: CovarianceStructure
    n: int
    mean_rank: int
    mean_required: int
    mean_condition: float
    cov_rank: int
    cov_required: int
    cov_condition: float
    unidentified: tuple[str, ...] = ()

    @property
    def mean_identifiable(self) -> bool:
        """Whether ``b`` is identifiable."""
        return self.mean_rank == self.mean_required

    @property
    def cov_identifiable(self) -> bool:
        """Whether ``C`` (with the chosen structure) is identifiable."""
        return self.cov_rank == self.cov_required

    @property
    def identifiable(self) -> bool:
        """Whether all parameters are identifiable."""
        return self.mean_identifiable and self.cov_identifiable

    def summary(self) -> str:
        """Plain-text summary."""
        return (
            f"structure={self.structure.value}, n={self.n}\n"
            f"  mean:       rank {self.mean_rank}/{self.mean_required}, "
            f"condition {self.mean_condition:.3g}\n"
            f"  covariance: rank {self.cov_rank}/{self.cov_required}, "
            f"condition {self.cov_condition:.3g}\n"
            f"  identifiable: {self.identifiable}"
            + (f"\n  not identifiable: {', '.join(self.unidentified)}" if self.unidentified else "")
        )


def design_identifiability(
    A: FloatArray, rtol: float | None = None
) -> tuple[int, float, NDArray[np.bool_]]:
    """Rank, condition number and per-column identifiability of a linear design.

    Columns are scaled to unit Euclidean norm (zero columns stay zero) before the
    singular value decomposition. Column ``j`` is identifiable when the null space of
    the design has no component along coordinate ``j``.

    Parameters
    ----------
    A : ndarray of shape (n, p)
    rtol : float, optional
        Singular values below ``rtol * sigma_max`` count as zero; defaults to
        :data:`RANK_RTOL` (``1e-10``).

    Returns
    -------
    rank : int
    condition : float
        ``sigma_max / sigma_min`` of the scaled design; ``inf`` if ``rank < p``.
    identifiable : ndarray of bool, shape (p,)
    """
    p = A.shape[1]
    norms = column_norms(A)
    scaled = A / np.where(norms > 0.0, norms, 1.0)
    _, sv, vt = np.linalg.svd(scaled, full_matrices=True)
    if sv.size == 0 or sv[0] == 0.0:
        return 0, float("inf"), np.zeros(p, dtype=bool)
    tol = (rtol if rtol is not None else RANK_RTOL) * sv[0]
    rank = int(np.sum(sv > tol))
    cond = float(sv[0] / sv[rank - 1]) if rank == p else float("inf")
    null = vt[rank:]  # rows span the null space
    identifiable = np.sqrt(np.sum(null**2, axis=0)) <= 1e-6
    return rank, cond, identifiable


def check_identifiability(
    data: CirceData | ArrayLike,
    structure: CovarianceStructure | str = CovarianceStructure.DIAGONAL,
    *,
    rtol: float | None = None,
) -> IdentifiabilityReport:
    """Check the rank conditions of the module docstring.

    Parameters
    ----------
    data : CirceData or array_like of shape (n, d)
        Data, or only the sensitivity matrix ``H`` (e.g. a planned test matrix).
    structure : {"diagonal", "full"}
    rtol : float, optional
        Singular values below ``rtol * sigma_max`` count as zero. Defaults to
        ``max(shape) * machine epsilon`` (the NumPy ``matrix_rank`` convention).
    """
    struct = as_structure(structure)
    H = data.H if isinstance(data, CirceData) else np.asarray(data, dtype=np.float64)
    if H.ndim != 2 or H.shape[0] < 1 or H.shape[1] < 1 or not np.all(np.isfinite(H)):
        raise CirceDataError("H must be a finite array of shape (n, d) with n, d >= 1")
    full = struct is CovarianceStructure.FULL
    names = (
        data.param_names
        if isinstance(data, CirceData)
        else tuple(f"p{k}" for k in range(H.shape[1]))
    )
    D = variance_design(H, full)
    mean_rank, mean_cond, mean_ok = design_identifiability(H, rtol)
    cov_rank, cov_cond, cov_ok = design_identifiability(D, rtol)
    labels = natural_parameter_labels(names, struct)
    ok = np.concatenate([mean_ok, cov_ok])
    return IdentifiabilityReport(
        structure=struct,
        n=int(H.shape[0]),
        mean_rank=mean_rank,
        mean_required=int(H.shape[1]),
        mean_condition=mean_cond,
        cov_rank=cov_rank,
        cov_required=int(D.shape[1]),
        cov_condition=cov_cond,
        unidentified=tuple(lab for lab, flag in zip(labels, ok, strict=True) if not flag),
    )


def _null_basis(A: FloatArray, norms: FloatArray, rtol: float | None) -> FloatArray:
    scaled = A / norms
    n, p = scaled.shape
    if n == 0:
        return np.eye(p)
    _, sv, vt = np.linalg.svd(scaled, full_matrices=True)
    if sv.size == 0 or sv[0] == 0.0:
        return np.eye(p)
    tol = (rtol if rtol is not None else RANK_RTOL) * sv[0]
    return np.asarray(vt[int(np.sum(sv > tol)) :], dtype=np.float64)


def predictable_rows(
    H_train: ArrayLike, H_test: ArrayLike, rtol: float | None = None
) -> NDArray[np.bool_]:
    """Whether the training design identifies the prediction for each test row.

    The predictive mean ``h^T b`` is identified when ``h`` is orthogonal to the null space
    of ``H_train``; the predictive variance of the diagonal model, ``sum_k h_k^2 C_kk``,
    when ``h o h`` is orthogonal to the null space of ``H_train o H_train``. A test row
    failing either condition is an extrapolation: its prediction depends on values the
    training data do not determine (start values, priors). Columns are scaled to unit
    norm first, so the result does not depend on units.

    Returns
    -------
    ndarray of bool, shape (m,)
    """
    A = np.asarray(H_train, dtype=np.float64)
    B = np.asarray(H_test, dtype=np.float64)
    if A.ndim != 2 or B.ndim != 2 or A.shape[1] != B.shape[1]:
        raise CirceDataError("H_train and H_test must be 2-D with the same number of columns")
    out = np.ones(B.shape[0], dtype=bool)
    for train, test in ((A, B), (A**2, B**2)):
        norms = column_norms(train)
        norms = np.where(norms > 0.0, norms, 1.0)
        null = _null_basis(train, norms, rtol)
        if null.shape[0] == 0:
            continue
        scaled = test / norms
        resid = column_norms((scaled @ null.T).T)
        size = column_norms(scaled.T)
        out &= resid <= 1e-6 * np.where(size > 0.0, size, 1.0)
    return out
