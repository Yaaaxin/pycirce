"""Small linear-algebra helpers shared by the modules (private)."""

from __future__ import annotations

import functools

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

__all__ = [
    "RANK_RTOL",
    "FloatArray",
    "column_norms",
    "is_psd",
    "is_symmetric",
    "min_eigenvalue",
    "tril_indices",
    "variance_design",
    "whitened_svd",
]


def tril_indices(d: int) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Row-major lower-triangular indices (diagonal included) of a ``d x d`` matrix.

    The order is ``(0,0), (1,0), (1,1), (2,0), ...``; it defines the order of the
    ``vech`` parameterisation used everywhere in the package. Cached; the arrays are
    read-only.
    """
    return _tril_indices_cached(d)


@functools.lru_cache(maxsize=64)
def _tril_indices_cached(d: int) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    rows, cols = np.tril_indices(d)
    rows.setflags(write=False)
    cols.setflags(write=False)
    return rows, cols


def is_symmetric(A: FloatArray, rtol: float = 1e-10) -> bool:
    """Return True if ``A`` is symmetric up to a tolerance relative to its largest entry.

    The tolerance has no absolute floor, so the test does not depend on the units.
    """
    scale = float(np.max(np.abs(A))) if A.size else 0.0
    return bool(np.max(np.abs(A - A.T), initial=0.0) <= rtol * scale)


def is_psd(C: FloatArray, rtol: float = 1e-10) -> bool:
    """Return True if the symmetric matrix ``C`` is positive semi-definite.

    The test is invariant to a diagonal change of units ``C -> D C D``: diagonal entries
    must be non-negative, rows of zero-variance entries must be zero (to ``rtol``
    relative to the geometric mean of the diagonal entries involved), and the
    correlation matrix of the remaining entries must have its smallest eigenvalue
    ``>= -rtol``.
    """
    diag = np.diag(C)
    if np.any(diag < 0.0):
        return False
    pos = diag > 0.0
    zero = ~pos
    if np.any(zero):
        bound = rtol * np.sqrt(np.outer(diag, diag).max(initial=0.0))
        if np.any(np.abs(C[zero, :]) > bound):
            return False
    if not np.any(pos):
        return True
    sd = np.sqrt(diag[pos])
    R = C[np.ix_(pos, pos)] / np.outer(sd, sd)
    return bool(np.linalg.eigvalsh(R)[0] >= -rtol)


def min_eigenvalue(A: FloatArray) -> float:
    """Smallest eigenvalue of a symmetric matrix."""
    return float(np.linalg.eigvalsh(A)[0])


def variance_design(H: FloatArray, full: bool) -> FloatArray:
    """Design matrix of the marginal variances with respect to the covariance parameters.

    For experiment ``i`` the marginal variance is ``v_i = h_i^T C h_i + s_i^2``.

    * ``full=False`` (diagonal ``C``): column ``k`` is ``h_ik**2``, the derivative of
      ``v_i`` with respect to ``C_kk``.
    * ``full=True``: one column per lower-triangular entry ``(j, k)`` with ``j >= k``
      in :func:`tril_indices` order; the entry is ``h_ij * h_ik`` on the diagonal and
      ``2 * h_ij * h_ik`` off the diagonal (``C_jk`` and ``C_kj`` move together).

    Parameters
    ----------
    H : ndarray of shape (n, d)
        Sensitivities.
    full : bool
        Whether ``C`` is a full symmetric matrix (True) or diagonal (False).

    Returns
    -------
    ndarray of shape (n, d) or (n, d * (d + 1) / 2)
    """
    if not full:
        return H**2
    rows, cols = tril_indices(H.shape[1])
    factor = np.where(rows == cols, 1.0, 2.0)
    return H[:, rows] * H[:, cols] * factor


RANK_RTOL = 1e-10
"""Numerical rank rule shared by the package: singular values of a column-scaled design
below ``RANK_RTOL * sigma_max`` count as zero (conditioning beyond about 1e10 cannot be
estimated with useful accuracy in double precision)."""


def column_norms(A: FloatArray) -> FloatArray:
    """Euclidean norms of the columns, without overflow or underflow (scaled first)."""
    if A.size == 0:
        return np.zeros(A.shape[1])
    m = np.max(np.abs(A), axis=0)
    safe = np.where(m > 0.0, m, 1.0)
    return np.asarray(m * np.sqrt(np.sum((A / safe) ** 2, axis=0)), dtype=np.float64)


def whitened_svd(
    A: FloatArray, rtol: float = RANK_RTOL
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Economy SVD of ``A`` with unit-norm columns, truncated at the numerical rank.

    Returns ``(U, sv, Vt, scale)`` with ``(A * scale) ~= U diag(sv) Vt`` on the retained
    singular values ``sv > rtol * sv_max`` (zero columns get ``scale = 0``). Then
    ``(A^T A)^+ = diag(scale) Vt^T diag(sv^-2) Vt diag(scale)`` and the projection on
    the column space of ``A`` is ``U U^T``.
    """
    norms = column_norms(A)
    scale = np.where(norms > 0.0, 1.0 / np.where(norms > 0.0, norms, 1.0), 0.0)
    U, sv, Vt = np.linalg.svd(A * scale, full_matrices=False)
    keep = sv > rtol * sv[0] if sv.size and sv[0] > 0.0 else np.zeros(sv.size, dtype=bool)
    return U[:, keep], sv[keep], Vt[keep], scale
