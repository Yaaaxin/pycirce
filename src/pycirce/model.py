r"""Linear CIRCE model: parameters, marginal likelihood, score and Fisher information.

Model
-----
For experiment ``i = 1..n``::

    r_i = h_i^T a_i + eps_i,   a_i ~ N(b, C),   eps_i ~ N(0, s_i^2),

all independent, where ``a_i = X_i - alpha_star`` is the deviation of the
(log-)parameter of experiment ``i`` from the expansion point, ``b = mu - alpha_star``
and ``C`` is the covariance of the parameter (diagonal in classical CIRCE).
Integrating ``a_i`` out gives the marginal model used for estimation::

    r_i ~ N(m_i, v_i),   m_i = h_i^T b,   v_i = h_i^T C h_i + s_i^2.

Natural parameterisation
------------------------
``theta = (b, c)`` where ``c = diag(C)`` for the diagonal structure and
``c = vech(C)`` (lower triangle, row-major, see :func:`pycirce._linalg.tril_indices`)
for the full structure. Fisher information and standard errors use this order.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np
from numpy.typing import ArrayLike

from pycirce._linalg import (
    RANK_RTOL,
    FloatArray,
    is_psd,
    is_symmetric,
    tril_indices,
    variance_design,
    whitened_svd,
)
from pycirce.data import CirceData
from pycirce.exceptions import CirceDataError, IdentifiabilityError

__all__ = [
    "CirceParams",
    "CovarianceStructure",
    "as_structure",
    "boundary_derivative",
    "fisher_information",
    "log_likelihood",
    "marginal_moments",
    "natural_parameter_labels",
    "predictive_moments",
    "score",
    "standard_errors",
]

_LOG_2PI = float(np.log(2.0 * np.pi))


class CovarianceStructure(str, Enum):
    """Structure of the parameter covariance ``C``."""

    DIAGONAL = "diagonal"
    FULL = "full"


def as_structure(value: CovarianceStructure | str) -> CovarianceStructure:
    """Convert ``"diagonal"`` / ``"full"`` (or an enum member) to :class:`CovarianceStructure`."""
    try:
        return CovarianceStructure(value)
    except ValueError as exc:
        raise CirceDataError(f"unknown covariance structure {value!r}") from exc


@dataclass(frozen=True, eq=False)
class CirceParams:
    """Immutable parameters ``(b, C)`` of the linear CIRCE model.

    Use :meth:`from_arrays` to build an instance; it validates and copies the inputs.

    Attributes
    ----------
    b : ndarray of shape (d,)
        Mean of ``a_i``, i.e. ``mu - alpha_star``.
    C : ndarray of shape (d, d)
        Covariance of ``a_i``; symmetric positive semi-definite, diagonal when
        ``structure`` is ``DIAGONAL``.
    structure : CovarianceStructure
    """

    b: FloatArray
    C: FloatArray
    structure: CovarianceStructure

    def __post_init__(self) -> None:
        if self.b.ndim != 1 or self.b.size < 1:
            raise CirceDataError(f"b: expected a non-empty 1-D array, got shape {self.b.shape}")
        d = self.b.size
        if self.C.shape != (d, d):
            raise CirceDataError(f"C: expected shape ({d}, {d}), got {self.C.shape}")
        for name, arr in (("b", self.b), ("C", self.C)):
            if arr.dtype != np.float64 or arr.flags.writeable:
                raise CirceDataError(f"{name}: must be read-only float64; use from_arrays")
            if not np.all(np.isfinite(arr)):
                raise CirceDataError(f"{name}: contains NaN or infinite values")
        if not np.array_equal(self.C, self.C.T):
            raise CirceDataError("C: must be exactly symmetric; use from_arrays")
        if self.structure is CovarianceStructure.DIAGONAL and np.any(
            self.C[~np.eye(d, dtype=bool)] != 0.0
        ):
            raise CirceDataError("C: off-diagonal entries must be zero for a diagonal structure")
        if not is_psd(self.C):
            raise CirceDataError("C: must be positive semi-definite")

    @classmethod
    def from_arrays(
        cls,
        b: ArrayLike,
        C: ArrayLike,
        structure: CovarianceStructure | str = CovarianceStructure.DIAGONAL,
    ) -> CirceParams:
        """Build validated parameters.

        Parameters
        ----------
        b : array_like of shape (d,)
        C : array_like of shape (d, d), or shape (d,) of variances for a diagonal structure
        structure : {"diagonal", "full"}

        Raises
        ------
        CirceDataError
            Wrong shapes, non-finite values, asymmetric or non-PSD ``C``, or non-zero
            off-diagonal entries with a diagonal structure.
        """
        struct = as_structure(structure)
        b_arr = np.array(b, dtype=np.float64, copy=True)
        C_arr = np.array(C, dtype=np.float64, copy=True)
        if C_arr.ndim == 1:
            if struct is not CovarianceStructure.DIAGONAL:
                raise CirceDataError("C: a 1-D array of variances is only valid for 'diagonal'")
            C_arr = np.diag(C_arr)
        if C_arr.ndim == 2 and C_arr.shape[0] == C_arr.shape[1]:
            if not is_symmetric(C_arr):
                raise CirceDataError("C: must be symmetric")
            C_arr = 0.5 * (C_arr + C_arr.T)
        b_arr.setflags(write=False)
        C_arr.setflags(write=False)
        return cls(b=b_arr, C=C_arr, structure=struct)

    @property
    def d(self) -> int:
        """Number of parameters."""
        return int(self.b.size)

    @property
    def variances(self) -> FloatArray:
        """Diagonal of ``C``."""
        return np.diag(self.C).copy()

    @property
    def std(self) -> FloatArray:
        """Standard deviations ``sqrt(diag(C))``."""
        return np.sqrt(np.maximum(self.variances, 0.0))

    @property
    def correlation(self) -> FloatArray:
        """Correlation matrix of ``C``; rows/columns of zero-variance parameters are NaN."""
        sd = self.std
        with np.errstate(divide="ignore", invalid="ignore"):
            corr = self.C / np.outer(sd, sd)
        corr[sd == 0.0, :] = np.nan
        corr[:, sd == 0.0] = np.nan
        return corr

    def mu(self, alpha_star: ArrayLike) -> FloatArray:
        """Mean of the (log-)parameter itself: ``b + alpha_star``."""
        a = np.asarray(alpha_star, dtype=np.float64)
        if a.shape != (self.d,):
            raise CirceDataError(f"alpha_star: expected shape ({self.d},), got {a.shape}")
        return self.b + a

    def natural(self) -> FloatArray:
        """Natural parameter vector ``(b, c)`` (see module docstring)."""
        if self.structure is CovarianceStructure.DIAGONAL:
            c = np.diag(self.C)
        else:
            c = self.C[tril_indices(self.d)]
        return np.concatenate([self.b, c])


def natural_parameter_labels(
    param_names: Sequence[str], structure: CovarianceStructure | str
) -> tuple[str, ...]:
    """Human-readable labels of the natural parameter vector, in order."""
    struct = as_structure(structure)
    names = list(param_names)
    labels = [f"b[{p}]" for p in names]
    if struct is CovarianceStructure.DIAGONAL:
        labels += [f"C[{p},{p}]" for p in names]
    else:
        rows, cols = tril_indices(len(names))
        labels += [f"C[{names[j]},{names[k]}]" for j, k in zip(rows, cols, strict=True)]
    return tuple(labels)


def _check_compatible(data: CirceData, params: CirceParams) -> None:
    if data.d != params.d:
        raise CirceDataError(f"data has d={data.d} parameters but params has d={params.d}")


def predictive_moments(
    H: ArrayLike, s: ArrayLike, params: CirceParams
) -> tuple[FloatArray, FloatArray]:
    """Mean and variance of ``r`` for experiments with sensitivities ``H`` and noise ``s``.

    Parameters
    ----------
    H : array_like of shape (m, d)
    s : array_like of shape (m,)
    params : CirceParams

    Returns
    -------
    mean, var : ndarray of shape (m,)
    """
    H_arr = np.asarray(H, dtype=np.float64)
    s_arr = np.asarray(s, dtype=np.float64)
    if H_arr.ndim != 2 or H_arr.shape[1] != params.d or s_arr.shape != (H_arr.shape[0],):
        raise CirceDataError("H must have shape (m, d) and s shape (m,)")
    if not (np.all(np.isfinite(H_arr)) and np.all(np.isfinite(s_arr))):
        raise CirceDataError("H and s must be finite")
    if np.any(s_arr < 0.0):
        raise CirceDataError("s: standard deviations must be non-negative")
    mean = H_arr @ params.b
    var = np.einsum("ij,jk,ik->i", H_arr, params.C, H_arr) + s_arr**2
    return mean, var


def marginal_moments(data: CirceData, params: CirceParams) -> tuple[FloatArray, FloatArray]:
    """Marginal mean ``m_i`` and variance ``v_i`` of each residual ``r_i``."""
    _check_compatible(data, params)
    return predictive_moments(data.H, data.s, params)


def log_likelihood(data: CirceData, params: CirceParams) -> float:
    """Marginal log-likelihood ``sum_i log N(r_i; m_i, v_i)``."""
    mean, var = marginal_moments(data, params)
    e = data.r - mean
    return float(-0.5 * np.sum(_LOG_2PI + np.log(var) + e**2 / var))


def score(data: CirceData, params: CirceParams) -> tuple[FloatArray, FloatArray]:
    """Gradient of the log-likelihood.

    Returns
    -------
    grad_b : ndarray of shape (d,)
        ``sum_i h_i e_i / v_i`` with ``e_i = r_i - m_i``.
    G : ndarray of shape (d, d), symmetric
        Matrix gradient with respect to ``C`` treated as unconstrained:
        ``d loglik = trace(G dC)`` with ``G = 1/2 sum_i (e_i^2 / v_i^2 - 1 / v_i) h_i h_i^T``.
        The derivative with respect to a diagonal entry ``C_kk`` is ``G_kk``; with
        respect to a symmetric off-diagonal pair ``C_jk = C_kj`` it is ``2 G_jk``.
    """
    mean, var = marginal_moments(data, params)
    e = data.r - mean
    grad_b = data.H.T @ (e / var)
    w = 0.5 * (e**2 / var**2 - 1.0 / var)
    G = (data.H * w[:, None]).T @ data.H
    return grad_b, 0.5 * (G + G.T)


def fisher_information(data: CirceData, params: CirceParams) -> FloatArray:
    """Return the expected Fisher information in the natural parameterisation ``(b, c)``.

    For independent Gaussian observations the information is
    ``sum_i dm_i dm_i^T / v_i + dv_i dv_i^T / (2 v_i^2)``; mean and variance blocks are
    orthogonal because ``m_i`` does not depend on ``C`` nor ``v_i`` on ``b``.
    """
    A, B = _whitened_designs(data, params)
    I_bb = A.T @ A
    I_cc = B.T @ B
    p_b, p_c = A.shape[1], B.shape[1]
    info = np.zeros((p_b + p_c, p_b + p_c))
    info[:p_b, :p_b] = I_bb
    info[p_b:, p_b:] = I_cc
    return info


def _whitened_designs(data: CirceData, params: CirceParams) -> tuple[FloatArray, FloatArray]:
    """Return ``A = H / sqrt(v)`` and ``B = Dv / (sqrt(2) v)`` (``I = A^T A``, ``B^T B``).

    Dividing before multiplying avoids overflow of ``Dv^2`` or ``v^2`` at extreme units.
    """
    _, var = marginal_moments(data, params)
    full = params.structure is CovarianceStructure.FULL
    A = data.H / np.sqrt(var)[:, None]
    B = variance_design(data.H, full) / (np.sqrt(2.0) * var)[:, None]
    return A, B


def standard_errors(
    data: CirceData, params: CirceParams, *, rcond: float = RANK_RTOL
) -> FloatArray:
    """Wald standard errors from the inverse expected Fisher information.

    The order is the natural parameterisation, see :func:`natural_parameter_labels`.
    These are asymptotic standard errors: they are unreliable when a variance is near
    zero (boundary of the parameter space) or when ``n`` is small. The inverse is
    computed from a column-scaled SVD of the whitened designs (``I = A^T A``), so the
    singularity test does not depend on the units and uses the package's rank rule
    (singular values below ``rcond * sigma_max``).

    Raises
    ------
    IdentifiabilityError
        If the information matrix is numerically singular.
    """
    out = []
    for design in _whitened_designs(data, params):
        _, sv, Vt, scale = whitened_svd(design, rcond)
        if sv.size < design.shape[1] or np.any(scale == 0.0):
            raise IdentifiabilityError(
                "Fisher information is singular: some parameters are not identifiable from "
                "these experiments (see pycirce.check_identifiability)"
            )
        out.append(scale**2 * np.sum((Vt / sv[:, None]) ** 2, axis=0))
    return np.sqrt(np.concatenate(out))


def boundary_derivative(data: CirceData, params: CirceParams) -> FloatArray:
    """Return the derivative of the log-likelihood w.r.t. each ``C_kk`` at ``C_kk = 0``.

    Only defined for the diagonal structure. For parameter ``k`` the other entries are
    kept at their values in ``params``. A value ``<= 0`` means that, along this
    coordinate, the likelihood does not increase when moving away from zero variance:
    the first-order (KKT) condition for a maximum at the boundary ``C_kk = 0`` holds.
    """
    if params.structure is not CovarianceStructure.DIAGONAL:
        raise CirceDataError("boundary_derivative is only defined for the diagonal structure")
    out = np.empty(params.d)
    for k in range(params.d):
        v = params.variances
        v[k] = 0.0
        _, G = score(data, CirceParams.from_arrays(params.b, v, CovarianceStructure.DIAGONAL))
        out[k] = G[k, k]
    return out
