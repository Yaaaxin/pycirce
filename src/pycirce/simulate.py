"""Simulation of data from the linear CIRCE model, with known true parameters.

All functions take an explicit random generator or integer seed; global NumPy random
state is never used, so every simulation is reproducible.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from pycirce._linalg import FloatArray
from pycirce.data import CirceData
from pycirce.exceptions import CirceDataError
from pycirce.model import CirceParams

__all__ = ["as_generator", "make_design", "make_grouped_design", "simulate"]


def as_generator(rng: np.random.Generator | int) -> np.random.Generator:
    """Return ``rng`` if it is a Generator, or a new Generator seeded with the integer."""
    if isinstance(rng, np.random.Generator):
        return rng
    if isinstance(rng, (int, np.integer)) and not isinstance(rng, bool):
        return np.random.default_rng(int(rng))
    raise TypeError("rng must be a numpy.random.Generator or an integer seed")


def simulate(
    H: ArrayLike,
    s: ArrayLike,
    params: CirceParams,
    *,
    rng: np.random.Generator | int,
    alpha_star: ArrayLike | None = None,
    param_names: Sequence[str] | None = None,
    test_ids: Sequence[Any] | None = None,
    groups: Sequence[Any] | None = None,
) -> CirceData:
    """Draw ``r_i = h_i^T a_i + eps_i`` with ``a_i ~ N(b, C)`` and ``eps_i ~ N(0, s_i^2)``.

    ``C`` may be singular (zero variances are allowed).

    Returns
    -------
    CirceData
        Validated data; the truth is ``params`` (and ``mu = params.b + alpha_star``).
    """
    gen = as_generator(rng)
    H_arr = np.asarray(H, dtype=np.float64)
    s_arr = np.asarray(s, dtype=np.float64)
    if H_arr.ndim != 2 or H_arr.shape[1] != params.d:
        raise CirceDataError(f"H must have shape (n, {params.d})")
    n = H_arr.shape[0]
    if s_arr.shape != (n,):
        raise CirceDataError(f"s must have shape ({n},)")
    w, V = np.linalg.eigh(params.C)
    root = V * np.sqrt(np.maximum(w, 0.0))  # root @ root.T == C
    a = params.b + gen.standard_normal((n, params.d)) @ root.T
    r = np.einsum("ij,ij->i", H_arr, a) + s_arr * gen.standard_normal(n)
    return CirceData.from_arrays(
        r,
        H_arr,
        s_arr,
        param_names=param_names,
        test_ids=test_ids,
        groups=groups,
        alpha_star=alpha_star,
    )


def make_design(
    n: int,
    d: int,
    *,
    rng: np.random.Generator | int,
    condition_number: float = 1.0,
    scale: float = 1.0,
) -> FloatArray:
    """Random sensitivity matrix ``H`` (n, d) with an exact condition number.

    ``H = U diag(sigma) V^T`` with random orthonormal ``U`` (n, d) and ``V`` (d, d) and
    singular values spaced geometrically from ``scale * sqrt(n)`` down to
    ``scale * sqrt(n) / condition_number``. The root-mean-square row norm is therefore
    ``scale * sqrt(sum_k g_k^2)`` with ``g_k`` the geometric factors in ``[1/cond, 1]``:
    ``scale * sqrt(d)`` when ``condition_number = 1``, less otherwise.
    """
    if n < d or d < 1:
        raise CirceDataError("make_design requires n >= d >= 1")
    if condition_number < 1.0 or scale <= 0.0:
        raise CirceDataError("condition_number must be >= 1 and scale > 0")
    gen = as_generator(rng)
    U, _ = np.linalg.qr(gen.standard_normal((n, d)))
    V, _ = np.linalg.qr(gen.standard_normal((d, d)))
    sv = scale * np.sqrt(n) * np.geomspace(1.0, 1.0 / condition_number, d)
    return np.asarray((U * sv) @ V.T, dtype=np.float64)


def make_grouped_design(
    n_groups: int,
    per_group: int,
    d: int,
    *,
    rng: np.random.Generator | int,
    within_sd: float = 0.1,
    scale: float = 1.0,
) -> tuple[FloatArray, tuple[str, ...]]:
    """Sensitivities clustered by group, mimicking tests run on the same facility.

    Each group has a centre drawn from ``N(0, scale^2 I)``; its experiments are the
    centre plus ``N(0, (within_sd * scale)^2 I)`` noise.

    Returns
    -------
    H : ndarray of shape (n_groups * per_group, d)
    groups : tuple of str
        ``"g0", "g1", ...`` repeated ``per_group`` times.
    """
    if n_groups < 1 or per_group < 1 or d < 1 or within_sd < 0.0 or scale <= 0.0:
        raise CirceDataError("invalid arguments to make_grouped_design")
    gen = as_generator(rng)
    centres = scale * gen.standard_normal((n_groups, d))
    noise = within_sd * scale * gen.standard_normal((n_groups, per_group, d))
    H = (centres[:, None, :] + noise).reshape(n_groups * per_group, d)
    groups = tuple(f"g{g}" for g in range(n_groups) for _ in range(per_group))
    return H, groups
