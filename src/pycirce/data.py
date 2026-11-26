"""Validated container for the input of a linear CIRCE analysis.

Input table schema (one row per experiment)
-------------------------------------------
============  ========  ==========================================================
column        required  meaning
============  ========  ==========================================================
test_id       yes       unique identifier of the experiment
group         no        facility or test series; used for leave-one-group-out
z             yes       measured value of the quantity of interest
y_nominal     yes       code output at the expansion point ``alpha_star``
h_<name>      >= 1      derivative of the code output w.r.t. parameter ``<name>``
s             yes       measurement standard deviation (ONE sigma, > 0)
============  ========  ==========================================================

The residual used by the model is ``r = z - y_nominal``. Parameter names are the
suffixes of the ``h_`` columns, in column order. Extra columns are ignored.

Whether a parameter is a multiplier or the logarithm of a multiplier is decided
upstream when the derivatives are computed; this module does not transform it.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from os import PathLike
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from pycirce._linalg import FloatArray
from pycirce.exceptions import CirceDataError

if TYPE_CHECKING:
    import pandas as pd

__all__ = ["H_PREFIX", "REQUIRED_COLUMNS", "CirceData", "leave_one_group_out"]

REQUIRED_COLUMNS: tuple[str, ...] = ("test_id", "z", "y_nominal", "s")
H_PREFIX = "h_"
GROUP_COLUMN = "group"


def _as_float_array(name: str, value: ArrayLike, ndim: int) -> FloatArray:
    try:
        arr = np.array(value, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise CirceDataError(f"{name}: cannot be converted to a float array ({exc})") from exc
    if arr.ndim != ndim:
        raise CirceDataError(f"{name}: expected {ndim} dimension(s), got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise CirceDataError(f"{name}: contains NaN or infinite values")
    arr.setflags(write=False)
    return arr


def _is_missing(value: Any) -> bool:
    """Return True for None, NaN floats and pandas missing values (NA, NaT)."""
    if value is None:
        return True
    if type(value).__name__ in ("NAType", "NaTType"):
        return True
    if isinstance(value, (float, np.floating)):
        return bool(np.isnan(value))
    return False


def _as_labels(name: str, values: Sequence[Any], n: int, *, unique: bool) -> tuple[str, ...]:
    values = list(values)
    missing = [i for i, v in enumerate(values) if _is_missing(v)]
    if missing:
        raise CirceDataError(f"{name}: missing labels at positions {missing[:5]}")
    labels = tuple(str(v) for v in values)
    if len(labels) != n:
        raise CirceDataError(f"{name}: expected {n} entries, got {len(labels)}")
    if any(label == "" for label in labels):
        raise CirceDataError(f"{name}: empty labels are not allowed")
    if unique and len(set(labels)) != n:
        dupes = sorted(label for label, count in Counter(labels).items() if count > 1)
        raise CirceDataError(f"{name}: duplicated entries {dupes[:5]}")
    return labels


@dataclass(frozen=True, eq=False)
class CirceData:
    """Immutable, validated data of a linear CIRCE analysis.

    Use :meth:`from_arrays`, :meth:`from_dataframe` or :meth:`read_csv` rather than the
    constructor. All arrays are copied and made read-only.

    Attributes
    ----------
    r : ndarray of shape (n,)
        Residuals ``z - y_nominal``.
    H : ndarray of shape (n, d)
        Sensitivities of the code output to the ``d`` parameters at ``alpha_star``.
    s : ndarray of shape (n,)
        Measurement standard deviations (one sigma), strictly positive.
    param_names : tuple of str, length d
    test_ids : tuple of str, length n
    groups : tuple of str of length n, or None
    alpha_star : ndarray of shape (d,)
        Expansion point of the linearisation (zeros by default).
    """

    r: FloatArray
    H: FloatArray
    s: FloatArray
    param_names: tuple[str, ...]
    test_ids: tuple[str, ...]
    groups: tuple[str, ...] | None
    alpha_star: FloatArray

    def __post_init__(self) -> None:
        n = self.r.shape[0] if self.r.ndim == 1 else -1
        if self.r.ndim != 1 or n < 1:
            raise CirceDataError(f"r: expected a non-empty 1-D array, got shape {self.r.shape}")
        if self.H.ndim != 2 or self.H.shape[0] != n or self.H.shape[1] < 1:
            raise CirceDataError(f"H: expected shape ({n}, d) with d >= 1, got {self.H.shape}")
        if self.s.shape != (n,):
            raise CirceDataError(f"s: expected shape ({n},), got {self.s.shape}")
        if np.any(self.s <= 0.0):
            raise CirceDataError("s: measurement standard deviations must be strictly positive")
        with np.errstate(over="ignore", under="ignore"):
            s2 = self.s**2
            in_range = (
                np.all(np.isfinite(s2))
                and np.all(s2 > 0.0)
                and np.all(np.isfinite(self.r**2))
                and np.all(np.isfinite(self.H**2))
                and np.all(np.isfinite((self.H / self.s[:, None]) ** 2))
                and np.all(np.isfinite((self.r / self.s) ** 2))
            )
        if not in_range:
            raise CirceDataError(
                "values out of floating-point range (squares overflow or underflow); "
                "express r, H and s in other units"
            )
        d = self.H.shape[1]
        if self.alpha_star.shape != (d,):
            raise CirceDataError(f"alpha_star: expected shape ({d},), got {self.alpha_star.shape}")
        if len(self.param_names) != d or len(set(self.param_names)) != d:
            raise CirceDataError("param_names: must contain d distinct names")
        if len(self.test_ids) != n or len(set(self.test_ids)) != n:
            raise CirceDataError("test_ids: must contain n distinct identifiers")
        if self.groups is not None and len(self.groups) != n:
            raise CirceDataError("groups: must contain n labels")
        for arr in (self.r, self.H, self.s, self.alpha_star):
            if arr.dtype != np.float64 or arr.flags.writeable:
                raise CirceDataError("arrays must be read-only float64; use CirceData.from_arrays")

    # ------------------------------------------------------------------ constructors
    @classmethod
    def from_arrays(
        cls,
        r: ArrayLike,
        H: ArrayLike,
        s: ArrayLike,
        *,
        param_names: Sequence[str] | None = None,
        test_ids: Sequence[Any] | None = None,
        groups: Sequence[Any] | None = None,
        alpha_star: ArrayLike | None = None,
    ) -> CirceData:
        """Build validated data from arrays.

        Parameters
        ----------
        r : array_like of shape (n,)
            Residuals ``z - y_nominal``.
        H : array_like of shape (n, d)
            Sensitivities. A 1-D array is rejected; pass ``H[:, None]`` for ``d = 1``.
        s : array_like of shape (n,)
            Measurement standard deviations (one sigma, > 0).
        param_names : sequence of str, optional
            Defaults to ``("p0", ..., "p{d-1}")``.
        test_ids : sequence, optional
            Defaults to ``("0", ..., "{n-1}")``.
        groups : sequence, optional
            Group label per experiment (facility, test series).
        alpha_star : array_like of shape (d,), optional
            Expansion point; defaults to zeros.

        Raises
        ------
        CirceDataError
            If any requirement in the module docstring is violated.
        """
        r_arr = _as_float_array("r", r, 1)
        H_arr = _as_float_array("H", H, 2)
        s_arr = _as_float_array("s", s, 1)
        n, d = r_arr.shape[0], H_arr.shape[1]
        a_arr = _as_float_array("alpha_star", np.zeros(d) if alpha_star is None else alpha_star, 1)
        names = _as_labels(
            "param_names",
            [f"p{k}" for k in range(d)] if param_names is None else param_names,
            d,
            unique=True,
        )
        ids = _as_labels("test_ids", range(n) if test_ids is None else test_ids, n, unique=True)
        grp = None if groups is None else _as_labels("groups", groups, n, unique=False)
        return cls(
            r=r_arr, H=H_arr, s=s_arr, param_names=names, test_ids=ids, groups=grp, alpha_star=a_arr
        )

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame, *, alpha_star: ArrayLike | None = None) -> CirceData:
        """Build validated data from a table following the module-level schema.

        Raises
        ------
        CirceDataError
            Missing required columns, no ``h_`` column, or invalid values.
        """
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise CirceDataError(f"missing required column(s): {missing}")
        h_cols = [str(c) for c in df.columns if str(c).startswith(H_PREFIX)]
        names = [c[len(H_PREFIX) :] for c in h_cols]
        if not h_cols or any(name == "" for name in names):
            raise CirceDataError(f"need at least one column named '{H_PREFIX}<parameter>'")
        z = _as_float_array("z", df["z"].to_numpy(), 1)
        y = _as_float_array("y_nominal", df["y_nominal"].to_numpy(), 1)
        groups = df[GROUP_COLUMN].tolist() if GROUP_COLUMN in df.columns else None
        return cls.from_arrays(
            z - y,
            df[h_cols].to_numpy(),
            df["s"].to_numpy(),
            param_names=names,
            test_ids=df["test_id"].tolist(),
            groups=groups,
            alpha_star=alpha_star,
        )

    @classmethod
    def read_csv(
        cls, path: str | PathLike[str], *, alpha_star: ArrayLike | None = None, **kwargs: Any
    ) -> CirceData:
        """Read a CSV file following the module-level schema (requires pandas)."""
        try:
            import pandas as pd
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ImportError("read_csv requires pandas: pip install 'pycirce[io]'") from exc
        kwargs.setdefault("dtype", {"test_id": str, GROUP_COLUMN: str})
        return cls.from_dataframe(pd.read_csv(path, **kwargs), alpha_star=alpha_star)

    # ------------------------------------------------------------------ accessors
    @property
    def n(self) -> int:
        """Number of experiments."""
        return int(self.H.shape[0])

    @property
    def d(self) -> int:
        """Number of uncertain parameters."""
        return int(self.H.shape[1])

    def subset(self, indices: ArrayLike) -> CirceData:
        """Return the data restricted to ``indices`` (integer positions or boolean mask)."""
        idx = np.asarray(indices)
        if idx.dtype == bool:
            if idx.shape != (self.n,):
                raise CirceDataError(f"boolean mask must have shape ({self.n},)")
            idx = np.flatnonzero(idx)
        if idx.ndim != 1 or idx.size == 0 or not np.issubdtype(idx.dtype, np.integer):
            raise CirceDataError("indices must be a non-empty 1-D integer array or boolean mask")
        if np.any(idx < 0) or np.any(idx >= self.n) or np.unique(idx).size != idx.size:
            raise CirceDataError("indices must be distinct and within [0, n)")
        return CirceData.from_arrays(
            self.r[idx],
            self.H[idx],
            self.s[idx],
            param_names=self.param_names,
            test_ids=[self.test_ids[i] for i in idx],
            groups=None if self.groups is None else [self.groups[i] for i in idx],
            alpha_star=self.alpha_star,
        )


def leave_one_group_out(data: CirceData) -> Iterator[tuple[str, CirceData, CirceData]]:
    """Yield ``(group, train, test)`` splits, holding out one group at a time.

    Groups are visited in sorted order. Splitting by facility or test series avoids
    the optimistic bias of random splits when experiments of one group are similar.

    Raises
    ------
    CirceDataError
        If the data has no group labels or fewer than two groups.
    """
    if data.groups is None:
        raise CirceDataError("leave_one_group_out requires group labels")
    labels: NDArray[np.str_] = np.asarray(data.groups)
    unique = sorted(set(data.groups))
    if len(unique) < 2:
        raise CirceDataError("leave_one_group_out requires at least two groups")
    for g in unique:
        mask = labels == g
        yield g, data.subset(~mask), data.subset(mask)
