"""DIPE (Determination of Input Parameters uncertaintiEs, IRSN), linearised version.

Reference procedure (Joucla & Probst, 2008; Wu et al., 2021, appendix C), for one
parameter ``theta`` and one quantity of interest:

1. run the code over a grid of ``theta``;
2. for each ``theta``, the coverage rate ``P(theta)`` is the fraction of experimental
   points lying above the simulated curve;
3. assuming negligible measurement uncertainty, that some ``theta`` reproduces each
   point, and a monotonic response, ``P`` is read as a pseudo-CDF of ``theta``;
4. the range is given by the ``theta`` values where ``P`` equals 2.5 % and 97.5 %.

Pseudo-CDFs of several experiments are averaged. Several parameters are treated one at
a time, the others being fixed at their nominal values.

Linearised form used here
-------------------------
With one scalar quantity of interest per experiment and the linear model of
:mod:`pycirce.model`, the simulated value for parameter ``k`` (others at ``alpha*``)
is ``y_nominal_i + h_ik * theta`` (``theta`` relative to ``alpha*``). The single value
that reproduces experiment ``i`` is ``theta_ik = r_i / h_ik``.

Orientation. Read literally, step 2 ("fraction of points above the curve") is not
monotonic in ``theta`` when the sensitivities of the experiments have different signs:
a point lies above the curve for ``theta < theta_ik`` if ``h_ik > 0`` but for
``theta > theta_ik`` if ``h_ik < 0``. This implementation orients every experiment the
same way, i.e. its pseudo-CDF is the step ``1[theta >= theta_ik]``. The average over
experiments is then the empirical CDF of ``{theta_ik}`` and the DIPE range is a pair of
its quantiles. With sensitivities of one sign this is exactly DIPE; with mixed signs it
is the natural monotone version, which literal DIPE is not.

Quantiles. DIPE reads the range where the (step) pseudo-CDF reaches ``(1 - level)/2``
and ``(1 + level)/2``; the default ``quantile_method="inverted_cdf"`` does exactly
that, so the range always contains at least ``level`` of the matching values (for
``n <= 40`` and ``level = 0.95`` it is ``[min, max]``). Interpolated quantiles
(``"linear"``) give narrower ranges that bound fewer experiments at small ``n``.

Insensitive experiments. An experiment barely sensitive to parameter ``k`` gives a
huge ``|theta_ik|`` (any residual, even pure measurement noise, is explained by a large
change of ``theta``) and can set the range on its own. Experiments are used for
parameter ``k`` only if ``|h_ik| >= min_rel_sensitivity * max_i |h_ik|`` (default 5 %);
the result reports how many were excluded and which experiments set each bound, so the
choice can be reviewed.

Known limitations (inherited from DIPE): measurement uncertainty is ignored, each
parameter is assumed to explain the whole discrepancy on its own, and only ranges
(no distribution, no correlation) are produced. IRSN's own implementation may differ
in details (grid interpolation, handling of insensitive tests); compare with it
before drawing conclusions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from pycirce._linalg import FloatArray
from pycirce.data import CirceData
from pycirce.exceptions import CirceDataError
from pycirce.predictive import (
    IntervalPredictive,
    PredictiveDistribution,
    Predictor,
    SamplePredictive,
)
from pycirce.simulate import as_generator

__all__ = [
    "DipeResult",
    "dipe_predictor",
    "fit_dipe",
    "predictive_interval",
    "predictive_samples",
]


@dataclass(frozen=True, eq=False)
class DipeResult:
    """DIPE ranges, relative to ``alpha_star``.

    Attributes
    ----------
    lower, upper : ndarray of shape (d,)
        Range of each parameter (``theta``, i.e. relative to ``alpha_star``).
    level : float
        Nominal fraction of experiments bounded by the range (0.95 in DIPE).
    n_used : tuple of int
        Number of experiments used for each parameter.
    n_excluded : tuple of int
        Number of experiments excluded as insensitive, per parameter.
    matching_values : tuple of ndarray
        Sorted ``theta_ik = r_i / h_ik`` of the experiments used, one array per parameter.
    drivers : tuple of (str, str)
        Test ids of the experiments whose matching values are the lower and upper
        bounds (the nearest ones for interpolated quantiles), per parameter.
    """

    lower: FloatArray
    upper: FloatArray
    level: float
    n_used: tuple[int, ...]
    n_excluded: tuple[int, ...]
    matching_values: tuple[FloatArray, ...]
    drivers: tuple[tuple[str, str], ...]

    def absolute(self, alpha_star: ArrayLike) -> tuple[FloatArray, FloatArray]:
        """Ranges on the absolute scale: ``alpha_star + lower``, ``alpha_star + upper``."""
        a = np.asarray(alpha_star, dtype=np.float64)
        if a.shape != self.lower.shape:
            raise CirceDataError(f"alpha_star: expected shape {self.lower.shape}")
        return a + self.lower, a + self.upper


def fit_dipe(
    data: CirceData,
    *,
    level: float = 0.95,
    min_rel_sensitivity: float = 0.05,
    quantile_method: str = "inverted_cdf",
) -> DipeResult:
    """Compute linearised DIPE ranges (see module docstring).

    Parameters
    ----------
    data : CirceData
    level : float
        Fraction of experiments the range should bound (0.95 in DIPE).
    min_rel_sensitivity : float
        Experiment ``i`` is used for parameter ``k`` if
        ``|h_ik| >= min_rel_sensitivity * max_i |h_ik|`` (and ``h_ik != 0``).
    quantile_method : str
        Passed to :func:`numpy.quantile`. The default ``"inverted_cdf"`` reads the
        step pseudo-CDF as DIPE does; ``"linear"`` interpolates it.

    Raises
    ------
    CirceDataError
        If fewer than two experiments are sensitive to some parameter.
    """
    if not 0.0 < level < 1.0:
        raise CirceDataError("level must be in (0, 1)")
    if not 0.0 <= min_rel_sensitivity <= 1.0:
        raise CirceDataError("min_rel_sensitivity must be in [0, 1]")
    alpha = 0.5 * (1.0 - level)
    lower, upper, used, excluded, values, drivers = [], [], [], [], [], []
    ids = np.asarray(data.test_ids, dtype=object)
    for k in range(data.d):
        h = data.H[:, k]
        scale = float(np.max(np.abs(h)))
        mask = (np.abs(h) >= min_rel_sensitivity * scale) & (h != 0.0)
        if int(np.sum(mask)) < 2:
            raise CirceDataError(
                f"DIPE needs at least two experiments sensitive to '{data.param_names[k]}'"
            )
        theta = data.r[mask] / h[mask]
        order = np.argsort(theta, kind="stable")
        sorted_theta, sorted_ids = theta[order], ids[mask][order]
        q = np.quantile(sorted_theta, [alpha, 1.0 - alpha], method=quantile_method)  # type: ignore[call-overload]
        lower.append(float(q[0]))
        upper.append(float(q[1]))
        used.append(int(np.sum(mask)))
        excluded.append(int(np.sum(h != 0.0) - np.sum(mask)))
        values.append(sorted_theta)
        lo_i = int(np.argmin(np.abs(sorted_theta - q[0])))
        hi_i = int(np.argmin(np.abs(sorted_theta - q[1])))
        drivers.append((str(sorted_ids[lo_i]), str(sorted_ids[hi_i])))
    for arr in values:
        arr.setflags(write=False)
    return DipeResult(
        lower=np.asarray(lower),
        upper=np.asarray(upper),
        level=level,
        n_used=tuple(used),
        n_excluded=tuple(excluded),
        matching_values=tuple(values),
        drivers=tuple(drivers),
    )


def predictive_interval(result: DipeResult, H: ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Envelope of ``h^T theta`` when every parameter ranges over its DIPE interval.

    This is the joint "box" propagation through the linearised code. It ignores
    measurement uncertainty, as DIPE does.
    """
    H_a = np.asarray(H, dtype=np.float64)
    if H_a.ndim != 2 or H_a.shape[1] != result.lower.size:
        raise CirceDataError(f"H must have shape (m, {result.lower.size})")
    a = H_a * result.lower
    b = H_a * result.upper
    return np.sum(np.minimum(a, b), axis=1), np.sum(np.maximum(a, b), axis=1)


def predictive_samples(
    result: DipeResult, H: ArrayLike, *, n_samples: int, rng: np.random.Generator | int
) -> FloatArray:
    """Draws of ``h^T theta`` with independent uniform parameters on the DIPE ranges.

    This is how DIPE ranges are commonly used in forward propagation. Shape
    ``(n_samples, m)``. Measurement uncertainty is not added.
    """
    H_a = np.asarray(H, dtype=np.float64)
    if H_a.ndim != 2 or H_a.shape[1] != result.lower.size or n_samples < 2:
        raise CirceDataError("H must have shape (m, d) and n_samples >= 2")
    gen = as_generator(rng)
    theta = gen.uniform(result.lower, result.upper, size=(n_samples, result.lower.size))
    return np.asarray(theta @ H_a.T, dtype=np.float64)


def dipe_predictor(
    *,
    mode: Literal["envelope", "uniform"] = "envelope",
    level: float = 0.95,
    n_samples: int = 4000,
    rng: np.random.Generator | int = 0,
    min_rel_sensitivity: float = 0.05,
    quantile_method: str = "inverted_cdf",
) -> Predictor:
    """Predictor (see :mod:`pycirce.predictive`) built on DIPE ranges.

    ``"envelope"`` gives an interval only; ``"uniform"`` gives Monte Carlo draws, so CRPS
    is also defined. The returned object follows the ``Predictor`` protocol.
    """
    if mode not in ("envelope", "uniform"):
        raise CirceDataError("mode must be 'envelope' or 'uniform'")
    gen = as_generator(rng)

    def predictor(train: CirceData, H: FloatArray, s: FloatArray) -> PredictiveDistribution:
        del s  # DIPE ignores measurement uncertainty
        res = fit_dipe(
            train,
            level=level,
            min_rel_sensitivity=min_rel_sensitivity,
            quantile_method=quantile_method,
        )
        if mode == "envelope":
            lo, hi = predictive_interval(res, H)
            return IntervalPredictive(lower=lo, upper=hi)
        return SamplePredictive(predictive_samples(res, H, n_samples=n_samples, rng=gen))

    return predictor
