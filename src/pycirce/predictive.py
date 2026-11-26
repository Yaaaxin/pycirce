"""Predictive evaluation: coverage, interval width, CRPS, log score, group-wise validation.

Three kinds of predictive distribution are supported for the residual ``r`` of a new
experiment:

* :class:`GaussianPredictive`: ``r ~ N(mean, var)`` (plug-in CIRCE estimates);
* :class:`SamplePredictive`: Monte Carlo draws (Bayesian posterior predictive, DIPE
  with uniform propagation);
* :class:`IntervalPredictive`: an interval only (DIPE envelope). Only coverage and
  width are defined for it.

Scores are averaged over experiments. CRPS is in the units of ``r`` (lower is better);
the log score is the mean negative log predictive density (lower is better).

Validation must hold out whole groups (facility or test series): experiments of one
group are similar, so random splits give optimistic scores. See
:func:`leave_one_group_out_evaluation`.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

from pycirce._linalg import FloatArray
from pycirce.data import CirceData, leave_one_group_out
from pycirce.exceptions import CirceDataError, IdentifiabilityWarning
from pycirce.identifiability import predictable_rows
from pycirce.simulate import as_generator

__all__ = [
    "GaussianPredictive",
    "GroupScores",
    "IntervalPredictive",
    "PredictiveScores",
    "Predictor",
    "SamplePredictive",
    "evaluate",
    "gaussian_crps",
    "gaussian_predictor",
    "leave_one_group_out_evaluation",
    "random_split_evaluation",
    "sample_crps",
]

_INV_SQRT_PI = 1.0 / float(np.sqrt(np.pi))


def _vector(name: str, value: ArrayLike) -> FloatArray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise CirceDataError(f"{name}: expected a non-empty finite 1-D array")
    return arr


def gaussian_crps(y: ArrayLike, mean: ArrayLike, sd: ArrayLike) -> FloatArray:
    """Closed-form CRPS of ``N(mean, sd^2)`` at ``y`` (Gneiting & Raftery, 2007).

    ``CRPS = sd * [z (2 Phi(z) - 1) + 2 phi(z) - 1/sqrt(pi)]`` with ``z = (y - mean)/sd``.
    """
    y_a, m_a, s_a = (np.asarray(v, dtype=np.float64) for v in (y, mean, sd))
    if np.any(s_a <= 0.0):
        raise CirceDataError("sd must be strictly positive")
    z = (y_a - m_a) / s_a
    return np.asarray(
        s_a * (z * (2.0 * stats.norm.cdf(z) - 1.0) + 2.0 * stats.norm.pdf(z) - _INV_SQRT_PI),
        dtype=np.float64,
    )


def sample_crps(y: ArrayLike, samples: ArrayLike) -> FloatArray:
    """CRPS of the empirical distribution of ``samples`` at ``y``.

    Uses ``CRPS = E|X - y| - 1/2 E|X - X'|`` with the exact sorted-sample formula for
    the second term (no subsampling).

    Parameters
    ----------
    y : array_like of shape (n,)
    samples : array_like of shape (m, n)
        ``m >= 2`` draws for each of the ``n`` observations.
    """
    y_a = _vector("y", y)
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != y_a.size or x.shape[0] < 2 or not np.all(np.isfinite(x)):
        raise CirceDataError("samples must be a finite array of shape (m >= 2, n)")
    m = x.shape[0]
    term1 = np.mean(np.abs(x - y_a), axis=0)
    xs = np.sort(x, axis=0)
    weights = (2.0 * np.arange(1, m + 1) - m - 1.0)[:, None]
    term2 = np.sum(weights * xs, axis=0) / (m * m)  # = 1/2 E|X - X'|
    return np.asarray(term1 - term2, dtype=np.float64)


@dataclass(frozen=True)
class GaussianPredictive:
    """Gaussian predictive distribution ``N(mean, var)`` per experiment."""

    mean: FloatArray
    var: FloatArray


@dataclass(frozen=True)
class SamplePredictive:
    """Predictive draws, shape ``(m, n)``."""

    samples: FloatArray


@dataclass(frozen=True)
class IntervalPredictive:
    """Predictive interval only."""

    lower: FloatArray
    upper: FloatArray


PredictiveDistribution = GaussianPredictive | SamplePredictive | IntervalPredictive


@dataclass(frozen=True)
class PredictiveScores:
    """Averaged scores over ``n`` experiments (NaN where a score is not defined)."""

    n: int
    level: float
    coverage: float
    mean_width: float
    crps: float
    log_score: float

    def as_dict(self) -> dict[str, float]:
        """Scores as a plain dictionary."""
        return {
            "n": float(self.n),
            "level": self.level,
            "coverage": self.coverage,
            "mean_width": self.mean_width,
            "crps": self.crps,
            "log_score": self.log_score,
        }


def _check_level(level: float) -> None:
    if not 0.0 < level < 1.0:
        raise CirceDataError("level must be in (0, 1)")


def evaluate(
    y: ArrayLike, dist: PredictiveDistribution, *, level: float = 0.95
) -> PredictiveScores:
    """Score a predictive distribution against observed residuals ``y``.

    The central interval at ``level`` is used for coverage and width: Gaussian
    quantiles, empirical sample quantiles, or the interval itself.
    """
    _check_level(level)
    y_a = _vector("y", y)
    n = y_a.size
    alpha = 0.5 * (1.0 - level)
    crps = log_score = float("nan")
    if isinstance(dist, GaussianPredictive):
        mean, var = _vector("mean", dist.mean), _vector("var", dist.var)
        if mean.size != n or var.size != n or np.any(var <= 0.0):
            raise CirceDataError("mean and var must have the size of y, var > 0")
        sd = np.sqrt(var)
        zq = float(stats.norm.ppf(1.0 - alpha))
        lower, upper = mean - zq * sd, mean + zq * sd
        crps = float(np.mean(gaussian_crps(y_a, mean, sd)))
        log_score = float(-np.mean(stats.norm.logpdf(y_a, mean, sd)))
    elif isinstance(dist, SamplePredictive):
        x = np.asarray(dist.samples, dtype=np.float64)
        crps = float(np.mean(sample_crps(y_a, x)))
        lower = np.quantile(x, alpha, axis=0)
        upper = np.quantile(x, 1.0 - alpha, axis=0)
    else:
        lower, upper = _vector("lower", dist.lower), _vector("upper", dist.upper)
        if lower.size != n or upper.size != n or np.any(upper < lower):
            raise CirceDataError("lower/upper must have the size of y with lower <= upper")
    covered = (y_a >= lower) & (y_a <= upper)
    return PredictiveScores(
        n=n,
        level=level,
        coverage=float(np.mean(covered)),
        mean_width=float(np.mean(upper - lower)),
        crps=crps,
        log_score=log_score,
    )


class Predictor(Protocol):
    """Anything that, trained on data, returns a predictive distribution for new tests."""

    def __call__(self, train: CirceData, H: FloatArray, s: FloatArray) -> PredictiveDistribution:
        """Fit on ``train`` and predict experiments with sensitivities ``H``, noise ``s``."""
        ...


@dataclass(frozen=True)
class GroupScores:
    """Scores of one held-out group (or one random split).

    ``predictable`` is the fraction of held-out experiments whose predictive mean and
    variance are identified by the training experiments (see
    :func:`pycirce.identifiability.predictable_rows`); below 1, part of the scores
    reflects start values or priors rather than data.
    """

    label: str
    n_train: int
    scores: PredictiveScores
    predictable: float = 1.0


def _score_fold(
    label: str, train: CirceData, test: CirceData, predictor: Predictor, level: float
) -> GroupScores:
    return GroupScores(
        label=label,
        n_train=train.n,
        scores=evaluate(test.r, predictor(train, test.H, test.s), level=level),
        predictable=float(np.mean(predictable_rows(train.H, test.H))),
    )


def _warn_extrapolation(results: Sequence[GroupScores], what: str) -> None:
    bad = [g for g in results if g.predictable < 1.0]
    if bad:
        detail = ", ".join(f"{g.label} ({1.0 - g.predictable:.0%})" for g in bad[:5])
        warnings.warn(
            f"{what}: some held-out experiments depend on parameter combinations that the "
            f"training experiments do not identify (fraction of the fold): {detail}; their "
            "scores reflect start values or priors, not data",
            IdentifiabilityWarning,
            stacklevel=3,
        )


def _pooled(results: Sequence[GroupScores]) -> PredictiveScores:
    """Experiment-weighted average of group scores."""
    w = np.array([g.scores.n for g in results], dtype=np.float64)

    def avg(values: list[float]) -> float:
        return float(np.sum(w * np.asarray(values)) / np.sum(w))

    return PredictiveScores(
        n=int(np.sum(w)),
        level=results[0].scores.level,
        coverage=avg([g.scores.coverage for g in results]),
        mean_width=avg([g.scores.mean_width for g in results]),
        crps=avg([g.scores.crps for g in results]),
        log_score=avg([g.scores.log_score for g in results]),
    )


def leave_one_group_out_evaluation(
    data: CirceData, predictor: Predictor, *, level: float = 0.95
) -> tuple[list[GroupScores], PredictiveScores]:
    """Hold out each group in turn, train on the others, score the held-out group.

    Returns
    -------
    per_group : list of GroupScores
    pooled : PredictiveScores
        Experiment-weighted average over the held-out groups.

    Warns
    -----
    IdentifiabilityWarning
        When the training groups of a fold do not identify the prediction for some
        held-out experiments (for example a parameter to which only the held-out group
        is sensitive); see ``GroupScores.predictable``.
    """
    _check_level(level)
    results = [
        _score_fold(g, train, test, predictor, level)
        for g, train, test in leave_one_group_out(data)
    ]
    _warn_extrapolation(results, "leave-one-group-out")
    return results, _pooled(results)


def random_split_evaluation(
    data: CirceData,
    predictor: Predictor,
    *,
    n_splits: int,
    test_fraction: float,
    rng: np.random.Generator | int,
    level: float = 0.95,
) -> tuple[list[GroupScores], PredictiveScores]:
    """Repeated random train/test splits that ignore groups (reference for optimism).

    Comparing with :func:`leave_one_group_out_evaluation` quantifies how optimistic
    random splitting is when experiments are grouped.
    """
    _check_level(level)
    if n_splits < 1 or not 0.0 < test_fraction < 1.0:
        raise CirceDataError("n_splits must be >= 1 and test_fraction in (0, 1)")
    n_test = round(test_fraction * data.n)
    if n_test < 1 or n_test >= data.n:
        raise CirceDataError("test_fraction leaves an empty train or test set")
    gen = as_generator(rng)
    results = []
    for k in range(n_splits):
        perm = gen.permutation(data.n)
        train, test = data.subset(np.sort(perm[n_test:])), data.subset(np.sort(perm[:n_test]))
        results.append(_score_fold(f"split{k}", train, test, predictor, level))
    _warn_extrapolation(results, "random split")
    return results, _pooled(results)


def gaussian_predictor(
    fit: Callable[[CirceData], object],
) -> Predictor:
    """Wrap a fitting function returning a :class:`~pycirce.FitResult` into a Predictor.

    Example: ``gaussian_predictor(pycirce.fit_mle)``.
    """
    from pycirce.fitting import FitResult
    from pycirce.model import predictive_moments

    def predictor(train: CirceData, H: FloatArray, s: FloatArray) -> PredictiveDistribution:
        result = fit(train)
        if not isinstance(result, FitResult):
            raise TypeError("fit must return a pycirce.FitResult")
        mean, var = predictive_moments(H, s, result.params)
        return GaussianPredictive(mean=mean, var=var)

    return predictor
