"""MCMC convergence diagnostics (Vehtari, Gelman, Simpson, Carpenter & Buerkner, 2021).

* :func:`rhat`: rank-normalised split-R-hat, maximum of the bulk and tail (folded)
  versions. Values above 1.01 indicate that chains have not mixed.
* :func:`ess_bulk`: bulk effective sample size of the rank-normalised split chains,
  with Geyer's initial positive and monotone sequence estimator of the autocorrelation
  time, as in Stan and ArviZ (including the extra term after truncation).
* :func:`ess_tail`: minimum of the effective sample sizes of the 5 % and 95 % quantile
  indicators; it governs the reliability of credible-interval endpoints.

Inputs are arrays of shape ``(chains, draws)``; the functions return NaN for constant
draws. With a single chain, :func:`rhat` still compares the two halves of the chain
(split-R-hat), whereas ArviZ 1.3 returns NaN; run several chains in practice.
Implemented here to avoid a version-dependent dependency on ArviZ; the results are
checked against ArviZ in the test suite when it is installed.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

from pycirce._linalg import FloatArray
from pycirce.exceptions import CirceDataError

__all__ = ["ess_bulk", "ess_tail", "rhat"]


def _as_chains(x: ArrayLike) -> FloatArray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 4 or not np.all(np.isfinite(arr)):
        raise CirceDataError("draws must be a finite array of shape (chains, draws >= 4)")
    return arr


def _split(x: FloatArray) -> FloatArray:
    half = x.shape[1] // 2
    return np.concatenate([x[:, :half], x[:, x.shape[1] - half :]], axis=0)


def _rank_normalise(x: FloatArray) -> FloatArray:
    ranks = stats.rankdata(x, method="average").reshape(x.shape)
    return np.asarray(stats.norm.ppf((ranks - 0.375) / (x.size + 0.25)), dtype=np.float64)


def _basic_rhat(x: FloatArray) -> float:
    n = x.shape[1]
    W = float(np.mean(np.var(x, axis=1, ddof=1)))
    if W <= 0.0:
        return float("nan")
    B = n * float(np.var(np.mean(x, axis=1), ddof=1))
    return float(np.sqrt(((n - 1) / n * W + B / n) / W))


def rhat(x: ArrayLike) -> float:
    """Rank-normalised split-R-hat (maximum of bulk and tail versions)."""
    arr = _as_chains(x)
    if np.ptp(arr) == 0.0:
        return float("nan")
    bulk = _basic_rhat(_rank_normalise(_split(arr)))
    folded = np.abs(arr - np.median(arr))
    tail = _basic_rhat(_rank_normalise(_split(folded)))
    return float(max(bulk, tail))


def _autocovariance(x: FloatArray) -> FloatArray:
    """Biased autocovariance of each row, via FFT."""
    n = x.shape[1]
    centred = x - x.mean(axis=1, keepdims=True)
    size = 2 ** int(np.ceil(np.log2(2 * n)))
    f = np.fft.rfft(centred, n=size, axis=1)
    acov = np.fft.irfft(f * np.conj(f), n=size, axis=1)[:, :n] / n
    return np.asarray(acov, dtype=np.float64)


def _ess(x: FloatArray) -> float:
    """Effective sample size of chains ``x`` (rows), Stan/ArviZ estimator."""
    m, n = x.shape
    if float(np.max(x) - np.min(x)) < np.finfo(np.float64).resolution:
        return float(x.size)
    acov = _autocovariance(x)
    mean_var = float(np.mean(acov[:, 0])) * n / (n - 1.0)
    var_plus = mean_var * (n - 1.0) / n
    if m > 1:
        var_plus += float(np.var(np.mean(x, axis=1), ddof=1))
    rho = np.zeros(n)
    rho_even, rho_odd = 1.0, 1.0 - (mean_var - float(np.mean(acov[:, 1]))) / var_plus
    rho[0], rho[1] = rho_even, rho_odd
    # Geyer's initial positive sequence
    t = 1
    while t < n - 3 and rho_even + rho_odd > 0.0:
        rho_even = 1.0 - (mean_var - float(np.mean(acov[:, t + 1]))) / var_plus
        rho_odd = 1.0 - (mean_var - float(np.mean(acov[:, t + 2]))) / var_plus
        if rho_even + rho_odd >= 0.0:
            rho[t + 1], rho[t + 2] = rho_even, rho_odd
        t += 2
    max_t = t - 2
    if rho_even > 0.0:  # improves the estimate when the sequence is truncated early
        rho[max_t + 1] = rho_even
    # Geyer's initial monotone sequence
    t = 1
    while t <= max_t - 2:
        if rho[t + 1] + rho[t + 2] > rho[t - 1] + rho[t]:
            rho[t + 1] = rho[t + 2] = 0.5 * (rho[t - 1] + rho[t])
        t += 2
    tau = -1.0 + 2.0 * float(np.sum(rho[: max_t + 1])) + float(np.sum(rho[max_t + 1 : max_t + 2]))
    tau = max(tau, 1.0 / np.log10(m * n))  # Stan's safeguard against antithetic chains
    return float(m * n / tau)


def ess_bulk(x: ArrayLike) -> float:
    """Bulk effective sample size of draws of shape ``(chains, draws)``."""
    arr = _as_chains(x)
    if np.ptp(arr) == 0.0:
        return float("nan")
    return _ess(_rank_normalise(_split(arr)))


def ess_tail(x: ArrayLike) -> float:
    """Tail effective sample size: minimum over the 5 % and 95 % quantile indicators."""
    arr = _as_chains(x)
    if np.ptp(arr) == 0.0:
        return float("nan")
    q05, q95 = np.quantile(arr, [0.05, 0.95])
    return min(
        _ess(_split((arr <= q05).astype(np.float64))),
        _ess(_split((arr <= q95).astype(np.float64))),
    )
