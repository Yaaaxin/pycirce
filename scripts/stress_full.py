"""Stress test of the full-covariance estimators on random small problems.

Usage: python scripts/stress_full.py FIRST_SEED LAST_SEED [N_STARTS]

For each seed: 8 to 29 experiments, 2 or 3 parameters, a random covariance (singular in
about 40 % of the seeds). Fits ECME and direct MLE with N_STARTS starts (default 10)
and compares with an independent reference (BFGS on a Cholesky parameterisation,
numerical gradient, 30 random starts, written here without pycirce's estimation code).
Prints the non-certified fits and the fits below the reference by more than 1e-6.
"""

from __future__ import annotations

import sys
import time
import warnings

import numpy as np
from scipy.optimize import minimize

import pycirce as pc


def make(seed: int) -> pc.CirceData:
    rng = np.random.default_rng(seed)
    n, d = int(rng.integers(8, 30)), int(rng.integers(2, 4))
    H = rng.standard_normal((n, d))
    A = rng.standard_normal((d, d)) * 0.3
    if rng.random() < 0.4:
        A[:, 0] = 0.0  # singular truth
    truth = pc.CirceParams.from_arrays(rng.standard_normal(d) * 0.3, A @ A.T, "full")
    return pc.simulate(H, rng.uniform(0.1, 0.4, n), truth, rng=rng)


def reference(data: pc.CirceData, seed: int, n_starts: int = 30) -> float:
    d = data.d
    rows, cols = np.tril_indices(d)
    rng = np.random.default_rng(seed)

    def nll(x: np.ndarray) -> float:
        L = np.zeros((d, d))
        L[rows, cols] = x[d:]
        v = np.einsum("ij,jk,ik->i", data.H, L @ L.T, data.H) + data.s**2
        return float(0.5 * np.sum(np.log(2 * np.pi * v) + (data.r - data.H @ x[:d]) ** 2 / v))

    best = -np.inf
    for _ in range(n_starts):
        x0 = np.concatenate([rng.normal(0, 0.3, d), rng.normal(0, 0.5, rows.size)])
        res = minimize(nll, x0, method="BFGS", options={"gtol": 1e-9, "maxiter": 5000})
        best = max(best, -float(res.fun))
    return best


def main() -> None:
    warnings.simplefilter("ignore")
    lo, hi = int(sys.argv[1]), int(sys.argv[2])
    n_starts = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    noconv: dict[str, list[int]] = {}
    below: dict[str, list[tuple[int, float]]] = {}
    times: dict[str, float] = {}
    for seed in range(lo, hi):
        data = make(seed)
        ref = reference(data, seed)
        for name, fit in (
            ("ecme", lambda: pc.fit_em(data, "full", n_starts=n_starts)),
            ("mle", lambda: pc.fit_mle(data, "full", n_starts=n_starts)),
        ):
            t = time.time()
            f = fit()
            times[name] = times.get(name, 0.0) + time.time() - t
            if not f.converged:
                noconv.setdefault(name, []).append(seed)
            if f.log_likelihood < ref - 1e-6:
                below.setdefault(name, []).append((seed, round(ref - f.log_likelihood, 4)))
    print(f"seeds {lo}..{hi - 1}, n_starts={n_starts}")
    print("not certified:", noconv)
    print("below reference:", {k: (len(v), v) for k, v in below.items()})
    print("seconds:", {k: round(v, 1) for k, v in times.items()})


if __name__ == "__main__":
    main()
