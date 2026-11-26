"""Stress test of the diagonal (classical CIRCE) estimators on random small problems.

Usage: python scripts/stress_diagonal.py FIRST_SEED LAST_SEED

For each seed: 6 to 19 experiments, 2 to 4 parameters, each true variance zero with
probability 0.3. Seed 0 also adds the two seeds on which 0.2.0's BFGS overflowed
(20855, 70091). Fits ECME, EM and direct MLE with the defaults (10 starts), ECME and
MLE with one start, MLE with 20 starts; refits MLE after multiplying the columns of H by
random factors in [1e-3, 1e3]. Prints non-certified fits, fits below the best value
found, and equivariance violations.
"""

from __future__ import annotations

import sys
import time
import warnings

import numpy as np

import pycirce as pc


def make(seed: int) -> tuple[pc.CirceData, pc.CirceData, np.ndarray]:
    rng = np.random.default_rng(seed)
    n, d = int(rng.integers(6, 20)), int(rng.integers(2, 5))
    H = rng.standard_normal((n, d))
    sd = rng.uniform(0, 0.6, d) * rng.choice([0, 1], size=d, p=[0.3, 0.7])
    truth = pc.CirceParams.from_arrays(rng.standard_normal(d) * 0.3, sd**2)
    data = pc.simulate(H, rng.uniform(0.1, 0.4, n), truth, rng=rng)
    sc = 10.0 ** rng.uniform(-3, 3, d)
    return data, pc.CirceData.from_arrays(data.r, data.H * sc, data.s), sc


def main() -> None:
    warnings.simplefilter("ignore")
    lo, hi = int(sys.argv[1]), int(sys.argv[2])
    seeds = list(range(lo, hi)) + ([20855, 70091] if lo == 0 else [])
    noconv: dict[str, list[int]] = {}
    worse: dict[str, list[tuple[int, float]]] = {}
    equiv: list[tuple[int, float]] = []
    times: dict[str, float] = {}
    for seed in seeds:
        data, scaled, sc = make(seed)
        runs = {
            "ecme": lambda: pc.fit_em(data),
            "em": lambda: pc.fit_em(data, algorithm="em"),
            "mle": lambda: pc.fit_mle(data),
            "ecme1": lambda: pc.fit_em(data, n_starts=1),
            "mle1": lambda: pc.fit_mle(data, n_starts=1),
            "mle20": lambda: pc.fit_mle(data, n_starts=20, rng=seed),
        }
        fits = {}
        for name, run in runs.items():
            t = time.time()
            fits[name] = run()
            times[name] = times.get(name, 0.0) + time.time() - t
            if not fits[name].converged:
                noconv.setdefault(name, []).append(seed)
        best = max(f.log_likelihood for f in fits.values())
        for name in ("ecme", "em", "mle", "ecme1", "mle1"):
            if fits[name].log_likelihood < best - 1e-6:
                worse.setdefault(name, []).append(
                    (seed, round(best - fits[name].log_likelihood, 4))
                )
        f2 = pc.fit_mle(scaled)
        same_ll = abs(f2.log_likelihood - fits["mle"].log_likelihood) <= 1e-6
        same_v = np.allclose(
            f2.params.variances * sc**2, fits["mle"].params.variances, rtol=1e-4, atol=1e-7
        )
        if not (same_ll and same_v):
            equiv.append((seed, f2.log_likelihood - fits["mle"].log_likelihood))
    print(f"seeds {lo}..{hi - 1} ({len(seeds)} problems)")
    print("not certified:", noconv)
    print("below the best value:", {k: (len(v), v) for k, v in worse.items()})
    print("equivariance violations:", equiv)
    print("seconds:", {k: round(v, 1) for k, v in times.items()})


if __name__ == "__main__":
    main()
