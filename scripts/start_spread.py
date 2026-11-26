"""Experiment that chose the random-start distribution (diagonal structure).

Usage: python scripts/start_spread.py

Sixteen "hard" seeds (those on which a single start missed the best maximum in the
first 300-problem stress test). For each setting (spread of the log-variances,
spread of b in units of sqrt(c0), number of starts) counts the fits of fit_mle and
fit_em (ECME) that end below the best of two 40-start runs. Uses a local copy of the
start generator; the package uses spread 2 and b spread 1.
"""

from __future__ import annotations

import math
import warnings

import numpy as np

import pycirce as pc
from pycirce import _engine as eng

warnings.simplefilter("ignore")
HARD = [1, 11, 16, 74, 78, 84, 143, 160, 189, 198, 201, 202, 234, 267, 273, 283]


def small_problem(seed: int) -> pc.CirceData:
    rng = np.random.default_rng(seed)
    n, d = int(rng.integers(6, 20)), int(rng.integers(2, 5))
    H = rng.standard_normal((n, d))
    sd = rng.uniform(0, 0.6, d) * rng.choice([0, 1], size=d, p=[0.3, 0.7])
    truth = pc.CirceParams.from_arrays(rng.standard_normal(d) * 0.3, sd**2)
    return pc.simulate(H, rng.uniform(0.1, 0.4, n), truth, rng=rng)


def make_starts(spread: float, b_spread: float):  # type: ignore[no-untyped-def]
    def starts(P, n_starts, rng):  # type: ignore[no-untyped-def]
        b0, c0 = eng._default_start(P)
        out = [(b0.copy(), np.full((P.q, P.d), c0))]
        for _ in range(n_starts - 1):
            c = c0 * np.exp(rng.normal(0.0, spread, size=P.q * P.d))
            out.append(
                (b0 + b_spread * math.sqrt(c0) * rng.standard_normal(P.d), c.reshape(P.q, P.d))
            )
        return out, c0

    return starts


original = eng._starts
best = {}
for seed in HARD:
    d = small_problem(seed)
    best[seed] = max(
        pc.fit_mle(d, n_starts=40, rng=99).log_likelihood,
        pc.fit_em(d, n_starts=40, rng=98).log_likelihood,
    )
for spread, b_spread in ((1.0, 1.0), (2.0, 1.0), (2.0, 0.5), (3.0, 1.0)):
    eng._starts = make_starts(spread, b_spread)
    for n_starts in (5, 10):
        misses = 0
        for seed in HARD:
            d = small_problem(seed)
            for fit in (pc.fit_mle(d, n_starts=n_starts), pc.fit_em(d, n_starts=n_starts)):
                misses += fit.log_likelihood < best[seed] - 1e-6
        print(
            f"spread={spread} b_spread={b_spread} n_starts={n_starts}: "
            f"{misses} misses / {2 * len(HARD)}"
        )
eng._starts = original
