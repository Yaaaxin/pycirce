"""Reproducers of the review findings and of the difficulties met while fixing them.

Usage: python scripts/review_repros.py

Each block prints what 0.3.0 gives; the expected outcome is in the comment and in
docs/development_log.md.
"""

from __future__ import annotations

import warnings

import numpy as np

import pycirce as pc

warnings.simplefilter("ignore")


def small_problem(seed: int) -> pc.CirceData:
    rng = np.random.default_rng(seed)
    n, d = int(rng.integers(6, 20)), int(rng.integers(2, 5))
    H = rng.standard_normal((n, d))
    sd = rng.uniform(0, 0.6, d) * rng.choice([0, 1], size=d, p=[0.3, 0.7])
    truth = pc.CirceParams.from_arrays(rng.standard_normal(d) * 0.3, sd**2)
    return pc.simulate(H, rng.uniform(0.1, 0.4, n), truth, rng=rng)


def show(label: str, fit: pc.FitResult) -> None:
    print(
        f"{label:<34s} loglik={fit.log_likelihood: .10f} converged={fit.converged} "
        f"n_iter={fit.n_iter} S={fit.score_statistic:.1e}"
    )


# Review 1, repro A: tiny starting variance. 0.2.0: "converged" at -191.73, maximum -20.45.
rng = np.random.default_rng(3)
H = pc.make_design(100, 2, rng=rng)
data = pc.simulate(
    H, np.full(100, 0.1), pc.CirceParams.from_arrays([0.1, -0.2], [0.09, 0.04]), rng=rng
)
init = pc.CirceParams.from_arrays([0.2, -0.2], [1e-12, 0.05])
for alg in ("ecme", "em"):
    show(f"repro A {alg}", pc.fit_em(data, init=init, n_starts=1, algorithm=alg))  # type: ignore[arg-type]
show("repro A direct-mle", pc.fit_mle(data, init=init, n_starts=1))

# Review 1, repro B: column of H multiplied by 1e4 (expected: same maximum, scaled estimates).
scaled = pc.CirceData.from_arrays(data.r, H * np.array([1e4, 1.0]), data.s)
for alg in ("ecme", "em"):
    show(f"repro B {alg}", pc.fit_em(scaled, algorithm=alg))  # type: ignore[arg-type]
show("repro B direct-mle", pc.fit_mle(scaled))

# Review 1: seeds on which 0.2.0's BFGS overflowed (expected: finite, certified).
for seed in (20855, 70091):
    show(f"crash seed {seed}", pc.fit_mle(small_problem(seed)))

# Fixing: seed 2, interior maximum very close to zero (slow EM-type tail before the
# Fisher-scoring steps; expected: all three at -7.9227832).
d2 = small_problem(2)
show("seed 2 ecme", pc.fit_em(d2))
show("seed 2 em", pc.fit_em(d2, algorithm="em"))
show("seed 2 direct-mle", pc.fit_mle(d2))

# Fixing: seed 11, two certified local maxima (-1.2777 and -1.1151).
d11 = small_problem(11)
show("seed 11 ecme, 1 start", pc.fit_em(d11, n_starts=1))
show("seed 11 ecme, 10 starts", pc.fit_em(d11))
print("  final loglik of each start:", np.round(pc.fit_em(d11).start_logliks, 4))
