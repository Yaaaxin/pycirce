"""Shared fixtures: well-identified simulated problems with known truth."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

import pycirce as pc


@dataclass(frozen=True)
class Problem:
    data: pc.CirceData
    truth: pc.CirceParams


def make_problem(
    d: int,
    structure: str,
    *,
    n: int = 300,
    seed: int = 0,
    noise: float = 0.1,
    correlation: float = 0.3,
    condition_number: float = 2.0,
) -> Problem:
    """Simulated problem whose MLE is in the interior of the parameter space."""
    rng = np.random.default_rng(seed)
    H = pc.make_design(n, d, rng=rng, condition_number=condition_number)
    b = np.linspace(0.3, -0.5, d)
    sd = np.linspace(0.5, 0.3, d)
    if structure == "diagonal":
        C = np.diag(sd**2)
    else:
        R = np.full((d, d), correlation)
        np.fill_diagonal(R, 1.0)
        C = R * np.outer(sd, sd)
    truth = pc.CirceParams.from_arrays(b, C, structure)
    data = pc.simulate(H, np.full(n, noise), truth, rng=rng)
    return Problem(data=data, truth=truth)


@pytest.fixture(params=[1, 2, 3], ids=lambda d: f"d{d}")
def dim(request: pytest.FixtureRequest) -> int:
    return int(request.param)


@pytest.fixture(params=["diagonal", "full"])
def structure(request: pytest.FixtureRequest) -> str:
    return str(request.param)


@pytest.fixture
def problem(dim: int, structure: str) -> Problem:
    return make_problem(dim, structure, seed=100 * dim)
