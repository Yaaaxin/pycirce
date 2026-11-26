"""Simulation helpers: reproducibility, exact conditioning, correct moments."""

from __future__ import annotations

import numpy as np
import pytest

import pycirce as pc
from pycirce.simulate import as_generator


def test_reproducible_with_seed_and_generator() -> None:
    H = pc.make_design(30, 2, rng=4)
    truth = pc.CirceParams.from_arrays([0.1, -0.2], [0.04, 0.01])
    a = pc.simulate(H, np.full(30, 0.1), truth, rng=123)
    b = pc.simulate(H, np.full(30, 0.1), truth, rng=np.random.default_rng(123))
    c = pc.simulate(H, np.full(30, 0.1), truth, rng=124)
    np.testing.assert_array_equal(a.r, b.r)
    assert not np.array_equal(a.r, c.r)


def test_make_design_has_exact_condition_number() -> None:
    H = pc.make_design(40, 3, rng=0, condition_number=10.0, scale=2.0)
    assert H.shape == (40, 3)
    assert np.linalg.cond(H) == pytest.approx(10.0, rel=1e-10)
    assert np.sqrt(np.mean(np.sum(H**2, axis=1))) == pytest.approx(
        2.0 * np.sqrt(np.sum(np.geomspace(1.0, 0.1, 3) ** 2)), rel=1e-10
    )


def test_simulated_moments_match_the_model() -> None:
    n = 200_000
    H = np.tile([[1.0, 0.5]], (n, 1))
    C = np.array([[0.04, 0.01], [0.01, 0.09]])
    truth = pc.CirceParams.from_arrays([0.2, -0.1], C, "full")
    data = pc.simulate(H, np.full(n, 0.3), truth, rng=9)
    mean, var = pc.predictive_moments(H[:1], [0.3], truth)
    assert data.r.mean() == pytest.approx(mean[0], abs=5 * np.sqrt(var[0] / n))
    assert data.r.var() == pytest.approx(var[0], rel=0.02)


def test_singular_covariance_is_allowed() -> None:
    truth = pc.CirceParams.from_arrays([0.5], [0.0])
    data = pc.simulate(np.ones((5, 1)), np.full(5, 1e-12), truth, rng=0)
    np.testing.assert_allclose(data.r, 0.5, atol=1e-9)


def test_grouped_design() -> None:
    H, groups = pc.make_grouped_design(3, 4, 2, rng=0, within_sd=0.0)
    assert H.shape == (12, 2)
    assert groups[:5] == ("g0", "g0", "g0", "g0", "g1")
    np.testing.assert_array_equal(H[0], H[3])  # no within-group spread


@pytest.mark.parametrize("rng", [None, 1.5, True, "seed"])
def test_generator_must_be_explicit(rng: object) -> None:
    with pytest.raises(TypeError):
        as_generator(rng)  # type: ignore[arg-type]


def test_invalid_arguments() -> None:
    truth = pc.CirceParams.from_arrays([0.0, 0.0], [1.0, 1.0])
    with pytest.raises(pc.CirceDataError):
        pc.simulate(np.ones((3, 1)), np.ones(3), truth, rng=0)
    with pytest.raises(pc.CirceDataError):
        pc.simulate(np.ones((3, 2)), np.ones(2), truth, rng=0)
    with pytest.raises(pc.CirceDataError):
        pc.make_design(2, 3, rng=0)
    with pytest.raises(pc.CirceDataError):
        pc.make_design(5, 2, rng=0, condition_number=0.5)
    with pytest.raises(pc.CirceDataError):
        pc.make_grouped_design(0, 2, 2, rng=0)
