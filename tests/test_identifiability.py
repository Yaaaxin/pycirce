"""Rank conditions for identifiability."""

from __future__ import annotations

import numpy as np
import pytest

import pycirce as pc


def test_random_design_is_identifiable() -> None:
    H = pc.make_design(50, 3, rng=0, condition_number=5.0)
    for structure in ("diagonal", "full"):
        report = pc.check_identifiability(H, structure)
        assert report.identifiable
        assert 1.0 <= report.mean_condition <= 5.0 * (1 + 1e-8)
        assert np.isfinite(report.cov_condition)
    assert pc.check_identifiability(H, "full").cov_required == 6


def test_collinear_design_loses_the_mean() -> None:
    x = np.linspace(-1.0, 1.0, 20)
    report = pc.check_identifiability(np.column_stack([x, 3.0 * x]))
    assert report.mean_rank == 1
    assert not report.mean_identifiable
    assert report.mean_condition == np.inf


def test_axis_aligned_design_identifies_variances_but_not_correlation() -> None:
    H = np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 0.0], [0.0, 0.5]] * 5)
    assert pc.check_identifiability(H, "diagonal").identifiable
    full = pc.check_identifiability(H, "full")
    assert full.mean_identifiable
    assert full.cov_rank == 2
    assert full.cov_required == 3
    assert not full.identifiable


def test_too_few_tests_for_full_covariance() -> None:
    H = pc.make_design(5, 3, rng=1)  # 5 < d(d+1)/2 = 6
    assert pc.check_identifiability(H, "diagonal").identifiable
    assert not pc.check_identifiability(H, "full").identifiable


def test_report_agrees_with_fisher_information() -> None:
    H = np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 0.0], [0.0, 0.5]] * 5)
    data = pc.CirceData.from_arrays(np.zeros(20), H, np.ones(20))
    p_full = pc.CirceParams.from_arrays([0.0, 0.0], np.eye(2), "full")
    p_diag = pc.CirceParams.from_arrays([0.0, 0.0], [1.0, 1.0])
    assert pc.standard_errors(data, p_diag).shape == (4,)
    with pytest.raises(pc.IdentifiabilityError):
        pc.standard_errors(data, p_full)


def test_accepts_data_and_zero_matrix() -> None:
    data = pc.CirceData.from_arrays([0.0, 0.0], np.zeros((2, 1)), [1.0, 1.0])
    report = pc.check_identifiability(data)
    assert report.mean_rank == 0
    assert report.mean_condition == np.inf
    assert "identifiable: False" in report.summary()


@pytest.mark.parametrize("bad", [np.ones(3), np.ones((0, 2)), [[np.nan, 1.0]]])
def test_rejects_invalid_input(bad: object) -> None:
    with pytest.raises(pc.CirceDataError):
        pc.check_identifiability(bad)  # type: ignore[arg-type]


def test_custom_tolerance_changes_the_numerical_rank() -> None:
    H = np.array([[1.0, 1.0], [1.0, 1.0 + 1e-7]])  # nearly collinear columns
    assert pc.check_identifiability(H).mean_rank == 2
    assert pc.check_identifiability(H, rtol=1e-6).mean_rank == 1


def test_report_does_not_depend_on_units() -> None:
    """Review: rank and condition used to depend on the column scales."""
    H = pc.make_design(30, 3, rng=1, condition_number=3.0)
    ref = pc.check_identifiability(H, "full")
    for scale in ([1e-6, 1.0, 1e6], [1e8, 1e8, 1.0]):
        rep = pc.check_identifiability(H * np.array(scale), "full")
        assert rep.mean_rank == ref.mean_rank
        assert rep.cov_rank == ref.cov_rank
        assert rep.mean_condition == pytest.approx(ref.mean_condition, rel=1e-6)
        assert rep.cov_condition == pytest.approx(ref.cov_condition, rel=1e-6)
    tiny = np.array([[1.0, 0.0], [0.0, 1e-7]])  # badly scaled but not collinear
    assert pc.check_identifiability(tiny).identifiable


def test_condition_is_infinite_when_rank_deficient() -> None:
    """Review: with n < d the reported condition number used to be finite."""
    H = np.random.default_rng(0).standard_normal((2, 4))
    rep = pc.check_identifiability(H)
    assert rep.mean_rank == 2
    assert np.isinf(rep.mean_condition)
    assert not rep.identifiable
    assert len(rep.unidentified) == 8


def test_unidentified_parameters_are_listed() -> None:
    rng = np.random.default_rng(0)
    H = np.column_stack([rng.standard_normal(10), np.zeros(10), rng.standard_normal(10)])
    data = pc.CirceData.from_arrays(np.zeros(10), H, np.ones(10), param_names=["a", "b", "c"])
    rep = pc.check_identifiability(data)
    assert rep.unidentified == ("b[b]", "C[b,b]")
    assert "not identifiable: b[b], C[b,b]" in rep.summary()
