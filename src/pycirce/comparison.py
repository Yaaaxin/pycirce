"""Side-by-side comparison of CIRCE and DIPE on the same data.

* Parameter level: CIRCE fluctuation interval ``b_k -/+ z sqrt(C_kk)`` (maximum
  likelihood, diagonal ``C``) versus the DIPE range, both relative to ``alpha_star``.
* Predictive level (requires groups): leave-one-group-out coverage and mean width of
  the central interval for CIRCE (Gaussian plug-in, includes measurement noise), DIPE
  envelope (box propagation) and DIPE uniform propagation; CRPS where defined.

The two methods answer different questions (a distribution of the parameter versus a
range that bounds the data), so the comparison should be read as "what each method
implies for new experiments", not as a test of one against the other.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from pycirce._linalg import FloatArray
from pycirce.data import CirceData
from pycirce.dipe import DipeResult, dipe_predictor, fit_dipe
from pycirce.exceptions import CirceDataError
from pycirce.fitting import FitResult
from pycirce.likelihood import fit_mle
from pycirce.predictive import (
    GroupScores,
    PredictiveScores,
    gaussian_predictor,
    leave_one_group_out_evaluation,
)

__all__ = ["CirceDipeComparison", "compare_circe_dipe"]


@dataclass(frozen=True, eq=False)
class CirceDipeComparison:
    """Result of :func:`compare_circe_dipe`."""

    param_names: tuple[str, ...]
    level: float
    circe: FitResult
    dipe: DipeResult
    circe_intervals: FloatArray  # (d, 2)
    dipe_intervals: FloatArray  # (d, 2)
    pooled_scores: dict[str, PredictiveScores]
    group_scores: dict[str, list[GroupScores]]

    def summary(self) -> str:
        """Plain-text summary."""
        pct = f"{100 * self.level:.0f}%"
        lines = [f"Parameter intervals ({pct}, relative to alpha_star):"]
        for k, name in enumerate(self.param_names):
            c, dp = self.circe_intervals[k], self.dipe_intervals[k]
            lines.append(
                f"  {name:<16s} CIRCE [{c[0]: .4g}, {c[1]: .4g}]   "
                f"DIPE [{dp[0]: .4g}, {dp[1]: .4g}]  (n_used={self.dipe.n_used[k]})"
            )
        if self.pooled_scores:
            lines.append(f"Leave-one-group-out predictive scores ({pct} intervals):")
            lines.append(f"  {'method':<26s} {'coverage':>9s} {'width':>10s} {'CRPS':>10s}")
            for method, sc in self.pooled_scores.items():
                lines.append(
                    f"  {method:<26s} {sc.coverage:9.3f} {sc.mean_width:10.4g} {sc.crps:10.4g}"
                )
        else:
            lines.append("No group labels: predictive comparison not computed.")
        return "\n".join(lines)


def compare_circe_dipe(
    data: CirceData, *, level: float = 0.95, rng: np.random.Generator | int = 0
) -> CirceDipeComparison:
    """Compare CIRCE (maximum likelihood, diagonal) with linearised DIPE.

    Parameters
    ----------
    data : CirceData
        Predictive scores are computed only if the data has at least two groups.
    level : float
        Nominal level of all intervals.
    rng : Generator or int
        Used by the DIPE uniform propagation.
    """
    if not 0.0 < level < 1.0:
        raise CirceDataError("level must be in (0, 1)")
    circe = fit_mle(data)
    dipe = fit_dipe(data, level=level)
    z = float(stats.norm.ppf(0.5 * (1.0 + level)))
    sd = circe.params.std
    circe_iv = np.column_stack([circe.params.b - z * sd, circe.params.b + z * sd])
    dipe_iv = np.column_stack([dipe.lower, dipe.upper])
    pooled: dict[str, PredictiveScores] = {}
    per_group: dict[str, list[GroupScores]] = {}
    if data.groups is not None and len(set(data.groups)) >= 2:
        predictors = {
            "CIRCE (MLE, Gaussian)": gaussian_predictor(fit_mle),
            "DIPE envelope": dipe_predictor(mode="envelope", level=level),
            "DIPE uniform": dipe_predictor(mode="uniform", level=level, rng=rng),
        }
        for name, pred in predictors.items():
            per_group[name], pooled[name] = leave_one_group_out_evaluation(data, pred, level=level)
    return CirceDipeComparison(
        param_names=data.param_names,
        level=level,
        circe=circe,
        dipe=dipe,
        circe_intervals=circe_iv,
        dipe_intervals=dipe_iv,
        pooled_scores=pooled,
        group_scores=per_group,
    )
