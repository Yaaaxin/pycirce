"""End-to-end example on simulated data with known truth.

Run with:  python examples/quickstart.py
"""

from __future__ import annotations

import numpy as np

import pycirce as pc


def main() -> None:
    rng = np.random.default_rng(2027)

    # 1. A test matrix: 3 facilities x 15 tests, 2 closure-relation multipliers.
    H, groups = pc.make_grouped_design(3, 15, 2, rng=rng, within_sd=0.3)
    print(pc.check_identifiability(H, "diagonal").summary(), "\n")

    # 2. Known truth (log-multipliers) and simulated measurements.
    truth = pc.CirceParams.from_arrays(b=[0.15, -0.30], C=[0.20**2, 0.10**2])
    data = pc.simulate(
        H,
        np.full(H.shape[0], 0.05),
        truth,
        rng=rng,
        groups=groups,
        param_names=["htc", "friction"],
    )

    # 3. Fit with the three estimators; they must agree.
    fits = {
        "direct MLE": pc.fit_mle(data),
        "EM": pc.fit_em(data),
        "ECME": pc.fit_em(data, algorithm="ecme"),
    }
    for name, fit in fits.items():
        print(f"--- {name}")
        print(fit.summary(data.param_names), "\n")

    # 4. Asymptotic standard errors at the MLE.
    best = fits["direct MLE"]
    se = pc.standard_errors(data, best.params)
    labels = pc.natural_parameter_labels(data.param_names, "diagonal")
    for label, est, err, true in zip(
        labels, best.params.natural(), se, truth.natural(), strict=True
    ):
        print(f"{label:<16s} estimate {est: .4f}  se {err:.4f}  truth {true: .4f}")

    # 5. Leave-one-facility-out predictive check (coverage of 95 % intervals).
    print()
    for group, train, test in pc.leave_one_group_out(data):
        fit = pc.fit_mle(train)
        mean, var = pc.predictive_moments(test.H, test.s, fit.params)
        covered = np.abs(test.r - mean) <= 1.96 * np.sqrt(var)
        print(f"held-out {group}: 95% interval coverage {covered.mean():.2f}")


if __name__ == "__main__":
    main()
