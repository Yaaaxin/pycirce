"""Research workflow on simulated grouped data: multi-group, DIPE, Bayesian, validation.

Run with:  python examples/research_workflow.py
(PyMC is optional; the NUTS part is skipped when it is not installed.)
"""

from __future__ import annotations

import importlib.util

import numpy as np

import pycirce as pc


def main() -> None:
    rng = np.random.default_rng(42)
    H, groups = pc.make_grouped_design(4, 20, 2, rng=rng, within_sd=0.3)
    truth = pc.CirceParams.from_arrays([0.10, -0.20], [0.30**2, 0.20**2])
    data = pc.simulate(
        H,
        np.full(H.shape[0], 0.10),
        truth,
        rng=rng,
        groups=groups,
        param_names=["htc", "friction"],
    )

    print("== identifiability (full covariance)")
    print(pc.check_identifiability(data, "full").summary(), "\n")

    print("== pooled vs multi-group CIRCE")
    print(pc.compare_pooled_multigroup(data, method="direct-mle").summary(), "\n")

    print("== CIRCE vs DIPE")
    print(pc.compare_circe_dipe(data, rng=1).summary(), "\n")

    print("== Bayesian CIRCE, Gibbs (Damblin & Gaillard)")
    post = pc.sample_gibbs(data, chains=4, draws=3000, warmup=1000, rng=2)
    print(post.summary())
    # With a variance close to zero, data-augmentation Gibbs mixes very slowly (the chain
    # sticks near zero) and summary() reports it. Do not use such draws: run the NUTS
    # sampler on the marginal model below, or far longer Gibbs chains.
    if post.problems():
        print("  -> Gibbs draws rejected by the checks; see the NUTS run below\n")

    print("== leave-one-facility-out vs random splits (CIRCE, MLE)")
    predictor = pc.gaussian_predictor(pc.fit_mle)
    _, logo = pc.leave_one_group_out_evaluation(data, predictor)
    _, rand = pc.random_split_evaluation(data, predictor, n_splits=20, test_fraction=0.25, rng=3)
    for name, sc in (("leave-one-group-out", logo), ("random splits", rand)):
        print(f"  {name:<20s} coverage {sc.coverage:.3f}  CRPS {sc.crps:.4f}")

    if importlib.util.find_spec("pymc") is not None:
        print("\n== Bayesian CIRCE, NUTS with full covariance (LKJ)")
        # A variance close to zero makes the posterior hard to explore: adapt longer and
        # use a higher acceptance target, then check that summary() reports no problem.
        nuts = pc.sample_nuts(
            data,
            "full",
            chains=4,
            draws=2000,
            tune=3000,
            target_accept=0.99,
            random_seed=4,
            cores=1,
        )
        print(nuts.summary())


if __name__ == "__main__":
    main()
