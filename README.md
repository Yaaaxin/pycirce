# pycirce

CIRCE inverse uncertainty quantification in Python: estimation of the distribution of
closure-relation multipliers from experiment/simulation discrepancies.

| module | content |
|---|---|
| `em`, `likelihood` | classical (pooled) CIRCE: ECME, EM and direct MLE (L-BFGS-B), with certified convergence, exact boundary maxima and multi-start |
| `multigroup` | multi-group CIRCE (Damblin et al., 2023): ECME and direct MLE, identifiability per group, Wald tests (pairwise with Holm, joint), AIC, NEC |
| `bayes` | Bayesian CIRCE: Gibbs sampler of Damblin & Gaillard (2020); NUTS on the marginal model with PyMC, full `C` with an LKJ prior |
| `dipe` | linearised DIPE (IRSN) and `comparison.compare_circe_dipe` |
| `predictive` | coverage, CRPS, log score; leave-one-group-out and random-split validation |
| `identifiability` | rank conditions, conditioning and non-identifiable parameters, from the test matrix alone (unit-free) |
| `mcmc` | rank-normalised R-hat, bulk and tail ESS (identical to ArviZ) |
| `simulate` | data with known truth, designs with exact conditioning or group structure |

Status: **0.3.0, phase-0 research code**. Validated on simulated data only. Three
independent code reviews were run; their findings and the fixes are in `REVIEW.md`.
The full development history (difficulties, experiments, seeds, commands) is in
`docs/development_log.md`, and the experiment scripts are in `scripts/`.

## Prior art

Classical CIRCE is implemented in CEA's open-source platform URANIE (LGPL, C++/ROOT
with Python bindings), class `URANIE::Calibration::TCirce`. The pooled estimators of
this package therefore duplicate existing functionality; their purpose is to be a
light, tested Python layer for the research topics of the internship (identifiability,
Bayesian CIRCE with full covariance, multi-group, DIPE comparison, predictive
validation). **Next validation step: run `TCirce` and `pycirce` on the same simulated
data and compare.** No public code was found for Bayesian CIRCE, multi-group CIRCE or
DIPE; the implementations here follow the papers and must be checked against the
authors' or ASNR's implementations before any operational use. pycirce was written
independently and contains no URANIE code.

## Install

```bash
pip install -e ".[dev]"          # development (tests, linters, pandas)
pip install -e ".[io]"           # runtime + CSV reading
pip install -e ".[io,bayes]"     # + PyMC for sample_nuts
```

Python >= 3.10, NumPy >= 1.24, SciPy >= 1.10; pandas only for table input; PyMC only
for `sample_nuts` / `build_nuts_model`.

## Model and assumptions

For experiment `i = 1..n`, with residual `r_i = z_i - y_i(alpha*)` (measurement minus
code output at the expansion point):

```
r_i = h_i^T a_i + eps_i,   a_i ~ N(b, C),   eps_i ~ N(0, s_i^2)
=>  r_i ~ N(h_i^T b,  h_i^T C h_i + s_i^2)
```

* `a_i = X_i - alpha*`: deviation of the (log-)multiplier of experiment `i`;
  `mu = b + alpha*` is the mean of the (log-)multiplier.
* `h_i`: sensitivities of the code output (finite differences, computed upstream).
* Linearisation around `alpha*` is assumed valid. If `b` is far from 0, re-linearise
  at a new `alpha*` (iterative CIRCE) - not automated here.
* `s_i` are **known one-sigma** measurement standard deviations. An error in `s_i`
  is absorbed into `C`.
* Experiments are independent. Several correlated measurements from one test violate
  this assumption.
* Gaussian vs log-Gaussian multiplier is decided upstream when computing `h_i`.
* `C` is diagonal (classical CIRCE, `"diagonal"`) or a full covariance (`"full"`).

## Input table

| column      | required | meaning                                                  |
|-------------|----------|----------------------------------------------------------|
| `test_id`   | yes      | unique identifier (read as text: `"001"` stays `"001"`) |
| `group`     | no       | facility / test series, for leave-one-group-out          |
| `z`         | yes      | measured value                                           |
| `y_nominal` | yes      | code output at `alpha*`                                  |
| `h_<name>`  | >= 1     | sensitivity to parameter `<name>`                        |
| `s`         | yes      | measurement standard deviation, one sigma, > 0           |

Validation rejects missing columns, NaN/inf, missing ids or group labels, non-positive
`s`, duplicated ids, inconsistent shapes and values whose squares overflow or underflow
(change units then) with an explicit `CirceDataError`. Extra columns are ignored.

## Quick start

```python
import pycirce as pc

data = pc.CirceData.read_csv("tests.csv")
print(pc.check_identifiability(data, "diagonal").summary())

fit = pc.fit_mle(data)  # direct maximisation, 10 starts by default
ref = pc.fit_em(data)  # ECME (default) or algorithm="em"
print(fit.summary())
assert fit.converged  # certified maximum, see below
se = pc.standard_errors(data, fit.params)  # Wald standard errors
```

See `examples/quickstart.py` for simulation, the three estimators, standard errors
and a leave-one-facility-out predictive check.

## Choosing an estimator

| function | algorithm | use |
|---|---|---|
| `fit_mle` | L-BFGS-B with analytic gradient on log-std / Cholesky with log-diagonal, bounded | primary estimator |
| `fit_em(algorithm="ecme")` (default) | ECME: EM step for `C`, exact GLS step for `b` | EM-type reference |
| `fit_em(algorithm="em")` | classical EM | comparison with CEA |

All three maximise the same likelihood with the same engine (`pycirce._engine`):

* **Units do not matter.** Fits run on standardised data (residuals in units of the
  geometric mean of `s`, each sensitivity column scaled so that `h_ik / s_i` has unit
  root-mean-square). Starting values, bounds and thresholds are therefore unit-free and
  estimates are equivariant: changing the unit of a parameter by a factor `c` divides
  its `b` by `c` and its variance by `c^2`, nothing else (tested for factors 1e-3 to
  1e4).
* **Convergence is certified.** `converged=True` means the Rao score statistic over the
  free parameters is below `score_tol` (default `1e-8`, about `1e-4` standard errors
  from the stationary point) and the first-order (KKT) condition holds for every
  variance at zero; for the full structure, the gradient block on the null space of
  `C` is negative semi-definite and its cross block vanishes. Small steps are never
  taken as convergence. `FitResult.score_statistic` reports the value. The statistic is
  computed from an SVD of the whitened design, with the same numerical rank rule as the
  identifiability check (singular values below `1e-10` times the largest, after
  scaling the columns): every direction that counts as identified is checked.
* **Boundary maxima are exact.** With few experiments the maximum-likelihood variance is
  often exactly 0, which EM-type methods approach only sublinearly and log
  parameterisations cannot reach. A variance that the iterations bring near zero is set
  to exactly 0 when the derivative at zero is `<= 0` and the likelihood does not
  decrease, then the fit continues on the reduced problem. `FitResult.at_boundary`
  flags these variances (for the full structure: a singular `C`).
* **Resets.** A variance at or near zero whose KKT condition fails once the rest of the
  problem is nearly stationary is reset to the starting value (at most twice). This
  also recovers from starts with tiny variances, where EM steps are too small to move.
* **Acceleration.** EM/ECME iterations are interleaved with safeguarded Fisher-scoring
  steps (accepted only if feasible and increasing): halved steps, a mean-only step
  (exact GLS), and for the diagonal structure steps projected on, or truncated at, the
  boundary when zero satisfies the first-order condition there. This removes the very
  slow tails of EM near the boundary and along weakly identified directions.
* **Local maxima.** With few experiments the likelihood is often multimodal. Every
  estimator uses 10 starts by default (the deterministic start plus random
  perturbations from a fixed seed; `n_starts`, `rng`), returns the best certified fit,
  and reports in `message` how many starts ended lower. On 302 random small diagonal
  problems (6 to 19 experiments, 2 to 4 parameters, 30 % zero variances) a single
  start missed the best maximum in about 5 % of the cases; with the default, direct MLE
  missed none and ECME/EM one. The full-covariance likelihood is more multimodal: on
  200 random small problems, with the default 10 starts direct MLE ended below an
  independent reference in 2 cases and ECME in 7 (1 and 4 with 20 starts). **For the
  full structure, prefer `fit_mle`, use more starts when `n` is small, and compare
  estimators.**
* **Non-identifiable parameters** (no experiment sensitive to a parameter, collinear
  sensitivities, fewer experiments than parameters) produce an
  `IdentifiabilityWarning`, are listed in `FitResult.identifiability.unidentified`,
  are never flagged as boundary estimates, and their values are arbitrary. The three
  estimators agree on the identified combinations only.

Wald standard errors are asymptotic and unreliable near the boundary and for small
`n`; profile-likelihood and bootstrap intervals are planned.

## Identifiability

With known `s_i`, the data distribution depends only on `h_i^T b` and
`h_i^T C h_i`, both linear in the parameters. For parameters in the interior:

* `b` identifiable iff `rank(H) = d`;
* diagonal `C` identifiable iff `rank([h_ik^2]) = d`;
* full `C` identifiable iff `rank([h_ij h_ik], j >= k) = d(d+1)/2`.

`check_identifiability(H)` checks these on a sensitivity matrix alone (no
measurement needed), reports condition numbers (practical identifiability) and lists
the parameters that are not identifiable individually. Columns are scaled to unit norm
first, so ranks and conditions do not depend on units. The fitting functions run the
same check. `identifiability.predictable_rows(H_train, H_test)` tells whether a
training set identifies the predictions for new experiments.

## Validation evidence (test suite)

* EM, ECME and direct MLE agree within `1e-3` standard errors and `1e-7` in
  log-likelihood (`d = 1, 2, 3`, diagonal and full), and reach at least the maximum of
  an independent multi-start L-BFGS-B written in the tests; an independent KKT check
  (package `score` and `fisher_information`) holds at every certified fit.
* Review repros: a `1e-12` starting variance and a `1e4` column-scale ratio no longer
  give a false convergence; the two random problems on which BFGS used to overflow are
  fitted; estimates are equivariant under changes of units of parameters and response.
* Boundaries: exact zero variances for all three methods, singular full `C`, mixed
  interior/boundary problems against the independent optimiser, resets of tiny or
  violated directions (diagonal and full).
* Identifiability: zero sensitivity columns, collinear columns, `n < d`, unidentified
  directions of a full `C`, all with warnings and without false boundary flags.
* EM/ECME log-likelihood is non-decreasing at every iteration; at `n = 4000` every
  estimate lies within 4 standard errors of the truth.
* Analytic score, Fisher information and the engine's gradient match finite
  differences / the expected Hessian; the log-likelihood matches `scipy.stats.norm`.
* Multi-group: ECME and direct MLE reach the maximum of an independent bounded
  multi-start optimiser and agree within `1e-3` standard errors; identical groups reduce
  to pooled CIRCE; Fisher blocks equal the pooled formula per group; Wald variances and
  NEC agree with the inverse numerical Hessian of an independent log-likelihood; the
  joint test with two groups equals the pairwise test; Holm adjustment; one-experiment
  groups and zero sensitivities within a group are flagged with NaN tests; 25 small
  groups run without numerical warnings.
* Bayesian: Gibbs matches the closed-form posterior when the latent variables are
  observed, and an exact grid posterior with measurement noise and mixed-sign
  sensitivities; the default Gibbs prior gives draws exactly equivariant under a change
  of units; NUTS posteriors are close to the MLE at large `n`; the PyMC log-likelihood
  equals `log_likelihood` for the diagonal and the full structure.
* MCMC diagnostics: R-hat, bulk and tail ESS identical to ArviZ 1.3 (to `1e-10`) on
  independent, autocorrelated, odd-length, shifted and Cauchy chains; split R-hat
  detects trends within chains; low ESS is reported even when R-hat passes.
* DIPE: step quantiles bound at least `level` of the matching values for every `n`;
  insensitive experiments are excluded and the experiments setting each bound are
  reported; sign invariance; agreement with CIRCE when DIPE's assumptions hold.
* Predictive: Gaussian CRPS equals numerical integration; sample CRPS equals the
  pairwise definition; folds that extrapolate are flagged.

Stress tests outside the suite (`REVIEW.md`, `scripts/`): 302 random small diagonal
problems and 200 random small full-covariance problems, every fit certified, compared
with independent optimisers; plus the third reviewer's adversarial scripts.
Mutation testing of the estimation engine (`scripts/mutation_engine.py`): each of 20
mechanisms (KKT checks, resets, low-rank polish, rank rule, zero thresholds, scoring
candidates, ...) is disabled in turn, and the suite fails every time.

PyMC tests are marked `slow` (`pytest -m "not slow"` skips them). `pytest` runs with
`filterwarnings = error`: any unexpected warning fails the suite. Coverage target 95 %
(branch coverage enabled).

## Multi-group CIRCE

`fit_multigroup(data)` (groups required): common mean, one diagonal covariance per
group, ECME of the paper or `method="direct-mle"`, with the same engine as the pooled
estimators (certification, exact zeros, 10 starts by default). Identifiability is
checked per (group, parameter): a group with fewer experiments than parameters, or with
no experiment sensitive to a parameter, gets an `IdentifiabilityWarning`,
`MultiGroupFit.identifiable` marks the affected variances, and the Wald tests and NEC
values involving them are NaN (the others are still computed).

`compare_pooled_multigroup` reports AIC of both models, the paper's Wald tests per
parameter and pair of groups with Holm-adjusted p-values (`p_holm`), and a joint
`chi2(q - 1)` Wald test per parameter (`wald_joint_tests`). The Wald tests are
asymptotic: the second review measured rejection rates of 7 to 10 % at a nominal 5 %
with 30 to 100 experiments per group, and they are not valid near zero variances
(flagged in each test). `nec_indicator` gives `sqrt(Var b_k) / sigma_gk` per group
(smaller = better identified).

## Bayesian CIRCE

* `sample_gibbs` (diagonal `C`): blocked Gibbs sampler with conjugate
  normal-inverse-gamma priors, as in Damblin & Gaillard. Data-augmentation Gibbs mixes
  very slowly when the noise dominates or a variance is close to zero (the chain sticks
  near zero); `summary()` then rejects the draws (see `examples/research_workflow.py`).
  Prefer `sample_nuts` in that case.
* `sample_nuts` (diagonal or full `C`, PyMC): marginal model (no latent variables, no
  funnel), `b ~ N`, standard deviations `HalfNormal`, correlation `LKJ(eta)`. Reports
  divergences. `build_nuts_model` returns the PyMC model for prior predictive checks.
* **Units of the priors.** Priors act on `b` and `C`; a prior that is diffuse in one
  unit system can dominate in another (the second review saw the posterior median of
  `b` move from 0.106 to 0.026 when a parameter was expressed in percent). Explicit
  hyperparameters are in the units of the data; the defaults are unit-free: the
  paper's `epsilon = 0.01` prior in standardised units for Gibbs
  (`NIGPrior.unit_free`), and wide autoscaled normal / half-normal scales for NUTS
  (`nuts_prior_scales`). `summary()` prints the prior that was used. With few
  experiments, compare posteriors under several priors.
* `PosteriorSamples.problems()` lists failed checks (R-hat above 1.01 or undefined,
  bulk or tail ESS below 100 per chain, divergences); `summary()` prints them as a
  warning line, and `bayes_predictor` issues a `ConvergenceWarning`. Passing the checks
  is necessary, not sufficient. `predictive_samples` gives the posterior predictive of
  new experiments. The non-linear (GP emulator) extension of Damblin & Gaillard is not
  implemented.

## DIPE and comparison with CIRCE

`fit_dipe` implements DIPE for one scalar quantity per experiment under linearisation:
the range of parameter `k` is read from the empirical CDF of `r_i / h_ik` (the value
that reproduces each experiment), which is what averaging the per-experiment
pseudo-CDFs gives. Implementation choices, all documented in the module:

* step quantiles (`quantile_method="inverted_cdf"`), as in DIPE: a 95 % range bounds at
  least 95 % of the matching values (for `n <= 40` it is `[min, max]`); interpolated
  quantiles bounded only 60 % at `n = 5`;
* experiments with `|h_ik|` below 5 % of the largest sensitivity are excluded
  (`min_rel_sensitivity`): a barely sensitive experiment otherwise sets the range on its
  own; `DipeResult.drivers` names the experiments that set each bound and `n_excluded`
  counts the exclusions;
* with sensitivities of mixed signs, every experiment's step is oriented the same way
  (literal DIPE is not monotone there).

DIPE ignores measurement noise and lets each parameter explain the whole discrepancy.
`compare_circe_dipe` puts the parameter intervals side by side and, with groups, scores
CIRCE (Gaussian), DIPE envelope (box propagation) and DIPE uniform propagation by
leave-one-group-out. The width difference between the methods depends on these
choices; report them with any comparison.

## Predictive validation

`leave_one_group_out_evaluation(data, predictor)` holds out each facility/series in
turn; `random_split_evaluation` is the (optimistic) reference that ignores groups.
Predictors: `gaussian_predictor(fit_mle)`, `dipe_predictor(...)`,
`bayes_predictor(sampler, rng=...)`. Scores: coverage and width of the central
interval, CRPS (closed form for Gaussians, exact for samples), log score (Gaussian
predictives only; NaN for sample and interval predictives).

A fold whose training groups do not identify the predictions for some held-out
experiments (for example a parameter to which only the held-out group is sensitive) is
an extrapolation: `GroupScores.predictable` gives the fraction of predictable held-out
experiments and an `IdentifiabilityWarning` is issued.

## Not implemented yet

Profile-likelihood and bootstrap intervals, likelihood-ratio or bootstrap homogeneity
tests, iterative / non-linear CIRCE, GP emulators, copulas, model-discrepancy term.

## Development

```bash
ruff format --check . && ruff check .   # ruff 0.16.9 (pinned)
mypy                      # strict, mypy 2.3.1 (pinned)
pytest --cov              # coverage report, fails under 95 %
pytest -m "not slow"      # skip PyMC tests
```

Notation follows the internship plan: `X_i ~ N(mu, C)` with `X_i` the log-multiplier
of experiment `i`; here `a_i = X_i - alpha*` and `b = mu - alpha*`.
