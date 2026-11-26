# Code review record

Three independent reviews were run by reviewers who had not written the code. Reviews
1 and 2 examined version 0.2.0: one the core estimators (`data`, `model`, `fitting`,
`em`, `likelihood`, `identifiability`, `simulate`), the other the research modules
(`multigroup`, `bayes`, `mcmc`, `dipe`, `predictive`, `comparison`). Review 3 verified
the 0.3.0 fixes and attacked the new estimation engine with adversarial inputs. All
three read the code, reproduced issues with scripts, compared with independent
implementations or exact results, and ran mutation tests. This file lists every finding
and what was done.

Severity: **blocker** (wrong result reported as correct), **major**, **minor**, **nit**.

## Review 1: core estimators

| # | severity | finding | fix in 0.3.0 | test |
|---|---|---|---|---|
| 1 | blocker | `converged=True` at a point that is not a maximum when a variance starts near zero (repro A: start `1e-12`, reported log-likelihood -191.73 vs maximum -20.45) or when parameter units differ widely (repro B: one column of `H` multiplied by `1e4`). EM steps are proportional to the variance, the log-std gradient vanishes near zero, and the stopping rule only looked at step sizes. | New estimation engine (`_engine.py`): fits on standardised data; convergence certified by the Rao score statistic and the KKT conditions; variances near zero with an ascent direction are reset (at most twice); safeguarded Fisher-scoring steps. | `test_tiny_starting_variance_is_reset`, `test_estimates_are_equivariant_under_change_of_units`, `test_matches_independent_reference_optimiser` |
| 2 | blocker | `fit_mle` raised in about 0.2 % of random problems (BFGS stepped to huge log-std, overflow, NaN). | L-BFGS-B with bounds on the log standard deviations in standardised units; non-finite objective values are rejected. | `test_direct_mle_does_not_overflow` (the reviewer's seeds 20855 and 70091), `test_objective_is_finite_at_the_bounds` |
| 3 | major | Unit dependence of diagnostics: standard errors, identifiability ranks/conditions and PSD/symmetry tolerances had absolute floors; `predictive_moments` accepted negative `s`. | Jacobi-scaled inverse for standard errors; columns scaled to unit norm before SVD; scale-invariant PSD check (correlation matrix), relative symmetry check; negative or non-finite `s` rejected. | `test_standard_errors_do_not_depend_on_units`, `test_report_does_not_depend_on_units`, `test_psd_check_does_not_depend_on_units`, `test_predictive_moments_rejects_invalid_noise` |
| 4 | major | Non-identifiable parameters were silent (zero column returned its start value flagged "boundary"; collinear columns gave arbitrary splits). | Per-parameter identifiability (null space of the scaled designs) run inside every fit; `IdentifiabilityWarning`; report stored in `FitResult.identifiability`; no boundary flag for non-identifiable parameters or null directions of `H`. | `test_zero_sensitivity_column_is_not_reported_as_boundary`, `test_collinear_columns_warn_and_still_converge`, `test_full_structure_unidentified_direction_is_not_boundary` |
| 5 | major | Missing `test_id`/`group` values became the label `"nan"`. | `None`, NaN and pandas `NA`/`NaT` rejected with their positions. | `test_missing_group_label_is_rejected`, `test_missing_label_in_csv_is_rejected` |
| 6 | minor | Local maxima in about 4 % of small problems, single start. | `n_starts` and `rng` on every estimator, default 10 starts from a fixed seed; `start_logliks` and a message when starts disagree. | `test_multistart_finds_the_better_maximum`, `test_random_starts_are_reproducible` |
| 7 | minor | Stopping rule did not bound the error; full ECME rarely converged at small `n`. | Certification replaces the stopping rule (`score_tol = 1e-8`, about `1e-4` standard errors). | all estimation tests check `converged` |
| 8 | minor | Starting-value floor was not a floor when `n <= d`. | Start floor in standardised units (0.1). | `test_default_initial_params_is_equivariant`, `test_fewer_experiments_than_parameters` |
| 9 | minor | `s = 1e-200` gave NaN, `s = 1e200` or `H = 1e160` gave `-inf`. | Data validation rejects values whose squares overflow or underflow. | `test_values_out_of_floating_point_range` |
| 10 | minor | Identifiability condition number finite when `n < d`. | `inf` whenever the rank is below the number of columns. | `test_condition_is_infinite_when_rank_deficient` |
| 11 | nit | `ruff format --check` failed; tool versions unpinned; `make_design` docstring wrong about row norms; `FitResult` lacked names / `alpha_star`, trace writable. | Formatted; ruff 0.16.9 and mypy 2.3.1 pinned; docstring corrected; `FitResult.param_names`, `alpha_star` (defaults of `summary()` and `mu()`), read-only arrays. | `test_alpha_star_shifts_mu_only`, `test_loglik_is_monotone` |

## Review 2: research modules

| # | severity | finding | fix in 0.3.0 | test |
|---|---|---|---|---|
| 1 | major | `fit_multigroup` returned arbitrary, "converged" variances for a group with one experiment or no sensitivity to a parameter; ECME called the latter a boundary value; the Wald tests then failed as a whole. | Multi-group runs on the same engine; identifiability per (group, parameter) with warning and `MultiGroupFit.identifiable`; Wald and NEC are NaN only for the affected entries; pseudo-inverse variances for identifiable entries. | `test_group_with_one_experiment_is_flagged`, `test_zero_sensitivity_within_a_group_is_flagged_not_boundary` |
| 2 | major | Multimodal likelihood with small groups (7 % of 60 cases ended below the best maximum), one start by default; direct MLE disagreed with ECME at `q = 25`. | Default 10 starts, report of disagreeing starts, certification shared with ECME. | `test_multistart_reports_disagreement_and_keeps_the_best`, `test_many_small_groups_run_without_numerical_warnings` |
| 3 | major | Leave-one-group-out scored folds whose training data could not identify the parameters, without warning. | `identifiability.predictable_rows`; `GroupScores.predictable`; `IdentifiabilityWarning` for extrapolating folds (LOGO and random splits). | `test_predictive.py` (extrapolation tests) |
| 4 | major | DIPE ranges too narrow at small `n` (linear interpolation: a "95 %" range bounded 60 % of the values at `n = 5`). | Default `quantile_method="inverted_cdf"` (DIPE's step pseudo-CDF): at least `level` of the values bounded for every `n`. | `test_range_bounds_at_least_level_of_the_matching_values` |
| 5 | major | Default sensitivity threshold `1e-8` excluded nothing; one weakly sensitive experiment moved a bound from 0.41 to 90. | Default `min_rel_sensitivity = 0.05`; `DipeResult.n_excluded` and `drivers` (experiments setting each bound). | `test_weakly_sensitive_experiment_does_not_set_the_range` |
| 6 | major | Bayesian priors depended on the units of the parameters. | Unit-free defaults: the paper's `epsilon` prior in standardised units for Gibbs (`NIGPrior.unit_free`, with per-parameter chain starts), autoscaled scales for NUTS (`nuts_prior_scales`); units documented; prior printed by `summary()`. | `test_default_gibbs_prior_is_unit_free` (exact equivariance of the draws), `test_nuts_default_priors_are_unit_free` |
| 7 | minor | DIPE docstring contradictory for mixed-sign sensitivities. | Orientation choice documented as a deliberate, monotone version of DIPE. | `test_sign_of_sensitivity_does_not_matter` |
| 8 | minor | Wald tests liberal, no multiplicity control. | Holm-adjusted p-values, joint `chi2(q - 1)` test per parameter, boundary flag per test; liberal behaviour documented. Likelihood-ratio / bootstrap tests remain to do. | `test_holm_adjustment`, `test_joint_test_with_two_groups_equals_pairwise_test`, `test_wald_variances_match_observed_information` |
| 9 | minor | `summary()` warned only for R-hat > 1.01 or divergences (missed ESS 101 with R-hat 1.0085, and NaN R-hat); no tail ESS. | `ess_tail`; `PosteriorSamples.problems()` (R-hat > 1.01 or undefined, bulk/tail ESS < 100 per chain, divergences); `bayes_predictor` warns. | `test_low_effective_sample_size_is_reported`, `test_bayes_predictor_warns_on_failed_checks` |
| 10 | minor | Direct multi-group MLE leaked overflow warnings with random starts. | Bounded L-BFGS-B, `errstate` in the objective. | `test_many_small_groups_run_without_numerical_warnings` |
| 11 | minor | Boundary results differed between methods (NEC `inf` vs `5.7e6`). | Both methods report exact zeros. | `test_boundary_variances_are_exact_zero_for_both_methods` |
| 12 | nit | Bulk ESS differed from ArviZ by up to 1.3 %; `sample_nuts(full)` with `d = 1` raised `IndexError`; no friendly PyMC import error in `sample_nuts`; `NIGPrior` of wrong length raised `ValueError`; `max_draws < 2` failed later; README silent on NaN log scores; outdated iteration-count docstring. | Stan/ArviZ estimator ported exactly (agreement to `1e-10`); explicit `CirceDataError`s; shared import helper; README and docstrings updated. | `test_matches_arviz`, `test_nuts_argument_validation`, `test_prior_validation`, `test_posterior_predictive` |

Test adequacy (review 2 mutation testing): the seven surviving mutations are now caught
by an exact grid-posterior test of the Gibbs sampler with measurement noise, exact
agreement with ArviZ for R-hat / ESS (rank offset, split, Geyer monotone step), a
split-R-hat trend test, and an independent observed-information check of the Wald
variances. (The multi-group KKT-release mutation no longer applies: release is part of
the shared engine, tested in review 3.)

## Found while fixing

* **Full covariance, singular `C`:** first-order optimality on the cone of positive
  semi-definite matrices also requires the gradient block between the null space and
  the range of `C` to vanish. Without that condition the reset logic could wait forever
  on a non-optimal face. Added to the certificate and to the reset candidates
  (`test_full_structure_kkt_violation_gives_a_reset_direction`).
* **Boundary step and basins of attraction:** setting variances to zero from the first
  iterations sent EM/ECME to a boundary local maximum much more often than direct
  maximisation. Only variances that the iterations have already brought near zero are
  now candidates.
* **Classical EM at a zero variance:** the EM mean update is degenerate there; the mean
  is updated by generalised least squares along zero-variance directions
  (`test_em_updates_mean_along_zero_variance_directions`).

## Stress tests (outside the suite)

Scripts in `scripts/`; results for 0.3.0:

* 302 random small diagonal problems (6 to 19 experiments, 2 to 4 parameters, about
  30 % zero variances, plus the two crash seeds), each fitted by ECME, EM and direct MLE
  with defaults, single-start variants and 20 starts, and refitted after multiplying the
  columns of `H` by random factors in `[1e-3, 1e3]`:
  * every fit certified (`converged=True`);
  * no equivariance violation (log-likelihood within `1e-6`, variances within `1e-4`
    relative);
  * best maximum missed with default settings: direct MLE 0 / 302, ECME 1 / 302, EM
    1 / 302; with a single start: about 5 % for each method.
* 200 random small full-covariance problems (8 to 29 experiments, 2 or 3 parameters,
  singular true `C` in about 40 % of them) against an independent reference (BFGS on a
  Cholesky parameterisation, 30 starts), `scripts/stress_full.py`:
  * every fit certified;
  * below the reference with 10 starts: direct MLE 2 / 200, ECME 7 / 200 (largest gap
    0.56); with 20 starts: direct MLE 1 / 200, ECME 4 / 200. The full-covariance
    likelihood is strongly multimodal at these sample sizes and ECME's basins of
    attraction of some maxima are small: for the full structure use `fit_mle`, more
    starts, and compare estimators.
  * after the review-3 fixes the numbers are unchanged and ECME is about five times
    faster (47 s instead of 225 s for the 200 problems).
* Review 3's own scripts after the fixes: diagonal stress (30 seeds, near-collinear
  `H`, `n <= d`, units `1e±8`, duplicated rows) and full stress (60 seeds, `d` up to 5,
  rotated null spaces, column scales `1e±3`): every certified fit passes the reviewer's
  independent KKT check (on the PSD cone for the full structure), none is below the
  reviewer's optimiser, none takes more than 3 s; equivariance on 40 problems: no
  violation; 12 random multi-group problems (up to 30 groups): all certified, ECME and
  direct MLE agree, at most 3.6 s. From a deliberately poor single start (one variance
  `1e-12`), 16 certified fits end at other maxima; for the full structure these were
  checked to be genuine local maxima (independent cone-KKT with a negative null block,
  and 2000 random feasible perturbations all lower the likelihood).

## Review 3: verification of 0.3.0 and adversarial testing of the engine

| # | severity | finding | fix | test |
|---|---|---|---|---|
| 1 | blocker | The certificate ignored weakly identified directions: it inverted the information with a cutoff of `1e-12` on its eigenvalues (scaled-design conditions above about `1e6`), while the identifiability check accepted conditions up to about `1e14`. A collinear pair of columns (`H[:,1] = H[:,0](1 + 1e-6 noise)`) gave `converged=True` with an exact score statistic of `2.4e-2` and a log-likelihood 0.0155 below the maximum. | One numerical rank rule for the whole package (`RANK_RTOL = 1e-10` on singular values of the column-scaled design). Score statistics, Fisher-scoring steps, standard errors and Wald variances are computed from an SVD of the whitened designs (`H / sqrt(v)`, `Dv / (sqrt(2) v)`), never by forming and inverting the information. | `test_weakly_identified_direction_is_certified_or_rejected` (independent QR score), `test_design_statistics_handle_zero_and_weak_columns` |
| 2 | major | EM/ECME ran to `max_iter` (6-60 s) when a variance converged to zero from above the boundary threshold; the scoring step only halved towards feasibility. Same in multi-group (one data set: 59.5 s). | Projected and boundary-truncated scoring candidates (diagonal structure), admissible only when zero satisfies the first-order condition and no frozen variance is zeroed; burn-in of 64 iterations; early stop when the log-likelihood no longer moves. | `test_variance_converging_to_zero_from_above_threshold`, `test_projection_must_satisfy_kkt_at_zero` |
| 3 | major | Full-structure deadlock: the boundary step stopped at the first near-zero eigen-direction with an ascent direction, leaving larger near-zero directions creeping. | Every near-zero direction is tested independently. | `test_full_structure_from_a_nearly_singular_start`, reviewer's full stress (60 seeds) clean |
| 4 | major | `fit_mle(..., "full")` could not certify when the maximum-likelihood `C` is 0 (only relative zero tests); the `converged` flag then depended on units. | Absolute zero floor in standardised units (`ZERO_ABS = 1e-14`) in every zero test; zero eigen-directions reported as exact zeros (rebuilt as `F F^T` so that implied correlations stay in `[-1, 1]`). | `test_full_covariance_whose_maximum_is_zero` |
| 5 | minor | 11 of 16 engine mutations survived the tests. | Targeted tests for each mechanism (see below). | `scripts/mutation_engine.py`: 20 of 20 mutations killed |
| 6 | minor | `REVIEW.md` still had a placeholder for the full-structure stress. | Filled (see "Stress tests"). | - |
| 7 | nit | `tril_indices` recomputed at every call (37 % of full ECME time). | Cached (read-only arrays). | - |
| 8 | nit | With one chain, `rhat` returns split-R-hat where ArviZ returns NaN. | Documented in `pycirce.mcmc`. | - |

### Found while fixing review 3

* **Projection without safeguards caused resets in a loop.** The first projected step
  zeroed variances regardless of the derivative at zero and of the reset budget. On the
  multi-group Wald-test data a variance was zeroed, failed KKT, was reset, and was zeroed
  again until its budget was spent; 6 of 10 starts then ran 100 000 iterations
  (fast suite: 30 s to 114 s). The admissibility check and the burn-in above came from
  this.
* **A curved face again.** Projected and truncated steps also fixed null directions of
  a full `C` whose orientation was not optimised. They are restricted to the diagonal
  structure; full boundaries go only through the boundary step with its low-rank polish.
* **Wrong reset direction for a cross-block violation.** The reset direction was chosen
  among all eigen-directions, so with two or more null directions it could be a
  direction of the range of `C` (which touches every cross entry). It is now chosen
  among null directions only (`test_cross_block_reset_with_two_null_directions`).
* **Classical EM froze the mean along a direction of tiny (not zero) variance.** The
  scoring step now always offers a mean-only candidate (exact GLS at the current
  variances) (`test_full_em_with_a_nearly_singular_start`).
* **Overflow at extreme units.** `H^4` and `v^2` overflowed at response units `1e100`
  (identifiability column norms, Fisher information). Column norms are scaled first and
  the information is formed from whitened designs.
* **The relative zero threshold was too loose** (`1e-12` times the largest eigenvalue):
  it treated a user start with a `1e-12` eigenvalue as already singular. Now `1e-14`
  (round-off level) with the absolute floor.

### Mutation testing after the fixes (`scripts/mutation_engine.py`)

Each mutation is applied to a copy of the package and the fast suite is run against it.

| mutation | result | first failing test |
|---|---|---|
| diagonal KKT check always passes | killed | `test_diagonal_kkt_violation_at_zero_is_detected` |
| cross-block KKT condition removed | killed | `test_full_cross_block_violation_alone_is_detected` |
| null-block KKT condition removed | killed | `test_full_null_block_violation_alone_is_detected` |
| resets disabled | killed | `test_full_structure_kkt_violation_gives_a_reset_direction` |
| low-rank polish replaced by GLS | killed | `test_full_singular_maximum_needs_the_low_rank_polish` |
| boundary step ignores the derivative (diagonal) | killed | `test_variance_converging_to_zero_from_above_threshold` |
| boundary step ignores the derivative (full) | killed | `test_full_polish_keeps_a_tiny_direction_with_an_ascent_direction` |
| rank rule 1e-10 -> 1e-6 | killed | `test_design_statistics_handle_zero_and_weak_columns` |
| tiny-variance reset threshold 0 | killed | `test_diagonal_tiny_variance_with_ascent_is_a_reset_candidate` |
| residual unit forced to 1 | killed | `test_estimates_are_equivariant_under_change_of_units` |
| at_boundary ignores identifiability | killed | `test_unidentified_zero_variance_is_not_a_boundary_estimate` |
| zero test without absolute floor | killed | `test_full_covariance_whose_maximum_is_zero` |
| cross-block reset may pick a range direction | killed | `test_cross_block_reset_with_two_null_directions` |
| no mean-only scoring step | killed | `test_full_em_with_a_nearly_singular_start` |
| no boundary-truncated step | killed | `test_weakly_identified_direction_is_certified_or_rejected` |
| no scoring step | killed | `test_scoring_step_increases_loglik_and_stays_feasible` |
| projection without KKT admissibility | killed | `test_projection_must_satisfy_kkt_at_zero` |
| EM zero-variance GLS removed | killed | `test_em_updates_mean_along_zero_variance_directions` |
| boundary-step threshold disabled | killed | `test_matches_independent_reference_optimiser` |
| multi-start keeps the first start | killed | `test_matches_independent_reference_optimiser` |

20 of 20 mutations killed (review 3 had found 11 of 16 surviving).

## Not addressed (documented limitations)

* Wald homogeneity tests remain asymptotic; likelihood-ratio or parametric bootstrap
  tests are not implemented.
* Priors: unit-free defaults remove the unit dependence, not the prior dependence; with
  few experiments a prior sensitivity analysis is still needed.
* All validation uses simulated data; comparison with URANIE `TCirce` and with the
  authors' implementations of multi-group and Bayesian CIRCE is the next step.
