"""Bayesian linear CIRCE.

Two samplers are provided.

:func:`sample_gibbs` (diagonal ``C``)
    Blocked Gibbs sampler of Damblin & Gaillard (2020, Sect. 3), with a conjugate
    normal-inverse-gamma prior per parameter::

        sigma2_k ~ InvGamma(shape_k, rate_k),   b_k | sigma2_k ~ N(mean_k, sigma2_k / precision_k).

    It alternates (i) the missing ``a_i`` given ``(b, C)`` and (ii) ``(b_k, sigma2_k)``
    given the ``a_i``, both in closed form. The latent draw uses exact Gaussian
    conditioning (draw from the prior, then correct with the residual), so no matrix
    is factorised per experiment.

:func:`sample_nuts` (diagonal or full ``C``; requires PyMC)
    No-U-turn sampler on the *marginal* model ``r_i ~ N(h_i^T b, h_i^T C h_i + s_i^2)``
    (the ``a_i`` are integrated out, which removes the funnel geometry of the latent
    model). Priors: ``b_k ~ N(b_mean, b_sd_k^2)``; standard deviations
    ``HalfNormal(sd_scale_k)``; for the full structure the correlation matrix is
    ``LKJ(eta)`` through ``pymc.LKJCholeskyCov``.

Units of the priors
-------------------
Priors act on ``b`` and ``C``, i.e. in the units of ``a = X - alpha*`` (or of its
logarithm), and a prior that is "diffuse" in one unit system can dominate the data in
another (expressing a parameter in percent instead of as a fraction multiplies its
variance by 1e4). Explicit hyperparameters are always taken in the units of the data.
The defaults are unit-free instead:

* Gibbs: the paper's ``epsilon = 0.01`` prior (``precision = shape = 0.01``) with
  ``rate_k = 0.01 / sigma_k^2``, where ``sigma_k = sqrt(mean_i (h_ik / s_i)^2)``. This is
  the paper's prior in standardised units (a parameter variance of 1 contributes as
  much variance as the measurement noise), so results do not depend on units.
* NUTS: ``b_sd_k = sd_scale_k = 10 * max(1, R) / sigma_k`` with
  ``R = sqrt(mean_i (r_i / s_i)^2)``, the root-mean-square discrepancy in noise units
  (the "autoscale" convention of rstanarm, made deliberately wide). These defaults
  depend weakly on the data through ``R``.

``InvGamma(eps, eps)`` priors are informative for variances near zero (Gelman, 2006),
and with few experiments any prior matters: compare posteriors under several priors
(the summary prints the prior that was used).

Both samplers return :class:`PosteriorSamples` with rank-normalised R-hat, bulk and
tail ESS (:mod:`pycirce.mcmc`) for every natural parameter, and a posterior predictive
for new experiments. :meth:`PosteriorSamples.problems` lists failed checks
(R-hat > 1.01 or undefined, ESS below 100 per chain, divergences).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from pycirce import _engine
from pycirce._linalg import FloatArray, tril_indices
from pycirce.data import CirceData
from pycirce.exceptions import CirceDataError, ConvergenceWarning
from pycirce.fitting import default_initial_params
from pycirce.mcmc import ess_bulk, ess_tail, rhat
from pycirce.model import CovarianceStructure, as_structure, natural_parameter_labels
from pycirce.predictive import PredictiveDistribution, Predictor, SamplePredictive
from pycirce.simulate import as_generator

__all__ = [
    "NIGPrior",
    "PosteriorSamples",
    "bayes_predictor",
    "build_nuts_model",
    "nuts_prior_scales",
    "sample_gibbs",
    "sample_nuts",
]


@dataclass(frozen=True)
class NIGPrior:
    """Normal-inverse-gamma prior in the units of the data (see module docstring).

    Each field is a scalar applied to every parameter or a sequence of length ``d``.
    """

    mean: float | tuple[float, ...] = 0.0
    precision: float | tuple[float, ...] = 0.01
    shape: float | tuple[float, ...] = 0.01
    rate: float | tuple[float, ...] = 0.01

    @classmethod
    def unit_free(cls, data: CirceData, epsilon: float = 0.01) -> NIGPrior:
        """Return the paper's ``epsilon`` prior in standardised units, in data units."""
        if epsilon <= 0.0:
            raise CirceDataError("epsilon must be > 0")
        col = _engine.Scaling.from_data(data.H, data.s).col
        return cls(
            mean=0.0,
            precision=epsilon,
            shape=epsilon,
            rate=tuple(float(x) for x in epsilon / col**2),
        )

    def arrays(self, d: int) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """Hyperparameters broadcast to length ``d`` and validated."""
        out = []
        for name in ("mean", "precision", "shape", "rate"):
            raw = np.asarray(getattr(self, name), dtype=np.float64)
            if raw.ndim > 1 or (raw.ndim == 1 and raw.size != d):
                raise CirceDataError(f"prior {name}: expected a scalar or {d} values")
            arr = np.broadcast_to(raw, (d,))
            if not np.all(np.isfinite(arr)):
                raise CirceDataError(f"prior {name} must be finite")
            if name != "mean" and np.any(arr <= 0.0):
                raise CirceDataError(f"prior {name} must be > 0")
            out.append(arr.copy())
        return out[0], out[1], out[2], out[3]

    def describe(self, names: tuple[str, ...]) -> str:
        """One line per parameter."""
        mu, a, g, psi = self.arrays(len(names))
        return "\n".join(
            f"    {n}: sigma2 ~ InvGamma({g[k]:.3g}, {psi[k]:.3g}), "
            f"b | sigma2 ~ N({mu[k]:.3g}, sigma2 / {a[k]:.3g})"
            for k, n in enumerate(names)
        )


@dataclass(frozen=True, eq=False)
class PosteriorSamples:
    """Posterior draws of ``(b, C)``.

    Attributes
    ----------
    b : ndarray of shape (chains, draws, d)
    C : ndarray of shape (chains, draws, d, d)
    structure : CovarianceStructure
    method : str
        ``"gibbs"`` or ``"nuts"``.
    param_names : tuple of str
    n_divergences : int
        NUTS divergent transitions (0 for Gibbs). Any divergence must be investigated.
    prior : str
        Description of the prior that was used (printed by :meth:`summary`).
    """

    b: FloatArray
    C: FloatArray
    structure: CovarianceStructure
    method: str
    param_names: tuple[str, ...]
    n_divergences: int
    prior: str = ""

    @property
    def labels(self) -> tuple[str, ...]:
        """Labels of the natural parameters."""
        return natural_parameter_labels(self.param_names, self.structure)

    def natural(self) -> FloatArray:
        """Draws of the natural parameter vector, shape ``(chains, draws, p)``."""
        d = self.b.shape[-1]
        if self.structure is CovarianceStructure.DIAGONAL:
            c = np.diagonal(self.C, axis1=-2, axis2=-1)
        else:
            rows, cols = tril_indices(d)
            c = self.C[..., rows, cols]
        return np.concatenate([self.b, c], axis=-1)

    def diagnostics(self) -> tuple[FloatArray, FloatArray, FloatArray]:
        """R-hat, bulk ESS and tail ESS of each natural parameter."""
        nat = self.natural()
        cols = [nat[..., j] for j in range(nat.shape[-1])]
        return (
            np.array([rhat(c) for c in cols]),
            np.array([ess_bulk(c) for c in cols]),
            np.array([ess_tail(c) for c in cols]),
        )

    def problems(self) -> list[str]:
        """Failed convergence checks; an empty list means the checks passed.

        Checks (Vehtari et al., 2021): R-hat <= 1.01 and defined, bulk and tail ESS at
        least 100 per chain, no divergent transition. Passing them is necessary, not
        sufficient, for reliable draws. Parameters with constant draws (for example a
        variance fixed at zero) are skipped.
        """
        r, eb, et = self.diagnostics()
        chains = self.b.shape[0]
        constant = np.array([np.ptp(c) == 0.0 for c in np.moveaxis(self.natural(), -1, 0)])
        out = []
        labels = np.array(self.labels)
        bad_r = ~constant & ~(r <= 1.01)
        if bad_r.any():
            out.append(f"R-hat > 1.01 or undefined: {', '.join(labels[bad_r])}")
        low = ~constant & ~((eb >= 100 * chains) & (et >= 100 * chains))
        if low.any():
            out.append(f"bulk or tail ESS < {100 * chains}: {', '.join(labels[low])}")
        if self.n_divergences:
            out.append(f"{self.n_divergences} divergent transitions")
        return out

    def summary(self, level: float = 0.95) -> str:
        """Posterior mean, sd, credible interval, R-hat and ESS per parameter, prior, checks."""
        if not 0.0 < level < 1.0:
            raise CirceDataError("level must be in (0, 1)")
        nat = self.natural().reshape(-1, self.natural().shape[-1])
        q = np.quantile(nat, [0.5 * (1 - level), 0.5 * (1 + level)], axis=0)
        r, eb, et = self.diagnostics()
        chains, draws = self.b.shape[:2]
        lines = [
            f"method={self.method} structure={self.structure.value} chains={chains} "
            f"draws={draws} divergences={self.n_divergences}",
            f"  {'parameter':<24s} {'mean':>11s} {'sd':>10s} {'lower':>11s} {'upper':>11s} "
            f"{'rhat':>6s} {'ess_bulk':>8s} {'ess_tail':>8s}",
        ]
        for j, lab in enumerate(self.labels):
            lines.append(
                f"  {lab:<24s} {nat[:, j].mean(): 11.5g} {nat[:, j].std(ddof=1): 10.4g} "
                f"{q[0, j]: 11.5g} {q[1, j]: 11.5g} {r[j]:6.3f} {eb[j]:8.0f} {et[j]:8.0f}"
            )
        if self.prior:
            lines.append("  prior (units of the data):")
            lines.append(self.prior)
        problems = self.problems()
        if problems:
            lines.append("  WARNING: do not use these draws: " + "; ".join(problems))
        return "\n".join(lines)

    def predictive_samples(
        self,
        H: ArrayLike,
        s: ArrayLike,
        *,
        rng: np.random.Generator | int,
        max_draws: int | None = None,
    ) -> FloatArray:
        """Posterior predictive draws of ``r`` for new experiments, shape ``(draws, m)``.

        One draw of ``r_new ~ N(h^T b, h^T C h + s^2)`` per posterior draw (thinned to at
        most ``max_draws`` evenly spaced draws).
        """
        H_a = np.asarray(H, dtype=np.float64)
        s_a = np.asarray(s, dtype=np.float64)
        d = self.b.shape[-1]
        if H_a.ndim != 2 or H_a.shape[1] != d or s_a.shape != (H_a.shape[0],):
            raise CirceDataError(f"H must have shape (m, {d}) and s shape (m,)")
        if max_draws is not None and max_draws < 2:
            raise CirceDataError("max_draws must be >= 2")
        b = self.b.reshape(-1, d)
        C = self.C.reshape(-1, d, d)
        if max_draws is not None and max_draws < b.shape[0]:
            idx = np.linspace(0, b.shape[0] - 1, max_draws).round().astype(int)
            b, C = b[idx], C[idx]
        gen = as_generator(rng)
        mean = b @ H_a.T
        var = np.einsum("mj,djk,mk->dm", H_a, C, H_a) + s_a**2
        return np.asarray(mean + np.sqrt(var) * gen.standard_normal(mean.shape), dtype=np.float64)


def sample_gibbs(
    data: CirceData,
    *,
    prior: NIGPrior | None = None,
    chains: int = 4,
    draws: int = 2000,
    warmup: int = 1000,
    thin: int = 1,
    rng: np.random.Generator | int,
) -> PosteriorSamples:
    """Blocked Gibbs sampler for diagonal ``C`` (see module docstring).

    ``prior=None`` uses :meth:`NIGPrior.unit_free`. Chains start from overdispersed
    points around the deterministic start of :func:`pycirce.fit_em`.
    """
    if chains < 1 or draws < 4 or warmup < 0 or thin < 1:
        raise CirceDataError("chains >= 1, draws >= 4, warmup >= 0 and thin >= 1 required")
    nig = prior if prior is not None else NIGPrior.unit_free(data)
    mu0, a0, g0, psi0 = nig.arrays(data.d)
    gen = as_generator(rng)
    r, H, s, n, d = data.r, data.H, data.s, data.n, data.d
    start = default_initial_params(data, CovarianceStructure.DIAGONAL)
    c0 = start.variances  # per parameter: keeps the sampler equivariant under units
    a_n = a0 + n
    g_n = g0 + 0.5 * n
    out_b = np.empty((chains, draws, d))
    out_v = np.empty((chains, draws, d))
    for c in range(chains):
        b = start.b + np.sqrt(c0) * gen.standard_normal(d)
        var = c0 * np.exp(gen.normal(0.0, 1.0, d))
        kept = 0
        for it in range(warmup + draws * thin):
            # (i) a_i | r_i, b, C: draw from the prior, then condition on r_i exactly.
            a = b + np.sqrt(var) * gen.standard_normal((n, d))
            eps = s * gen.standard_normal(n)
            v = H**2 @ var + s**2
            a = a + (var * H) * ((r - np.sum(H * a, axis=1) - eps) / v)[:, None]
            # (ii) (b_k, sigma2_k) | a: normal-inverse-gamma update, per parameter.
            abar = a.mean(axis=0)
            ss = np.sum((a - abar) ** 2, axis=0)
            mu_n = (a0 * mu0 + n * abar) / a_n
            psi_n = psi0 + 0.5 * ss + 0.5 * a0 * n * (abar - mu0) ** 2 / a_n
            var = psi_n / gen.gamma(g_n)
            b = mu_n + np.sqrt(var / a_n) * gen.standard_normal(d)
            if it >= warmup and (it - warmup) % thin == 0:
                out_b[c, kept] = b
                out_v[c, kept] = var
                kept += 1
    C = np.zeros((chains, draws, d, d))
    idx = np.arange(d)
    C[..., idx, idx] = out_v
    return PosteriorSamples(
        b=out_b,
        C=C,
        structure=CovarianceStructure.DIAGONAL,
        method="gibbs",
        param_names=data.param_names,
        n_divergences=0,
        prior=nig.describe(data.param_names),
    )


def _import_pymc() -> Any:
    try:
        import pymc as pm
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("PyMC is required: pip install 'pycirce[bayes]'") from exc
    return pm


def nuts_prior_scales(
    data: CirceData, b_sd: float | ArrayLike | None, sd_scale: float | ArrayLike | None
) -> tuple[FloatArray, FloatArray]:
    """Prior scales of ``b`` and of the standard deviations, per parameter.

    ``None`` gives the unit-free defaults of the module docstring.
    """
    col = _engine.Scaling.from_data(data.H, data.s).col
    R = max(1.0, float(np.sqrt(np.mean((data.r / data.s) ** 2))))
    out = []
    for name, value in (("b_sd", b_sd), ("sd_scale", sd_scale)):
        if value is None:
            arr = 10.0 * R / col
        else:
            raw = np.asarray(value, dtype=np.float64)
            if raw.ndim > 1 or (raw.ndim == 1 and raw.size != data.d):
                raise CirceDataError(f"{name}: expected a scalar or {data.d} values")
            arr = np.broadcast_to(raw, (data.d,)).copy()
        if not np.all(np.isfinite(arr) & (arr > 0.0)):
            raise CirceDataError(f"{name} must be finite and > 0")
        out.append(arr)
    return out[0], out[1]


def build_nuts_model(
    data: CirceData,
    structure: CovarianceStructure | str = CovarianceStructure.DIAGONAL,
    *,
    b_mean: float = 0.0,
    b_sd: float | ArrayLike | None = None,
    sd_scale: float | ArrayLike | None = None,
    eta: float = 2.0,
) -> Any:
    """Build the PyMC marginal model used by :func:`sample_nuts` (requires PyMC).

    Free variables: ``b`` and ``sd`` (diagonal) or ``C`` (packed LKJ Cholesky factor,
    with deterministic ``C_stds`` and ``C_corr``) for the full structure; observed
    variable ``r``. Exposed so that priors can be inspected (prior predictive checks).
    """
    pm = _import_pymc()
    struct = as_structure(structure)
    if eta <= 0.0:
        raise CirceDataError("eta must be > 0")
    if struct is CovarianceStructure.FULL and data.d < 2:
        raise CirceDataError("the full structure needs at least two parameters")
    b_scale, s_scale = nuts_prior_scales(data, b_sd, sd_scale)
    d = data.d
    H, s2 = data.H, data.s**2
    with pm.Model() as model:
        b = pm.Normal("b", mu=b_mean, sigma=b_scale, shape=d)
        if struct is CovarianceStructure.DIAGONAL:
            sd = pm.HalfNormal("sd", sigma=s_scale, shape=d)
            var = pm.math.dot(H**2, sd**2) + s2
        else:
            chol, _, _ = pm.LKJCholeskyCov(
                "C", n=d, eta=eta, sd_dist=pm.HalfNormal.dist(s_scale, shape=d), compute_corr=True
            )
            cov = pm.math.dot(chol, chol.T)
            var = pm.math.sum(pm.math.dot(H, cov) * H, axis=1) + s2
        pm.Normal("r", mu=pm.math.dot(H, b), sigma=pm.math.sqrt(var), observed=data.r)
    return model


def sample_nuts(
    data: CirceData,
    structure: CovarianceStructure | str = CovarianceStructure.DIAGONAL,
    *,
    b_mean: float = 0.0,
    b_sd: float | ArrayLike | None = None,
    sd_scale: float | ArrayLike | None = None,
    eta: float = 2.0,
    chains: int = 4,
    draws: int = 1000,
    tune: int = 1000,
    target_accept: float = 0.9,
    random_seed: int,
    **sample_kwargs: Any,
) -> PosteriorSamples:
    """NUTS on the marginal model with PyMC (see module docstring).

    Parameters
    ----------
    b_mean : float
        Prior mean of each component of ``b``.
    b_sd, sd_scale : float or sequence of length d, optional
        Prior standard deviation of ``b`` and half-normal scale of the standard
        deviations ``sqrt(C_kk)``, in the units of the data; ``None`` gives the
        unit-free defaults of the module docstring.
    eta : float
        LKJ shape of the correlation matrix (full structure only); ``eta = 1`` is
        uniform over correlation matrices, larger values shrink towards independence.
    random_seed : int
        Required for reproducibility.
    sample_kwargs
        Passed to ``pymc.sample`` (for example ``cores``).
    """
    pm = _import_pymc()
    struct = as_structure(structure)
    if not 0.0 < target_accept < 1.0 or chains < 1 or draws < 4 or tune < 0:
        raise CirceDataError("target_accept in (0, 1), chains >= 1, draws >= 4, tune >= 0")
    model = build_nuts_model(data, struct, b_mean=b_mean, b_sd=b_sd, sd_scale=sd_scale, eta=eta)
    b_scale, s_scale = nuts_prior_scales(data, b_sd, sd_scale)
    sample_kwargs.setdefault("progressbar", False)
    sample_kwargs.setdefault("compute_convergence_checks", False)
    idata = pm.sample(
        draws=draws,
        tune=tune,
        chains=chains,
        target_accept=target_accept,
        random_seed=random_seed,
        model=model,
        **sample_kwargs,
    )
    d = data.d
    post = idata["posterior"]
    b_draws = np.asarray(post["b"], dtype=np.float64)
    if struct is CovarianceStructure.DIAGONAL:
        sd_draws = np.asarray(post["sd"], dtype=np.float64)
        C = np.zeros((*sd_draws.shape, d))
        idx = np.arange(d)
        C[..., idx, idx] = sd_draws**2
    else:
        stds = np.asarray(post["C_stds"], dtype=np.float64)
        corr = np.asarray(post["C_corr"], dtype=np.float64)
        C = corr * stds[..., :, None] * stds[..., None, :]
        C = 0.5 * (C + np.swapaxes(C, -1, -2))
    n_div = int(np.asarray(idata["sample_stats"]["diverging"]).sum())
    prior = "\n".join(
        f"    {n}: b ~ N({b_mean:.3g}, {b_scale[k]:.3g}^2), sd ~ HalfNormal({s_scale[k]:.3g})"
        for k, n in enumerate(data.param_names)
    )
    if struct is CovarianceStructure.FULL:
        prior += f"\n    correlation ~ LKJ({eta:.3g})"
    return PosteriorSamples(
        b=b_draws,
        C=C,
        structure=struct,
        method="nuts",
        param_names=data.param_names,
        n_divergences=n_div,
        prior=prior,
    )


def bayes_predictor(
    sampler: Callable[[CirceData], PosteriorSamples],
    *,
    rng: np.random.Generator | int,
    max_draws: int = 4000,
) -> Predictor:
    """Wrap a sampler into a Predictor returning posterior predictive draws.

    Example: ``bayes_predictor(lambda d: sample_gibbs(d, rng=1), rng=2)``. A
    :class:`ConvergenceWarning` is issued when the draws of a training set fail the
    checks of :meth:`PosteriorSamples.problems`. Sample predictives have no density, so
    their log score is NaN.
    """
    if max_draws < 2:
        raise CirceDataError("max_draws must be >= 2")
    gen = as_generator(rng)

    def predictor(train: CirceData, H: FloatArray, s: FloatArray) -> PredictiveDistribution:
        post = sampler(train)
        problems = post.problems()
        if problems:
            warnings.warn(
                f"posterior draws failed convergence checks: {'; '.join(problems)}",
                ConvergenceWarning,
                stacklevel=2,
            )
        return SamplePredictive(post.predictive_samples(H, s, rng=gen, max_draws=max_draws))

    return predictor
