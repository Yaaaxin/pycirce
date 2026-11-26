"""Multi-group CIRCE (Damblin, Bachoc, Gazzo, Sargentini & Ghione, 2023).

Experiments are split into ``q`` groups (facilities, geometries). The mean is common to
all groups, so the best-estimate model stays unique; each group ``g`` has its own
diagonal covariance::

    r_i = h_i^T a_i + eps_i,   a_i ~ N(b, diag(sigma2_g)) for i in group g.

Estimation uses the estimation engine of :func:`pycirce.fit_em` and
:func:`pycirce.fit_mle` (standardised data, certified convergence, exact zero variances,
multi-start). ``method="ecme"`` is the paper's ECME: the E-step and the variance update
are done group by group at the current ``b`` (CM1), then ``b`` is the generalised
least-squares estimate over all experiments with the new variances (CM2).
``method="direct-mle"`` maximises the same likelihood with L-BFGS-B. With small groups
the likelihood is often multimodal (the paper recommends several starts): the default
is 10 starts.

Identifiability is checked per (group, parameter): a variance is not identifiable when
no experiment of the group is sensitive to the parameter, or when the group has too few
(or collinear) experiments. Such variances are reported in
:attr:`MultiGroupFit.identifiable`, an :class:`IdentifiabilityWarning` is issued, and
the Wald tests and NEC indicators involving them are NaN.

Homogeneity between groups is assessed as in the paper with a Wald statistic per
parameter and per pair of groups (asymptotically ``chi2(1)``), with Holm-adjusted
p-values over all pairs and parameters, a joint ``chi2(q - 1)`` Wald test per parameter,
and AIC. The Wald tests are asymptotic: in simulations with 30 to 100 experiments per
group they reject a true null hypothesis somewhat more often than the nominal level, and
they are not valid near zero variances. Identifiability per group is summarised by the
NEC indicator ``sqrt(Var[b_k]) / sigma_gk`` (smaller is better).
"""

from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from pycirce import _engine
from pycirce._linalg import FloatArray
from pycirce.data import CirceData
from pycirce.em import fit_em
from pycirce.exceptions import (
    CirceDataError,
    ConvergenceWarning,
    IdentifiabilityWarning,
    NumericalWarning,
)
from pycirce.fitting import FitResult, resolve_rng
from pycirce.likelihood import fit_mle
from pycirce.model import CirceParams

__all__ = [
    "JointWaldTest",
    "MultiGroupComparison",
    "MultiGroupFit",
    "WaldTest",
    "compare_pooled_multigroup",
    "fit_multigroup",
    "multigroup_fisher_information",
    "nec_indicator",
    "wald_homogeneity_tests",
    "wald_joint_tests",
]


@dataclass(frozen=True, eq=False)
class MultiGroupFit:
    """Result of :func:`fit_multigroup`.

    Attributes
    ----------
    b : ndarray of shape (d,)
        Common mean (relative to ``alpha_star``).
    variances : ndarray of shape (q, d)
        Row ``g`` holds the variances of group ``groups[g]``.
    groups : tuple of str
        Sorted group labels.
    log_likelihood : float
    converged : bool
        Certified stationary point (see :class:`pycirce.FitResult`).
    n_iter : int
    message : str
    loglik_trace : ndarray
        ECME only (empty for direct maximisation).
    at_boundary : ndarray of bool, shape (q, d)
        True where the maximum-likelihood variance is exactly zero (identifiable
        variances only).
    n_starts : int
    method : str
    score_statistic : float
    start_logliks : ndarray
        Final log-likelihood of each start.
    identifiable : ndarray of bool, shape (q, d)
        Whether each variance is identifiable; the others are arbitrary.
    mean_identifiable : ndarray of bool, shape (d,)
    param_names : tuple of str
    """

    b: FloatArray
    variances: FloatArray
    groups: tuple[str, ...]
    log_likelihood: float
    converged: bool
    n_iter: int
    message: str
    loglik_trace: FloatArray
    at_boundary: NDArray[np.bool_]
    n_starts: int
    method: str
    score_statistic: float
    start_logliks: FloatArray
    identifiable: NDArray[np.bool_]
    mean_identifiable: NDArray[np.bool_]
    param_names: tuple[str, ...]

    @property
    def n_params(self) -> int:
        """Number of free parameters ``(q + 1) d``."""
        return int(self.b.size + self.variances.size)

    @property
    def aic(self) -> float:
        """Akaike information criterion ``2 n_params - 2 loglik``."""
        return 2.0 * self.n_params - 2.0 * self.log_likelihood

    def params_for_group(self, group: str) -> CirceParams:
        """Parameters ``(b, diag(sigma2_g))`` of one group.

        Raises
        ------
        CirceDataError
            Unknown group.
        """
        if group not in self.groups:
            raise CirceDataError(f"unknown group {group!r}")
        g = self.groups.index(group)
        if not self.identifiable[g].all():
            warnings.warn(
                f"group {group!r}: some variances are not identifiable (arbitrary values)",
                IdentifiabilityWarning,
                stacklevel=2,
            )
        return CirceParams.from_arrays(self.b, self.variances[g])

    def summary(self, param_names: tuple[str, ...] | None = None) -> str:
        """Plain-text summary."""
        names = param_names or self.param_names
        lines = [
            f"multi-group {self.method}: q={len(self.groups)} converged={self.converged} "
            f"n_iter={self.n_iter} starts={self.n_starts}",
            f"log-likelihood={self.log_likelihood:.10g} AIC={self.aic:.6g}",
        ]
        for p, v, ok in zip(names, self.b, self.mean_identifiable, strict=True):
            lines.append(f"  b[{p}] = {v: .8g}{'' if ok else '  (not identifiable)'}")
        for g, row, flags, oks in zip(
            self.groups, self.variances, self.at_boundary, self.identifiable, strict=True
        ):
            for p, v, f, ok in zip(names, row, flags, oks, strict=True):
                note = "  (boundary)" if f else ("" if ok else "  (not identifiable)")
                lines.append(f"  var[{g}][{p}] = {v: .8g}{note}")
        lines.append(f"  status: {self.message}")
        return "\n".join(lines)


def _group_index(data: CirceData) -> tuple[tuple[str, ...], NDArray[np.intp]]:
    if data.groups is None:
        raise CirceDataError("multi-group CIRCE requires group labels")
    labels = tuple(sorted(set(data.groups)))
    if len(labels) < 2:
        raise CirceDataError("multi-group CIRCE requires at least two groups")
    lookup = {g: i for i, g in enumerate(labels)}
    return labels, np.array([lookup[g] for g in data.groups], dtype=np.intp)


def _problem(data: CirceData) -> tuple[tuple[str, ...], _engine.Problem]:
    labels, gidx = _group_index(data)
    return labels, _engine.make_problem(data.r, data.H, data.s, gidx=gidx, q=len(labels))


def fit_multigroup(
    data: CirceData,
    *,
    method: Literal["ecme", "direct-mle"] = "ecme",
    n_starts: int = _engine.DEFAULT_N_STARTS,
    rng: np.random.Generator | int | None = None,
    score_tol: float = 1e-8,
    max_iter: int = 100_000,
) -> MultiGroupFit:
    """Fit multi-group CIRCE by maximum likelihood (see module docstring).

    Parameters
    ----------
    data : CirceData
        Must carry at least two group labels.
    method : {"ecme", "direct-mle"}
        ``"ecme"`` is the algorithm of the paper; ``"direct-mle"`` maximises the same
        likelihood with L-BFGS-B. Both are certified in the same way.
    n_starts : int
        Number of starting points (default 10): the deterministic pooled start and
        random perturbations drawn from ``rng``. The best certified fit is returned; the
        message reports starts that ended at a lower maximum.
    rng : numpy.random.Generator or int, optional
        Source of the random starts; ``None`` means the fixed seed 0.
    score_tol : float
        Certification threshold of the score statistic.
    max_iter : int
        Maximum number of iterations per start (ECME iterations, or L-BFGS-B
        iterations per run).

    Warns
    -----
    ConvergenceWarning, IdentifiabilityWarning, NumericalWarning
        As in :func:`pycirce.fit_em`.
    """
    if n_starts < 1 or max_iter < 1 or score_tol <= 0.0:
        raise CirceDataError("n_starts and max_iter must be >= 1 and score_tol > 0")
    if method not in ("ecme", "direct-mle"):
        raise CirceDataError(f"unknown method {method!r}; use 'ecme' or 'direct-mle'")
    if not np.any(data.H != 0.0):
        raise CirceDataError("all sensitivities are zero: no parameter can be estimated")
    labels, P = _problem(data)
    q, d = len(labels), data.d
    opts = _engine.Options(method=method, score_tol=score_tol, max_iter=max_iter)
    res = _engine.fit(P, opts, n_starts=n_starts, rng=resolve_rng(rng))
    identifiable = P.var_identified.reshape(q, d).copy()
    mean_ok = P.mean_identified.copy()
    unident = [f"b[{p}]" for p, ok in zip(data.param_names, mean_ok, strict=True) if not ok]
    unident += [
        f"var[{labels[g]}][{data.param_names[k]}]"
        for g, k in itertools.product(range(q), range(d))
        if not identifiable[g, k]
    ]
    if unident:
        warnings.warn(
            "parameters not identifiable from these experiments (their estimates are "
            f"arbitrary): {', '.join(unident)}",
            IdentifiabilityWarning,
            stacklevel=2,
        )
    if res.n_decrease:
        warnings.warn(
            f"multi-group ECME: log-likelihood decreased in {res.n_decrease} iteration(s)",
            NumericalWarning,
            stacklevel=2,
        )
    if not res.converged:
        warnings.warn(
            f"multi-group {method} did not reach a certified maximum: {res.message}",
            ConvergenceWarning,
            stacklevel=2,
        )
    for arr in (identifiable, mean_ok):
        arr.setflags(write=False)
    return MultiGroupFit(
        b=res.b,
        variances=res.V,
        groups=labels,
        log_likelihood=res.loglik,
        converged=res.converged,
        n_iter=res.n_iter,
        message=res.message,
        loglik_trace=res.trace,
        at_boundary=res.at_boundary,
        n_starts=n_starts,
        method=method,
        score_statistic=res.score_statistic,
        start_logliks=res.start_logliks,
        identifiable=identifiable,
        mean_identifiable=mean_ok,
        param_names=data.param_names,
    )


def multigroup_fisher_information(
    data: CirceData, fit: MultiGroupFit
) -> tuple[FloatArray, list[FloatArray]]:
    """Return the expected Fisher information (paper, Eqs. 22-23), mean and per-group blocks.

    The information is block diagonal: ``b`` is orthogonal to the variances and
    different groups share no variance parameter.
    """
    labels, gidx = _group_index(data)
    if labels != fit.groups or data.d != fit.b.size:
        raise CirceDataError("fit does not match the data (groups or dimension)")
    v = np.sum(data.H**2 * fit.variances[gidx], axis=1) + data.s**2
    I_b = (data.H / v[:, None]).T @ data.H
    blocks = []
    for g in range(len(labels)):
        Hg, vg = data.H[gidx == g] ** 2, v[gidx == g]
        blocks.append(0.5 * (Hg / vg[:, None] ** 2).T @ Hg)
    return I_b, blocks


def _marginal_variances(design: FloatArray, identifiable: NDArray[np.bool_]) -> FloatArray:
    """Asymptotic variances ``e_j^T I^+ e_j`` of the identifiable coordinates, NaN otherwise.

    ``design`` is the whitened design whose cross-product is the information. For an
    identifiable coordinate (orthogonal to the null space) the pseudo-inverse gives its
    asymptotic variance even when other coordinates are not identifiable. Computed from
    a column-scaled SVD of the design with the package's rank rule, never by inverting
    the information.
    """
    out = np.full(design.shape[1], np.nan)
    if np.any(identifiable):
        diag = _engine.design_pinv_diag(design)
        out[identifiable] = diag[identifiable]
    return out


@dataclass(frozen=True)
class WaldTest:
    """Wald test of equal variances of one parameter in two groups.

    ``p_holm`` is the Holm-adjusted p-value over all the tests returned together.
    ``at_boundary`` warns that a variance is zero, where the ``chi2`` reference is not
    valid. Statistics and p-values are NaN when a variance is not identifiable.
    """

    parameter: str
    group_a: str
    group_b: str
    statistic: float
    p_value: float
    p_holm: float
    at_boundary: bool


@dataclass(frozen=True)
class JointWaldTest:
    """Wald test of equal variances of one parameter in all groups (``chi2(df)``).

    Groups whose variance is not identifiable are left out (``df`` = number of groups
    used minus one); NaN when fewer than two groups remain.
    """

    parameter: str
    statistic: float
    df: int
    p_value: float
    at_boundary: bool


def _holm(p: FloatArray) -> FloatArray:
    out = np.full(p.size, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    m = ok.size
    if m == 0:
        return out
    order = ok[np.argsort(p[ok], kind="stable")]
    running = 0.0
    for rank, j in enumerate(order):
        running = max(running, min(1.0, (m - rank) * float(p[j])))
        out[j] = running
    return out


def _whitened_designs(data: CirceData, fit: MultiGroupFit) -> tuple[FloatArray, list[FloatArray]]:
    """Whitened designs of the mean and of each group's variances (``I = A^T A``)."""
    labels, gidx = _group_index(data)
    if labels != fit.groups or data.d != fit.b.size:
        raise CirceDataError("fit does not match the data (groups or dimension)")
    v = np.sum(data.H**2 * fit.variances[gidx], axis=1) + data.s**2
    A = data.H / np.sqrt(v)[:, None]
    blocks = [
        data.H[gidx == g] ** 2 / (np.sqrt(2.0) * v[gidx == g])[:, None] for g in range(len(labels))
    ]
    return A, blocks


def _group_variance_se(data: CirceData, fit: MultiGroupFit) -> FloatArray:
    """Asymptotic variances of the variance estimates, shape (q, d) (NaN: unidentifiable)."""
    _, blocks = _whitened_designs(data, fit)
    return np.array(
        [_marginal_variances(B, ok) for B, ok in zip(blocks, fit.identifiable, strict=True)]
    )


def wald_homogeneity_tests(data: CirceData, fit: MultiGroupFit) -> list[WaldTest]:
    """Wald tests ``H0: sigma2_{a,k} = sigma2_{b,k}`` for every parameter and pair of groups.

    ``W = (s_a - s_b)^2 / (Var[s_a] + Var[s_b])`` with variances from the inverse Fisher
    information (the cross-group covariance is zero); ``p = P(chi2_1 > W)``. The
    ``chi2(1)`` reference is asymptotic and not valid when a variance is near zero.
    Holm-adjusted p-values control the family-wise error over all tests returned.
    """
    var = _group_variance_se(data, fit)
    rows: list[tuple[str, str, str, float, float, bool]] = []
    q = len(fit.groups)
    for a, c in itertools.combinations(range(q), 2):
        for k, name in enumerate(data.param_names):
            denom = var[a, k] + var[c, k]
            if not (np.isfinite(denom) and denom > 0.0):
                W = p = float("nan")
            else:
                W = float((fit.variances[a, k] - fit.variances[c, k]) ** 2 / denom)
                p = float(stats.chi2.sf(W, 1))
            boundary = bool(fit.at_boundary[a, k] or fit.at_boundary[c, k])
            rows.append((name, fit.groups[a], fit.groups[c], W, p, boundary))
    holm = _holm(np.array([row[4] for row in rows]))
    return [
        WaldTest(name, ga, gb, W, p, float(ph), bd)
        for (name, ga, gb, W, p, bd), ph in zip(rows, holm, strict=True)
    ]


def wald_joint_tests(data: CirceData, fit: MultiGroupFit) -> list[JointWaldTest]:
    """Joint Wald test per parameter of ``H0: sigma2_{1,k} = ... = sigma2_{q,k}``.

    With independent group estimates of variances ``Var_g``, the statistic is
    ``sum_g (s_g - s_bar)^2 / Var_g`` with the precision-weighted mean ``s_bar``,
    asymptotically ``chi2(q - 1)`` under the null hypothesis.
    """
    var = _group_variance_se(data, fit)
    out = []
    for k, name in enumerate(data.param_names):
        ok = np.isfinite(var[:, k]) & (var[:, k] > 0.0)
        boundary = bool(np.any(fit.at_boundary[ok, k]))
        if ok.sum() < 2:
            out.append(JointWaldTest(name, float("nan"), 0, float("nan"), boundary))
            continue
        w = 1.0 / var[ok, k]
        sk = fit.variances[ok, k]
        mean = float(np.sum(w * sk) / np.sum(w))
        W = float(np.sum(w * (sk - mean) ** 2))
        df = int(ok.sum() - 1)
        out.append(JointWaldTest(name, W, df, float(stats.chi2.sf(W, df)), boundary))
    return out


def nec_indicator(data: CirceData, fit: MultiGroupFit) -> FloatArray:
    """NEC indicator ``sqrt(Var[b_k]) / sigma_gk``, shape (q, d).

    ``inf`` if ``sigma_gk = 0``; NaN if ``b_k`` or ``sigma_gk`` is not identifiable.
    """
    A, _ = _whitened_designs(data, fit)
    se_b = np.sqrt(_marginal_variances(A, fit.mean_identifiable))
    sd = np.sqrt(fit.variances)
    with np.errstate(divide="ignore", invalid="ignore"):
        nec = np.where(sd > 0.0, se_b[None, :] / np.where(sd > 0.0, sd, 1.0), np.inf)
    nec = np.where(np.isfinite(se_b)[None, :], nec, np.nan)
    return np.where(fit.identifiable, nec, np.nan)


@dataclass(frozen=True, eq=False)
class MultiGroupComparison:
    """Pooled CIRCE versus multi-group CIRCE on the same data."""

    pooled: FitResult
    multigroup: MultiGroupFit
    aic_pooled: float
    aic_multigroup: float
    wald: list[WaldTest]
    joint: list[JointWaldTest]

    def summary(self) -> str:
        """Plain-text summary."""
        lines = [
            f"AIC pooled = {self.aic_pooled:.6g}, AIC multi-group = {self.aic_multigroup:.6g} "
            f"({'multi-group' if self.aic_multigroup < self.aic_pooled else 'pooled'} preferred)",
        ]
        lines += [
            f"  joint Wald {t.parameter}: W={t.statistic:.4g} df={t.df} p={t.p_value:.4g}"
            + ("  (variance at boundary)" if t.at_boundary else "")
            for t in self.joint
        ]
        lines += [
            f"  Wald {t.parameter}: {t.group_a} vs {t.group_b}  W={t.statistic:.4g} "
            f"p={t.p_value:.4g} p_holm={t.p_holm:.4g}"
            + ("  (variance at boundary)" if t.at_boundary else "")
            for t in self.wald
        ]
        lines.append("  (chi2 references are asymptotic; unreliable near zero variances)")
        return "\n".join(lines)


def compare_pooled_multigroup(
    data: CirceData,
    *,
    method: Literal["ecme", "direct-mle"] = "ecme",
    n_starts: int = _engine.DEFAULT_N_STARTS,
    rng: np.random.Generator | int | None = None,
) -> MultiGroupComparison:
    """Fit pooled (diagonal) and multi-group CIRCE and compare them (AIC, Wald tests).

    ``method`` selects the estimator for both models (``"ecme"`` or ``"direct-mle"``);
    both use the same number of starts and random source.
    """
    if method == "ecme":
        pooled = fit_em(data, "diagonal", algorithm="ecme", n_starts=n_starts, rng=rng)
    else:
        pooled = fit_mle(data, n_starts=n_starts, rng=rng)
    multi = fit_multigroup(data, method=method, n_starts=n_starts, rng=rng)
    return MultiGroupComparison(
        pooled=pooled,
        multigroup=multi,
        aic_pooled=2.0 * 2 * data.d - 2.0 * pooled.log_likelihood,
        aic_multigroup=multi.aic,
        wald=wald_homogeneity_tests(data, multi),
        joint=wald_joint_tests(data, multi),
    )
