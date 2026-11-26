"""pycirce: linear CIRCE inverse uncertainty quantification.

Public API
----------
Data
    :class:`CirceData`, :func:`leave_one_group_out`
Model
    :class:`CirceParams`, :class:`CovarianceStructure`, :func:`log_likelihood`,
    :func:`score`, :func:`fisher_information`, :func:`standard_errors`,
    :func:`predictive_moments`, :func:`natural_parameter_labels`
Estimation
    :func:`fit_em` (EM / ECME), :func:`fit_mle` (direct maximisation), :class:`FitResult`
Diagnostics
    :func:`check_identifiability`, :class:`IdentifiabilityReport`
Simulation
    :func:`simulate`, :func:`make_design`, :func:`make_grouped_design`
Multi-group CIRCE
    :func:`fit_multigroup`, :func:`compare_pooled_multigroup`,
    :func:`wald_homogeneity_tests`, :func:`wald_joint_tests`, :func:`nec_indicator`
Bayesian CIRCE
    :func:`sample_gibbs` (Damblin & Gaillard), :func:`sample_nuts` (PyMC, LKJ),
    :class:`PosteriorSamples`, :class:`NIGPrior`
DIPE and comparison
    :func:`fit_dipe`, :func:`compare_circe_dipe`
Predictive evaluation
    :func:`evaluate`, :func:`leave_one_group_out_evaluation`,
    :func:`random_split_evaluation`, :func:`gaussian_crps`, :func:`sample_crps`
"""

from pycirce.bayes import (
    NIGPrior,
    PosteriorSamples,
    bayes_predictor,
    build_nuts_model,
    nuts_prior_scales,
    sample_gibbs,
    sample_nuts,
)
from pycirce.comparison import CirceDipeComparison, compare_circe_dipe
from pycirce.data import CirceData, leave_one_group_out
from pycirce.dipe import DipeResult, dipe_predictor, fit_dipe
from pycirce.em import fit_em
from pycirce.exceptions import (
    CirceDataError,
    CirceError,
    ConvergenceWarning,
    IdentifiabilityError,
    IdentifiabilityWarning,
    NumericalWarning,
)
from pycirce.fitting import FitResult
from pycirce.identifiability import IdentifiabilityReport, check_identifiability
from pycirce.likelihood import fit_mle
from pycirce.mcmc import ess_bulk, ess_tail, rhat
from pycirce.model import (
    CirceParams,
    CovarianceStructure,
    fisher_information,
    log_likelihood,
    natural_parameter_labels,
    predictive_moments,
    score,
    standard_errors,
)
from pycirce.multigroup import (
    JointWaldTest,
    MultiGroupComparison,
    MultiGroupFit,
    WaldTest,
    compare_pooled_multigroup,
    fit_multigroup,
    multigroup_fisher_information,
    nec_indicator,
    wald_homogeneity_tests,
    wald_joint_tests,
)
from pycirce.predictive import (
    GaussianPredictive,
    GroupScores,
    IntervalPredictive,
    PredictiveScores,
    SamplePredictive,
    evaluate,
    gaussian_crps,
    gaussian_predictor,
    leave_one_group_out_evaluation,
    random_split_evaluation,
    sample_crps,
)
from pycirce.simulate import make_design, make_grouped_design, simulate

__version__ = "0.3.0"

__all__ = [
    "CirceData",
    "CirceDataError",
    "CirceDipeComparison",
    "CirceError",
    "CirceParams",
    "ConvergenceWarning",
    "CovarianceStructure",
    "DipeResult",
    "FitResult",
    "GaussianPredictive",
    "GroupScores",
    "IdentifiabilityError",
    "IdentifiabilityReport",
    "IdentifiabilityWarning",
    "IntervalPredictive",
    "JointWaldTest",
    "MultiGroupComparison",
    "MultiGroupFit",
    "NIGPrior",
    "NumericalWarning",
    "PosteriorSamples",
    "PredictiveScores",
    "SamplePredictive",
    "WaldTest",
    "__version__",
    "bayes_predictor",
    "build_nuts_model",
    "check_identifiability",
    "compare_circe_dipe",
    "compare_pooled_multigroup",
    "dipe_predictor",
    "ess_bulk",
    "ess_tail",
    "evaluate",
    "fisher_information",
    "fit_dipe",
    "fit_em",
    "fit_mle",
    "fit_multigroup",
    "gaussian_crps",
    "gaussian_predictor",
    "leave_one_group_out",
    "leave_one_group_out_evaluation",
    "log_likelihood",
    "make_design",
    "make_grouped_design",
    "multigroup_fisher_information",
    "natural_parameter_labels",
    "nec_indicator",
    "nuts_prior_scales",
    "predictive_moments",
    "random_split_evaluation",
    "rhat",
    "sample_crps",
    "sample_gibbs",
    "sample_nuts",
    "score",
    "simulate",
    "standard_errors",
    "wald_homogeneity_tests",
    "wald_joint_tests",
]
