"""
py_causal: Causal inference and treatment effect estimation.

Provides meta-learners (T-Learner, S-Learner, X-Learner, R-Learner) for
heterogeneous treatment effect estimation, the doubly-robust AIPW estimator for
the Average Treatment Effect, diagnostics for causal assumption validation, and
Plotly-based visualizations.

econml is an optional dependency required only for CausalForest.
"""

from .meta_learners import CausalEstimate, TLearner, SLearner, XLearner, RLearner
from .effects import estimate_ate, estimate_cate
from .aipw import AIPWEstimate, aipw_ate
from .diagnostics import balance_check, overlap_check, refutation_test, overlap_plot
from .assumptions import check_causal_assumptions
from .visualizations import (
    plot_cate_distribution,
    plot_treatment_balance,
    plot_propensity_overlap,
)

# Convenience re-export: causal_forest() model spec factory from py_parsnip
from py_parsnip.models.causal_forest import causal_forest  # noqa: F401

__all__ = [
    "CausalEstimate",
    "TLearner",
    "SLearner",
    "XLearner",
    "RLearner",
    "estimate_ate",
    "estimate_cate",
    "AIPWEstimate",
    "aipw_ate",
    "balance_check",
    "overlap_check",
    "refutation_test",
    "overlap_plot",
    "check_causal_assumptions",
    "plot_cate_distribution",
    "plot_treatment_balance",
    "plot_propensity_overlap",
    "causal_forest",
]

__version__ = "1.1.0"
