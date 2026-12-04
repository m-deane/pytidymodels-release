"""
py-parsnip: Unified model specification interface

This package provides:
- ModelSpec: Immutable model specification
- ModelFit: Fitted model container
- Engine registry: Pluggable backend system (sklearn, statsmodels, etc.)
- Standardized model interface across all engines
- Parameter translation from tidymodels → engine-specific

Key functions:
- linear_reg(), logistic_bayes(), rand_forest(), etc.
- set_engine(), set_mode()
- fit(), predict()
"""

from py_parsnip.model_spec import ModelSpec, ModelFit, NestedModelFit
from py_parsnip.broom import augment, glance
from py_parsnip.tidy import tidy
from py_parsnip.multi_predict import multi_predict
from py_parsnip.models.linear_reg import linear_reg
from py_parsnip.models.dynamic_reg import dynamic_reg
from py_parsnip.models.prophet_reg import prophet_reg
from py_parsnip.models.arima_reg import arima_reg
from py_parsnip.models.sarimax_reg import sarimax_reg
from py_parsnip.models.exp_smoothing import exp_smoothing
from py_parsnip.models.seasonal_reg import seasonal_reg
from py_parsnip.models.rand_forest import rand_forest
from py_parsnip.models.recursive_reg import recursive_reg
from py_parsnip.models.null_model import null_model
from py_parsnip.models.naive_reg import naive_reg
from py_parsnip.models.boost_tree import boost_tree
from py_parsnip.models.arima_boost import arima_boost
from py_parsnip.models.prophet_boost import prophet_boost
from py_parsnip.models.mars import mars
from py_parsnip.models.poisson_reg import poisson_reg
from py_parsnip.models.zero_inflated_reg import zero_inflated_reg
from py_parsnip.models.hurdle_reg import hurdle_reg
from py_parsnip.models.gen_additive_mod import gen_additive_mod
from py_parsnip.models.decision_tree import decision_tree
from py_parsnip.models.nearest_neighbor import nearest_neighbor
from py_parsnip.models.panel_reg import panel_reg
from py_parsnip.models.svm_rbf import svm_rbf
from py_parsnip.models.svm_linear import svm_linear
from py_parsnip.models.svm_poly import svm_poly
from py_parsnip.models.mlp import mlp
from py_parsnip.models.bag_tree import bag_tree
from py_parsnip.models.hybrid_model import hybrid_model
from py_parsnip.models.manual_reg import manual_reg
from py_parsnip.models.rule_fit import rule_fit, rule_fit_penalty_path, rule_fit_multi_predict
from py_parsnip.models.cubist_rules import cubist_rules
from py_parsnip.models.C5_rules import C5_rules
from py_parsnip.models.window_reg import window_reg
from py_parsnip.result_bundle import save_result_bundle, load_result_bundle
from py_parsnip.utils.conformal_utils import add_conformal_intervals
from py_parsnip.models.poisson_bayes import poisson_bayes
from py_parsnip.models.logistic_bayes import logistic_bayes
from py_parsnip.models.tbats_reg import tbats_reg
from py_parsnip.models.theta_reg import theta_reg
from py_parsnip.models.adam_reg import adam_reg
from py_parsnip.models.neural_forecast_reg import neural_forecast_reg
from py_parsnip.models.discrim_linear import discrim_linear
from py_parsnip.models.discrim_quad import discrim_quad
from py_parsnip.models.survival_reg import proportional_hazards, survival_reg
from py_parsnip.models.croston_reg import croston_reg
from py_parsnip.models.varmax_reg import varmax_reg
from py_parsnip.models.vecm_reg import vecm_reg
from py_parsnip.models.dynamic_factor_reg import dynamic_factor_reg
from py_parsnip.models.nnetar_reg import nnetar_reg
from py_parsnip.models.temporal_hierarchy import temporal_hierarchy
from py_parsnip.models.garch_reg import garch_reg
from py_parsnip.models.garch_multivariate_reg import garch_multivariate_reg
from py_parsnip.models.stoch_vol_reg import stoch_vol_reg
from py_parsnip.models.arfima_reg import arfima_reg
from py_parsnip.models.markov_switch_reg import markov_switch_reg
from py_parsnip.models.unobs_comp_reg import unobs_comp_reg
from py_parsnip.models.pls import pls
from py_parsnip.models.stl_reg import stl_reg
from py_parsnip.models.extra_trees import extra_trees
from py_parsnip.models.naive_bayes import naive_bayes
from py_parsnip.models.lm_boost import lm_boost
from py_parsnip.models.ets_boost import ets_boost
from py_parsnip.models.gam_boost import gam_boost
from py_parsnip.models.stl_boost import stl_boost
from py_parsnip.models.lm_gam import lm_gam
from py_parsnip.models.quantile_reg import quantile_reg
from py_parsnip.models.bayesian_ridge import bayesian_ridge
from py_parsnip.models.huber_reg import huber_reg
from py_parsnip.models.glm import glm
from py_parsnip.models.logistic_reg import logistic_reg
from py_parsnip.models.robust_reg import robust_reg
from py_parsnip.models.auto_theta import auto_theta
from py_parsnip.models.auto_ces import auto_ces
from py_parsnip.models.chronos_reg import chronos_reg

# Optional imports (may require additional packages)
try:
    from py_parsnip.models.neural_prophet_reg import neural_prophet_reg
except ImportError:
    neural_prophet_reg = None  # type: ignore[assignment]  # Optional dependency

try:
    from py_parsnip.models.causal_forest import causal_forest
except ImportError:
    causal_forest = None  # type: ignore[assignment]  # Optional dependency (requires econml)

# Meta-learners (T/S/X/R-Learner) require only py_causal + sklearn (both
# required), so they are imported unconditionally.
from py_parsnip.models.tlearner_reg import tlearner_reg
from py_parsnip.models.slearner_reg import slearner_reg
from py_parsnip.models.xlearner_reg import xlearner_reg
from py_parsnip.models.rlearner_reg import rlearner_reg

# Import engines to trigger registration
import py_parsnip.engines  # noqa: F401

# Ultrareview ARCH-COUPLE: do NOT eagerly import py_bayes here.
# Bayesian engines (pymc / pymc_hierarchical) register lazily when
# ``get_engine(..., "pymc*")`` is first requested — see engine_registry.py.

from py_parsnip.utils.influence import influence_outliers
from py_parsnip.utils.heteroscedasticity import heteroscedasticity_tests

__all__ = [
    "ModelSpec",
    "ModelFit",
    "NestedModelFit",
    "tidy",
    "multi_predict",
    "glance",
    "augment",
    "linear_reg",
    "dynamic_reg",
    "prophet_reg",
    "arima_reg",
    "sarimax_reg",
    "exp_smoothing",
    "seasonal_reg",
    "rand_forest",
    "recursive_reg",
    "null_model",
    "naive_reg",
    "boost_tree",
    "arima_boost",
    "prophet_boost",
    "mars",
    "poisson_reg",
    "zero_inflated_reg",
    "hurdle_reg",
    "gen_additive_mod",
    "decision_tree",
    "nearest_neighbor",
    "panel_reg",
    "svm_rbf",
    "svm_linear",
    "svm_poly",
    "mlp",
    "bag_tree",
    "hybrid_model",
    "manual_reg",
    "rule_fit",
    "rule_fit_penalty_path",
    "rule_fit_multi_predict",
    "cubist_rules",
    "C5_rules",
    "window_reg",
    "add_conformal_intervals",
    "save_result_bundle",
    "load_result_bundle",
    "poisson_bayes",
    "logistic_bayes",
    "neural_prophet_reg",
    "tbats_reg",
    "theta_reg",
    "adam_reg",
    "neural_forecast_reg",
    "discrim_linear",
    "discrim_quad",
    "survival_reg",
    "proportional_hazards",
    "croston_reg",
    "varmax_reg",
    "vecm_reg",
    "dynamic_factor_reg",
    "nnetar_reg",
    "temporal_hierarchy",
    "pls",
    "stl_reg",
    "extra_trees",
    "naive_bayes",
    "causal_forest",
    "garch_reg",
    "garch_multivariate_reg",
    "stoch_vol_reg",
    "arfima_reg",
    "markov_switch_reg",
    "unobs_comp_reg",
    "tlearner_reg",
    "slearner_reg",
    "xlearner_reg",
    "rlearner_reg",
    "lm_boost",
    "ets_boost",
    "gam_boost",
    "stl_boost",
    "lm_gam",
    "quantile_reg",
    "bayesian_ridge",
    "huber_reg",
    "glm",
    "logistic_reg",
    "robust_reg",
    "auto_theta",
    "auto_ces",
    "chronos_reg",
    "influence_outliers",
    "heteroscedasticity_tests",
]
__version__ = "1.1.0"
