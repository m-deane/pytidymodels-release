"""Engine implementations"""

# Import engines to trigger registration
from py_parsnip.engines import sklearn_linear_reg  # noqa: F401
from py_parsnip.engines import sklearn_rand_forest  # noqa: F401
from py_parsnip.engines import statsmodels_linear_reg  # noqa: F401
from py_parsnip.engines import statsmodels_panel  # noqa: F401
from py_parsnip.engines import prophet_engine  # noqa: F401
from py_parsnip.engines import neuralprophet_engine  # noqa: F401
from py_parsnip.engines import statsmodels_arima  # noqa: F401
from py_parsnip.engines import statsmodels_sarimax  # noqa: F401
from py_parsnip.engines import pmdarima_auto_arima  # noqa: F401
from py_parsnip.engines import statsforecast_auto_arima  # noqa: F401
from py_parsnip.engines import statsmodels_varmax  # noqa: F401
from py_parsnip.engines import statsmodels_vecm  # noqa: F401
from py_parsnip.engines import statsmodels_dynamic_factor  # noqa: F401
from py_parsnip.engines import sklearn_nnetar  # noqa: F401
from py_parsnip.engines import parsnip_temporal_hierarchy  # noqa: F401
from py_parsnip.engines import statsmodels_exp_smoothing  # noqa: F401
from py_parsnip.engines import statsmodels_seasonal_reg  # noqa: F401
from py_parsnip.engines import skforecast_recursive  # noqa: F401
from py_parsnip.engines import skforecast_direct  # noqa: F401
from py_parsnip.engines import skforecast_multiseries  # noqa: F401
from py_parsnip.engines import parsnip_null_model  # noqa: F401
from py_parsnip.engines import parsnip_naive_reg  # noqa: F401
from py_parsnip.engines import hybrid_arima_boost  # noqa: F401
from py_parsnip.engines import hybrid_auto_arima_boost  # noqa: F401
from py_parsnip.engines import hybrid_prophet_boost  # noqa: F401
from py_parsnip.engines import hybrid_arima_lightgbm  # noqa: F401
from py_parsnip.engines import hybrid_arima_catboost  # noqa: F401
from py_parsnip.engines import hybrid_auto_arima_lightgbm  # noqa: F401
from py_parsnip.engines import hybrid_auto_arima_catboost  # noqa: F401
from py_parsnip.engines import hybrid_prophet_lightgbm  # noqa: F401
from py_parsnip.engines import hybrid_prophet_catboost  # noqa: F401
from py_parsnip.engines import xgboost_boost_tree  # noqa: F401
from py_parsnip.engines import lightgbm_boost_tree  # noqa: F401
from py_parsnip.engines import catboost_boost_tree  # noqa: F401
from py_parsnip.engines import pyearth_mars  # noqa: F401
from py_parsnip.engines import statsmodels_poisson_reg  # noqa: F401
from py_parsnip.engines import statsmodels_count  # noqa: F401
from py_parsnip.engines import pygam_gam  # noqa: F401
from py_parsnip.engines import sklearn_decision_tree  # noqa: F401
from py_parsnip.engines import sklearn_nearest_neighbor  # noqa: F401
from py_parsnip.engines import sklearn_svm_rbf  # noqa: F401
from py_parsnip.engines import sklearn_svm_linear  # noqa: F401
from py_parsnip.engines import sklearn_svm_poly  # noqa: F401
from py_parsnip.engines import sklearn_mlp  # noqa: F401
from py_parsnip.engines import sklearn_pls  # noqa: F401
from py_parsnip.engines import sklearn_bag_tree  # noqa: F401
from py_parsnip.engines import generic_hybrid  # noqa: F401
from py_parsnip.engines import parsnip_manual_reg  # noqa: F401
from py_parsnip.engines import imodels_rule_fit  # noqa: F401
from py_parsnip.engines import xgboost_rule_fit  # noqa: F401
from py_parsnip.engines import cubist_rules_engine  # noqa: F401
from py_parsnip.engines import c5_rules_engine  # noqa: F401
from py_parsnip.engines import parsnip_window_reg  # noqa: F401
from py_parsnip.engines import statsforecast_tbats  # noqa: F401
from py_parsnip.engines import statsforecast_theta  # noqa: F401
from py_parsnip.engines import arch_garch  # noqa: F401
from py_parsnip.engines import mgarch_dcc  # noqa: F401
from py_parsnip.engines import arfima_mle  # noqa: F401
from py_parsnip.engines import statsmodels_markov_switch  # noqa: F401
from py_parsnip.engines import statsmodels_unobs_comp  # noqa: F401
from py_parsnip.engines import statsforecast_croston  # noqa: F401
from py_parsnip.engines import statsmodels_stl  # noqa: F401
from py_parsnip.engines import sklearn_extra_trees  # noqa: F401
from py_parsnip.engines import sklearn_naive_bayes  # noqa: F401
from py_parsnip.engines import hybrid_lm_xgboost  # noqa: F401
from py_parsnip.engines import hybrid_lm_lightgbm  # noqa: F401
from py_parsnip.engines import hybrid_lm_catboost  # noqa: F401
from py_parsnip.engines import hybrid_stl_xgboost  # noqa: F401
from py_parsnip.engines import hybrid_ets_xgboost  # noqa: F401
from py_parsnip.engines import hybrid_gam_xgboost  # noqa: F401
from py_parsnip.engines import hybrid_lm_gam  # noqa: F401
from py_parsnip.engines import sklearn_quantile_reg  # noqa: F401
from py_parsnip.engines import sklearn_bayesian_ridge  # noqa: F401
from py_parsnip.engines import sklearn_huber_reg  # noqa: F401
from py_parsnip.engines import statsmodels_glm  # noqa: F401
from py_parsnip.engines import statsmodels_robust_reg  # noqa: F401
from py_parsnip.engines import statsforecast_auto_theta  # noqa: F401
from py_parsnip.engines import statsforecast_auto_ces  # noqa: F401

try:
    from py_parsnip.engines import econml_causal_forest  # noqa: F401
except ImportError:
    pass

# py_causal meta-learner engines (T/S/X/R-Learner). py_causal + sklearn are
# required dependencies, so these are imported outside the econml try/except.
from py_parsnip.engines import py_causal_tlearner  # noqa: F401
from py_parsnip.engines import py_causal_slearner  # noqa: F401
from py_parsnip.engines import py_causal_xlearner  # noqa: F401
from py_parsnip.engines import py_causal_rlearner  # noqa: F401

from py_parsnip.engines import pymc_dynamic_reg  # noqa: F401
from py_parsnip.engines import pymc_arima  # noqa: F401
from py_parsnip.engines import pymc_garch  # noqa: F401
from py_parsnip.engines import pymc_stoch_vol  # noqa: F401
from py_parsnip.engines import pymc_exp_smoothing  # noqa: F401
from py_parsnip.engines import pymc_gam  # noqa: F401
from py_parsnip.engines import pymc_bart  # noqa: F401
from py_parsnip.engines import sklearn_discrim  # noqa: F401
from py_parsnip.engines import sklearn_logistic_reg  # noqa: F401
from py_parsnip.engines import sklearn_hist_gradient_boost  # noqa: F401
from py_parsnip.engines import lifelines_survival  # noqa: F401
from py_parsnip.engines import smooth_adam  # noqa: F401
from py_parsnip.engines import neuralforecast_nhits  # noqa: F401
from py_parsnip.engines import chronos_brulee  # noqa: F401
