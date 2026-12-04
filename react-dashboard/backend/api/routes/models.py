"""
Model routes for model configuration and management.
"""

from fastapi import APIRouter, HTTPException
from typing import List, Dict, Any, Optional, Tuple
from pydantic import BaseModel
from pathlib import Path
import ast
import functools
import importlib.util
import json
import sys
import shutil
from datetime import datetime

from config import settings
from api.validation import validate_safe_id
from py_core.catalog import list_models as catalog_list_models

router = APIRouter()


class ParamDefinition(BaseModel):
    """Definition of a model parameter."""

    name: str
    type: str  # integer, float, select, boolean, string
    default: Any = None
    min: Optional[float] = None
    max: Optional[float] = None
    options: Optional[List[str]] = None
    tunable: bool = False
    scale: Optional[str] = None  # linear, log
    description: Optional[str] = None
    # Ultrareview FEAT-CAP: engines for which this param is a documented no-op.
    unsupported_engines: List[str] = []


class EngineInfo(BaseModel):
    """Information about a model engine."""

    name: str
    package: str
    description: str


class ModelDefinition(BaseModel):
    """Definition of a model type."""

    type: str
    category: str
    description: str
    icon: str
    engines: List[str]
    default_engine: str
    params: List[ParamDefinition]
    deprecated: bool = False
    deprecation_message: Optional[str] = None
    # Recommended replacement model type when deprecated (e.g. "arima_reg").
    replaced_by: Optional[str] = None


# Model definitions registry
MODEL_DEFINITIONS: Dict[str, ModelDefinition] = {
    "linear_reg": ModelDefinition(
        type="linear_reg",
        category="Linear & GLM",
        description="Linear regression model",
        icon="📈",
        engines=["sklearn", "statsmodels", "pymc", "pymc_hierarchical"],
        default_engine="sklearn",
        params=[
            ParamDefinition(
                name="penalty", type="float", default=None, min=0, max=10, tunable=True, scale="log"
            ),
            ParamDefinition(
                name="mixture",
                type="float",
                default=None,
                min=0,
                max=1,
                tunable=True,
                description="0 = Ridge, 1 = Lasso",
            ),
        ],
    ),
    "poisson_reg": ModelDefinition(
        type="poisson_reg",
        category="Linear & GLM",
        description="GLM with Poisson distribution for count data",
        icon="📊",
        engines=["statsmodels"],
        default_engine="statsmodels",
        params=[
            ParamDefinition(
                name="penalty", type="float", default=0, min=0, max=10, tunable=True, scale="log"
            ),
            ParamDefinition(
                name="mixture",
                type="float",
                default=0,
                min=0,
                max=1,
                description="0 = Ridge, 1 = Lasso",
            ),
        ],
    ),
    "zero_inflated_reg": ModelDefinition(
        type="zero_inflated_reg",
        category="Linear & GLM",
        description="Zero-inflated Poisson or negative binomial for counts with extra zeros",
        icon="0️⃣",
        engines=["statsmodels"],
        default_engine="statsmodels",
        params=[
            ParamDefinition(
                name="dist",
                type="select",
                default="poisson",
                options=["poisson", "negbin"],
            ),
            ParamDefinition(
                name="inflation",
                type="select",
                default="logit",
                options=["logit", "probit"],
            ),
        ],
    ),
    "hurdle_reg": ModelDefinition(
        type="hurdle_reg",
        category="Linear & GLM",
        description="Hurdle count model with a separate zero process",
        icon="🚧",
        engines=["statsmodels"],
        default_engine="statsmodels",
        params=[
            ParamDefinition(
                name="dist",
                type="select",
                default="poisson",
                options=["poisson", "negbin"],
            ),
            ParamDefinition(
                name="zerodist",
                type="select",
                default="poisson",
                options=["poisson", "negbin"],
            ),
        ],
    ),
    "gen_additive_mod": ModelDefinition(
        type="gen_additive_mod",
        category="Linear & GLM",
        description="Generalized Additive Model",
        icon="📈",
        engines=["pygam", "pymc"],
        default_engine="pygam",
        params=[
            ParamDefinition(
                name="adjust_deg_free", type="integer", default=None, min=1, max=20, tunable=True
            ),
            ParamDefinition(name="select_features", type="boolean", default=False),
        ],
    ),
    "boost_tree": ModelDefinition(
        type="boost_tree",
        category="Gradient Boosting",
        description="Gradient boosted decision trees (supports quantile regression with XGBoost/LightGBM/CatBoost)",
        icon="🚀",
        engines=["xgboost", "lightgbm", "catboost", "hist_gradient"],
        default_engine="xgboost",
        params=[
            ParamDefinition(
                name="trees", type="integer", default=None, min=1, max=5000, tunable=True
            ),
            ParamDefinition(
                name="tree_depth", type="integer", default=None, min=1, max=20, tunable=True
            ),
            ParamDefinition(
                name="learn_rate",
                type="float",
                default=None,
                min=0.001,
                max=1.0,
                tunable=True,
                scale="log",
            ),
            ParamDefinition(
                name="min_n", type="integer", default=None, min=1, max=100, tunable=True
            ),
            ParamDefinition(
                name="loss_reduction",
                type="float",
                default=None,
                min=0,
                max=10,
                unsupported_engines=["catboost"],
            ),
            ParamDefinition(name="sample_size", type="float", default=None, min=0.1, max=1.0),
            ParamDefinition(
                name="mtry", type="integer", default=None, min=1, max=100, tunable=True
            ),
            ParamDefinition(
                name="stop_iter",
                type="integer",
                default=None,
                min=0,
                max=100,
                tunable=True,
                description="Early stopping rounds; 0 = no early stopping",
            ),
            ParamDefinition(
                name="reg_alpha",
                type="float",
                default=None,
                min=0,
                max=100,
                tunable=True,
                scale="log",
                unsupported_engines=["catboost"],
                description="L1 regularization (not supported by CatBoost)",
            ),
            ParamDefinition(
                name="quantile",
                type="float",
                default=None,
                min=0,
                max=1,
                description="For quantile regression (single quantile)",
            ),
            ParamDefinition(
                name="quantiles",
                type="string",
                default=None,
                description="Comma-separated quantiles e.g. 0.1,0.5,0.9",
            ),
            ParamDefinition(
                name="mode",
                type="select",
                default=None,
                options=["regression", "quantile regression"],
                unsupported_engines=["hist_gradient"],
                description="Leave blank for ordinary regression. Quantile regression fits one model per level on LightGBM, XGBoost, and CatBoost.",
            ),
            ParamDefinition(
                name="quantile_levels",
                type="string",
                default=None,
                unsupported_engines=["hist_gradient"],
                description="Comma-separated levels for quantile regression mode, e.g. 0.1,0.5,0.9.",
            ),
        ],
    ),
    "rand_forest": ModelDefinition(
        type="rand_forest",
        category="Tree-Based",
        description="Random forest ensemble",
        icon="🌲",
        engines=["sklearn"],
        default_engine="sklearn",
        params=[
            ParamDefinition(
                name="trees", type="integer", default=None, min=1, max=2000, tunable=True
            ),
            ParamDefinition(
                name="mtry", type="integer", default=None, min=1, max=100, tunable=True
            ),
            ParamDefinition(
                name="min_n", type="integer", default=None, min=1, max=100, tunable=True
            ),
        ],
    ),
    "decision_tree": ModelDefinition(
        type="decision_tree",
        category="Tree-Based",
        description="Single decision tree",
        icon="🌳",
        engines=["sklearn"],
        default_engine="sklearn",
        params=[
            ParamDefinition(
                name="tree_depth", type="integer", default=None, min=1, max=30, tunable=True
            ),
            ParamDefinition(
                name="min_n", type="integer", default=None, min=1, max=100, tunable=True
            ),
            ParamDefinition(
                name="cost_complexity", type="float", default=None, min=0, max=0.5, tunable=True
            ),
        ],
    ),
    "bag_tree": ModelDefinition(
        type="bag_tree",
        category="Tree-Based",
        description="Bootstrap aggregated decision trees",
        icon="🌲",
        engines=["sklearn"],
        default_engine="sklearn",
        params=[
            ParamDefinition(
                name="trees", type="integer", default=None, min=10, max=500, tunable=True
            ),
            ParamDefinition(
                name="min_n", type="integer", default=None, min=1, max=100, tunable=True
            ),
            ParamDefinition(
                name="cost_complexity",
                type="float",
                default=None,
                min=0,
                max=1,
                tunable=True,
                scale="log",
            ),
            ParamDefinition(
                name="tree_depth", type="integer", default=None, min=1, max=50, tunable=True
            ),
        ],
    ),
    "svm_rbf": ModelDefinition(
        type="svm_rbf",
        category="SVM",
        description="Support vector machine with RBF kernel",
        icon="⭕",
        engines=["sklearn"],
        default_engine="sklearn",
        params=[
            ParamDefinition(
                name="cost",
                type="float",
                default=None,
                min=0.001,
                max=1000,
                tunable=True,
                scale="log",
            ),
            ParamDefinition(
                name="rbf_sigma",
                type="float",
                default=1.0,
                min=0.001,
                max=100,
                tunable=True,
                scale="log",
            ),
            ParamDefinition(name="margin", type="float", default=0.1, min=0, max=1),
        ],
    ),
    "svm_linear": ModelDefinition(
        type="svm_linear",
        category="SVM",
        description="Support vector machine with linear kernel",
        icon="➖",
        engines=["sklearn"],
        default_engine="sklearn",
        params=[
            ParamDefinition(
                name="cost",
                type="float",
                default=None,
                min=0.001,
                max=1000,
                tunable=True,
                scale="log",
            ),
            ParamDefinition(name="margin", type="float", default=0.1, min=0, max=1),
        ],
    ),
    "svm_poly": ModelDefinition(
        type="svm_poly",
        category="SVM",
        description="Support vector machine with polynomial kernel",
        icon="〰️",
        engines=["sklearn"],
        default_engine="sklearn",
        params=[
            ParamDefinition(
                name="cost",
                type="float",
                default=None,
                min=0.001,
                max=1000,
                tunable=True,
                scale="log",
            ),
            ParamDefinition(
                name="degree", type="integer", default=None, min=1, max=10, tunable=True
            ),
            ParamDefinition(
                name="scale_factor",
                type="float",
                default=None,
                min=0.001,
                max=10,
                tunable=True,
                scale="log",
            ),
            ParamDefinition(name="margin", type="float", default=0.1, min=0, max=1, tunable=True),
        ],
    ),
    "nearest_neighbor": ModelDefinition(
        type="nearest_neighbor",
        category="Instance-Based",
        description="K-nearest neighbors",
        icon="📍",
        engines=["sklearn"],
        default_engine="sklearn",
        params=[
            ParamDefinition(
                name="neighbors", type="integer", default=None, min=1, max=100, tunable=True
            ),
            ParamDefinition(
                name="weight_func",
                type="select",
                default="uniform",
                options=["uniform", "distance"],
            ),
            ParamDefinition(name="dist_power", type="integer", default=2, min=1, max=5),
        ],
    ),
    "mars": ModelDefinition(
        type="mars",
        category="Instance-Based",
        description="Multivariate Adaptive Regression Splines",
        icon="📐",
        engines=["pyearth", "pymc"],
        default_engine="pyearth",
        params=[
            ParamDefinition(
                name="num_terms", type="integer", default=None, min=1, max=100, tunable=True
            ),
            ParamDefinition(
                name="prod_degree", type="integer", default=None, min=1, max=3, tunable=True
            ),
        ],
    ),
    "mlp": ModelDefinition(
        type="mlp",
        category="Neural Networks",
        description="Multi-layer perceptron",
        icon="🧠",
        engines=["sklearn"],
        default_engine="sklearn",
        params=[
            ParamDefinition(
                name="hidden_units", type="integer", default=None, min=1, max=1000, tunable=True
            ),
            ParamDefinition(
                name="penalty", type="float", default=None, min=0, max=1, tunable=True, scale="log"
            ),
            ParamDefinition(
                name="epochs", type="integer", default=None, min=10, max=1000, tunable=True
            ),
            ParamDefinition(
                name="learn_rate",
                type="float",
                default=None,
                min=0.0001,
                max=0.1,
                tunable=True,
                scale="log",
            ),
            ParamDefinition(
                name="activation",
                type="select",
                default="relu",
                options=["relu", "tanh", "logistic"],
            ),
        ],
    ),
    "arima_reg": ModelDefinition(
        type="arima_reg",
        category="Time Series",
        description="ARIMA regression model",
        icon="📉",
        engines=["statsmodels", "auto_arima", "statsforecast", "pymc"],
        default_engine="auto_arima",
        params=[
            ParamDefinition(
                name="non_seasonal_ar", type="integer", default=None, min=0, max=10, tunable=True
            ),
            ParamDefinition(
                name="non_seasonal_differences", type="integer", default=0, min=0, max=2
            ),
            ParamDefinition(
                name="non_seasonal_ma", type="integer", default=None, min=0, max=10, tunable=True
            ),
            ParamDefinition(
                name="seasonal_ar", type="integer", default=0, min=0, max=5, tunable=True
            ),
            ParamDefinition(name="seasonal_differences", type="integer", default=0, min=0, max=2),
            ParamDefinition(
                name="seasonal_ma", type="integer", default=0, min=0, max=5, tunable=True
            ),
            ParamDefinition(
                name="seasonal_period",
                type="integer",
                default=1,
                min=1,
                max=365,
                description="1 = no seasonality",
            ),
        ],
    ),
    "dynamic_reg": ModelDefinition(
        type="dynamic_reg",
        category="Time Series",
        description="Dynamic Linear Model: time-varying-coefficient Bayesian regression (PyMC)",
        icon="📈",
        engines=["pymc"],
        default_engine="pymc",
        params=[
            ParamDefinition(
                name="prior_coef_drift",
                type="string",
                default="half_cauchy(0.1)",
                description="Prior on random-walk innovation SD for each coefficient",
            ),
            ParamDefinition(
                name="prior_sigma",
                type="string",
                default="half_cauchy(2.5)",
                description="Prior on observation noise SD",
            ),
            ParamDefinition(
                name="prior_level_drift",
                type="string",
                default=None,
                description="Level-state innovation SD prior when trend is on",
            ),
            ParamDefinition(
                name="prior_trend_drift",
                type="string",
                default=None,
                description="Slope-state innovation SD prior",
            ),
            ParamDefinition(
                name="prior_seasonal_drift",
                type="string",
                default=None,
                description="Seasonal-state innovation SD prior",
            ),
            ParamDefinition(
                name="trend",
                type="boolean",
                default=False,
                description="Add a local linear trend state (level gains its own drifting slope)",
            ),
            ParamDefinition(
                name="damped_trend",
                type="boolean",
                default=False,
                description="Damp the trend state (requires Trend); estimates phi_trend",
            ),
            ParamDefinition(
                name="seasonal",
                type="boolean",
                default=False,
                description="Add a time-varying seasonal state (requires Seasonal Period)",
            ),
            ParamDefinition(
                name="seasonal_period",
                type="integer",
                default=None,
                min=2,
                max=365,
                description="Steps per seasonal cycle; required when Seasonal is on",
            ),
            ParamDefinition(name="draws", type="integer", default=1000, min=500, max=10000),
            ParamDefinition(name="chains", type="integer", default=4, min=1, max=8),
            ParamDefinition(name="tune", type="integer", default=1000, min=500, max=5000),
            ParamDefinition(name="target_accept", type="float", default=0.95, min=0.5, max=1.0),
        ],
    ),
    "prophet_reg": ModelDefinition(
        type="prophet_reg",
        category="Time Series",
        description="Facebook Prophet forecasting model",
        icon="🔮",
        engines=["prophet"],
        default_engine="prophet",
        params=[
            ParamDefinition(
                name="growth",
                type="select",
                default="linear",
                options=["linear", "logistic", "flat"],
            ),
            ParamDefinition(
                name="cap",
                type="float",
                default=None,
                min=0,
                description="Carrying capacity for logistic growth (required when growth is logistic)",
            ),
            ParamDefinition(
                name="floor",
                type="float",
                default=None,
                min=0,
                description="Floor for logistic growth (optional)",
            ),
            ParamDefinition(
                name="n_changepoints", type="integer", default=None, min=0, max=100, tunable=True
            ),
            ParamDefinition(name="changepoint_range", type="float", default=None, min=0.0, max=1.0),
            ParamDefinition(
                name="seasonality_prior_scale",
                type="float",
                default=None,
                min=0.1,
                max=100,
                tunable=True,
                scale="log",
            ),
            ParamDefinition(
                name="changepoint_prior_scale",
                type="float",
                default=None,
                min=0.001,
                max=0.5,
                tunable=True,
                scale="log",
            ),
            ParamDefinition(
                name="seasonality_mode",
                type="select",
                default="additive",
                options=["additive", "multiplicative"],
            ),
        ],
    ),
    "exp_smoothing": ModelDefinition(
        type="exp_smoothing",
        category="Time Series",
        description="Exponential smoothing (ETS)",
        icon="📊",
        engines=["statsmodels", "pymc"],
        default_engine="statsmodels",
        params=[
            ParamDefinition(
                name="error",
                type="select",
                default="additive",
                options=["additive", "multiplicative"],
            ),
            # M-D1: 'none' dropped from options; use Python None via default=None
            # (workflow_executor.py coerces missing/None already).
            ParamDefinition(
                name="trend", type="select", default=None, options=["additive", "multiplicative"]
            ),
            ParamDefinition(
                name="season", type="select", default=None, options=["additive", "multiplicative"]
            ),
            ParamDefinition(name="damping", type="boolean", default=False),
            ParamDefinition(name="seasonal_period", type="integer", default=12, min=2, max=365),
        ],
    ),
    "seasonal_reg": ModelDefinition(
        type="seasonal_reg",
        category="Time Series",
        description="STL decomposition-based forecasting with multi-season support",
        icon="🌊",
        engines=["statsmodels"],
        default_engine="statsmodels",
        params=[
            ParamDefinition(
                name="seasonal_period_1",
                type="integer",
                default=None,
                min=2,
                max=365,
                description="Primary seasonal period (required)",
            ),
            ParamDefinition(
                name="seasonal_period_2",
                type="integer",
                default=None,
                min=2,
                max=365,
                description="Secondary seasonal period (optional)",
            ),
            ParamDefinition(
                name="seasonal_period_3",
                type="integer",
                default=None,
                min=2,
                max=365,
                description="Tertiary seasonal period (optional)",
            ),
        ],
    ),
    "varmax_reg": ModelDefinition(
        type="varmax_reg",
        category="Time Series",
        description="Vector ARMA with exogenous variables (multivariate)",
        icon="📈",
        engines=["statsmodels"],
        default_engine="statsmodels",
        params=[
            ParamDefinition(
                name="non_seasonal_ar", type="integer", default=None, min=0, max=10, tunable=True
            ),
            ParamDefinition(
                name="non_seasonal_ma", type="integer", default=None, min=0, max=10, tunable=True
            ),
            ParamDefinition(
                name="trend", type="select", default="c", options=["c", "ct", "ctt", "n"]
            ),
        ],
    ),
    "vecm_reg": ModelDefinition(
        type="vecm_reg",
        category="Time Series",
        description="Vector error-correction model for cointegrated series",
        icon="📈",
        engines=["statsmodels"],
        default_engine="statsmodels",
        params=[
            ParamDefinition(name="k_ar_diff", type="integer", default=1, min=0, max=6),
            ParamDefinition(name="coint_rank", type="integer", default=1, min=1, max=6),
            ParamDefinition(
                name="deterministic",
                type="select",
                default="n",
                options=["n", "co", "ci", "lo", "li"],
            ),
        ],
    ),
    "dynamic_factor_reg": ModelDefinition(
        type="dynamic_factor_reg",
        category="Time Series",
        description="Dynamic factor model for a small panel of series",
        icon="📉",
        engines=["statsmodels"],
        default_engine="statsmodels",
        params=[
            ParamDefinition(name="k_factors", type="integer", default=1, min=1, max=5),
            ParamDefinition(name="factor_order", type="integer", default=1, min=1, max=5),
            ParamDefinition(name="error_order", type="integer", default=0, min=0, max=4),
        ],
    ),
    "nnetar_reg": ModelDefinition(
        type="nnetar_reg",
        category="Time Series",
        description="Neural network autoregression (sklearn MLP on lags)",
        icon="🧠",
        engines=["sklearn"],
        default_engine="sklearn",
        params=[
            ParamDefinition(name="non_seasonal_ar", type="integer", default=2, min=1, max=30),
            ParamDefinition(name="seasonal_period", type="integer", default=0, min=0, max=366),
            ParamDefinition(name="seasonal_ar", type="integer", default=1, min=0, max=6),
            ParamDefinition(name="hidden_units", type="integer", default=2, min=1, max=32),
            ParamDefinition(name="decay", type="float", default=0.1, min=0, max=10),
            ParamDefinition(name="repeats", type="integer", default=1, min=1, max=10),
        ],
    ),
    "temporal_hierarchy": ModelDefinition(
        type="temporal_hierarchy",
        category="Time Series",
        description="Two-level temporal hierarchy (seasonal naive, bottom-up or average)",
        icon="🗓️",
        engines=["parsnip"],
        default_engine="parsnip",
        params=[
            ParamDefinition(name="seasonal_period", type="integer", default=12, min=2, max=366),
            ParamDefinition(name="agg_period", type="integer", default=3, min=2, max=120),
            ParamDefinition(
                name="method",
                type="select",
                default="bottom_up",
                options=["bottom_up", "average"],
            ),
        ],
    ),
    "neural_prophet_reg": ModelDefinition(
        type="neural_prophet_reg",
        category="Time Series",
        description="AR-Net deep learning time series forecasting",
        icon="🧠",
        engines=["neuralprophet"],
        default_engine="neuralprophet",
        params=[
            ParamDefinition(
                name="growth",
                type="select",
                default="linear",
                options=["linear", "logistic", "flat"],
            ),
            ParamDefinition(
                name="n_changepoints", type="integer", default=None, min=0, max=100, tunable=True
            ),
            ParamDefinition(
                name="changepoints_range", type="float", default=0.8, min=0, max=1, tunable=True
            ),
            ParamDefinition(
                name="seasonality_mode",
                type="select",
                default="additive",
                options=["additive", "multiplicative"],
            ),
            ParamDefinition(
                name="epochs", type="integer", default=None, min=10, max=1000, tunable=True
            ),
            ParamDefinition(
                name="learning_rate",
                type="float",
                default=0.1,
                min=0.0001,
                max=1,
                tunable=True,
                scale="log",
            ),
            ParamDefinition(name="n_lags", type="integer", default=0, min=0, max=365, tunable=True),
        ],
    ),
    "tbats_reg": ModelDefinition(
        type="tbats_reg",
        category="Time Series",
        description="TBATS: Trigonometric seasonality, Box-Cox, ARMA errors, Trend, Seasonal",
        icon="📊",
        engines=["statsforecast"],
        default_engine="statsforecast",
        params=[
            # 04-H1: factory param is seasonal_period (was seasonal_periods,
            # which raised TypeError in the tbats_reg factory).
            ParamDefinition(name="seasonal_period", type="integer", default=12, min=1, max=365),
            ParamDefinition(name="use_box_cox", type="boolean", default=True),
            ParamDefinition(name="use_trend", type="boolean", default=True),
            ParamDefinition(name="use_arma_errors", type="boolean", default=True),
        ],
    ),
    "adam_reg": ModelDefinition(
        type="adam_reg",
        category="Time Series",
        description="ADAM: joint ETS + ARIMA + regression state-space model with a selectable error distribution",
        icon="📊",
        engines=["smooth"],
        default_engine="smooth",
        params=[
            # error/trend/season/distribution ARE adam_reg() factory kwargs.
            # 'auto' maps to ADAM's "Z" (select by information criterion).
            # ADAM has no "none" error component, so it is not offered here.
            ParamDefinition(
                name="error",
                type="select",
                default="auto",
                options=["auto", "additive", "multiplicative"],
                description="ETS error component ('auto' = selected by IC)",
            ),
            ParamDefinition(
                name="trend",
                type="select",
                default="auto",
                options=[
                    "auto",
                    "none",
                    "additive",
                    "multiplicative",
                    "damped_additive",
                    "damped_multiplicative",
                    "damped",
                ],
                description="ETS trend component ('auto' = selected by IC)",
            ),
            ParamDefinition(
                name="season",
                type="select",
                default="auto",
                options=["auto", "none", "additive", "multiplicative"],
                description="ETS seasonal component ('auto' = selected by IC)",
            ),
            ParamDefinition(
                name="distribution",
                type="select",
                default="default",
                options=[
                    "default",
                    "normal",
                    "laplace",
                    "s",
                    "gnorm",
                    "lognormal",
                    "inverse_gaussian",
                    "gamma",
                ],
                description=(
                    "Error distribution the likelihood is maximised under — also "
                    "determines the prediction intervals. Heavy-tailed (laplace/s) "
                    "for outlier-prone series; positive-support (gamma/lognormal/"
                    "inverse_gaussian) for strictly positive data."
                ),
            ),
            # The ARIMA component estimated JOINTLY with the ETS states. The
            # factory takes a single `orders` dict, so the executor folds these
            # three ints into {"ar": .., "i": .., "ma": ..} (catalog_params.py).
            # Names mirror arima_reg's for UI consistency.
            ParamDefinition(
                name="non_seasonal_ar",
                type="integer",
                default=0,
                min=0,
                max=5,
                tunable=True,
                description="ARIMA AR order (p) fitted jointly with the ETS states",
            ),
            ParamDefinition(
                name="non_seasonal_differences",
                type="integer",
                default=0,
                min=0,
                max=2,
                tunable=True,
                description="ARIMA differencing order (d)",
            ),
            ParamDefinition(
                name="non_seasonal_ma",
                type="integer",
                default=0,
                min=0,
                max=5,
                tunable=True,
                description="ARIMA MA order (q)",
            ),
            # seasonal_period / ic are ENGINE-only (read from spec.args by the
            # smooth engine) — routed via ENGINE_EXTRA_ARGS, not factory kwargs.
            ParamDefinition(
                name="seasonal_period",
                type="integer",
                default=None,
                min=1,
                max=365,
                description="ADAM lags; blank = inferred from the date column frequency",
            ),
            ParamDefinition(
                name="ic",
                type="select",
                default="AICc",
                options=["AIC", "AICc", "BIC", "BICc"],
                description="Information criterion used for component selection",
            ),
        ],
    ),
    "theta_reg": ModelDefinition(
        type="theta_reg",
        category="Time Series",
        description="Theta method for time series forecasting",
        icon="📐",
        engines=["statsforecast"],
        default_engine="statsforecast",
        params=[
            # 04-H1: `theta` removed — the theta_reg factory/engine has no
            # theta knob (it raised TypeError).
            ParamDefinition(
                name="decomposition_type",
                type="select",
                default="multiplicative",
                options=["additive", "multiplicative"],
            ),
            ParamDefinition(name="seasonal_period", type="integer", default=1, min=1, max=365),
        ],
    ),
    "croston_reg": ModelDefinition(
        type="croston_reg",
        category="Time Series",
        description="Croston method for intermittent demand forecasting",
        icon="📉",
        engines=["statsforecast"],
        default_engine="statsforecast",
        params=[
            ParamDefinition(
                name="method",
                type="select",
                default="classic",
                options=["classic", "optimized", "sba", "tsb"],
            ),
            ParamDefinition(
                name="alpha",
                type="float",
                default=None,
                min=0.01,
                max=1.0,
                description="SES smoothing in (0, 1]; ignored when method is optimized",
            ),
        ],
    ),
    "arima_boost": ModelDefinition(
        type="arima_boost",
        category="Hybrid",
        description="ARIMA + gradient boosting (XGBoost/LightGBM/CatBoost) hybrid model",
        icon="📈🚀",
        # 04-M1: hybrid_auto_arima_xgboost added — it is registered in
        # py_parsnip and is the frontend's recommended default engine;
        # /models/validate used to reject it.
        # Gap 6: LightGBM / CatBoost residual boosters (manual + auto ARIMA).
        engines=[
            "hybrid_arima_xgboost",
            "hybrid_auto_arima_xgboost",
            "hybrid_arima_lightgbm",
            "hybrid_auto_arima_lightgbm",
            "hybrid_arima_catboost",
            "hybrid_auto_arima_catboost",
        ],
        default_engine="hybrid_auto_arima_xgboost",
        params=[
            ParamDefinition(name="seasonal_period", type="integer", default=1, min=1, max=365),
            ParamDefinition(name="non_seasonal_ar", type="integer", default=1, min=0, max=10),
            ParamDefinition(
                name="trees", type="integer", default=None, min=1, max=2000, tunable=True
            ),
            ParamDefinition(
                name="learn_rate",
                type="float",
                default=None,
                min=0.001,
                max=1.0,
                tunable=True,
                scale="log",
            ),
        ],
    ),
    "prophet_boost": ModelDefinition(
        type="prophet_boost",
        category="Hybrid Time Series",
        description="Prophet + gradient boosting (XGBoost/LightGBM/CatBoost) hybrid model",
        icon="🔮🚀",
        engines=["hybrid_prophet_xgboost", "hybrid_prophet_lightgbm", "hybrid_prophet_catboost"],
        default_engine="hybrid_prophet_xgboost",
        params=[
            ParamDefinition(
                name="n_changepoints", type="integer", default=None, min=0, max=100, tunable=True
            ),
            ParamDefinition(
                name="seasonality_prior_scale",
                type="float",
                default=None,
                min=0.1,
                max=100,
                tunable=True,
                scale="log",
            ),
            ParamDefinition(
                name="trees", type="integer", default=None, min=1, max=2000, tunable=True
            ),
            ParamDefinition(
                name="learn_rate",
                type="float",
                default=None,
                min=0.001,
                max=1.0,
                tunable=True,
                scale="log",
            ),
            ParamDefinition(
                name="tree_depth", type="integer", default=None, min=1, max=20, tunable=True
            ),
        ],
    ),
    "lm_boost": ModelDefinition(
        type="lm_boost",
        category="Hybrid",
        description="Linear Regression + Gradient Boosting hybrid (linear + non-linear residuals)",
        icon="📈🚀",
        engines=["hybrid_lm_xgboost", "hybrid_lm_lightgbm", "hybrid_lm_catboost"],
        default_engine="hybrid_lm_xgboost",
        params=[
            ParamDefinition(
                name="penalty",
                type="float",
                default=None,
                min=0,
                max=10,
                tunable=True,
                scale="log",
                description="Regularization penalty (None/0=OLS, >0=Ridge/Lasso/ElasticNet)",
            ),
            ParamDefinition(
                name="mixture",
                type="float",
                default=None,
                min=0,
                max=1,
                tunable=True,
                description="L1/L2 mix (0=Ridge, 1=Lasso, between=ElasticNet)",
            ),
            ParamDefinition(name="intercept", type="boolean", default=True),
            ParamDefinition(
                name="trees", type="integer", default=None, min=1, max=2000, tunable=True
            ),
            ParamDefinition(
                name="tree_depth", type="integer", default=None, min=1, max=20, tunable=True
            ),
            ParamDefinition(
                name="learn_rate",
                type="float",
                default=None,
                min=0.001,
                max=1.0,
                tunable=True,
                scale="log",
            ),
            ParamDefinition(
                name="min_n", type="integer", default=None, min=1, max=100, tunable=True
            ),
            ParamDefinition(
                name="sample_size", type="float", default=None, min=0.1, max=1.0, tunable=True
            ),
            ParamDefinition(
                name="mtry", type="float", default=None, min=0.1, max=1.0, tunable=True
            ),
            ParamDefinition(
                name="stop_iter",
                type="integer",
                default=None,
                min=1,
                max=100,
                description="Early stopping rounds",
            ),
        ],
    ),
    "ets_boost": ModelDefinition(
        type="ets_boost",
        category="Hybrid",
        description="ETS + XGBoost hybrid (exponential smoothing + non-linear residuals)",
        icon="📈🚀",
        engines=["hybrid_ets_xgboost"],
        default_engine="hybrid_ets_xgboost",
        params=[
            ParamDefinition(
                name="trend",
                type="select",
                default="none",
                options=["none", "additive", "multiplicative"],
                description="ETS trend component",
            ),
            ParamDefinition(
                name="season",
                type="select",
                default="none",
                options=["none", "additive", "multiplicative"],
                description="ETS seasonal component",
            ),
            ParamDefinition(
                name="damping",
                type="boolean",
                default=False,
                description="Damped trend (requires trend)",
            ),
            ParamDefinition(
                name="smooth_level",
                type="float",
                default=None,
                min=0,
                max=1,
                description="Alpha smoothing for level (None=auto)",
            ),
            ParamDefinition(
                name="smooth_trend",
                type="float",
                default=None,
                min=0,
                max=1,
                description="Beta smoothing for trend (None=auto)",
            ),
            ParamDefinition(
                name="smooth_seasonal",
                type="float",
                default=None,
                min=0,
                max=1,
                description="Gamma smoothing for seasonal (None=auto)",
            ),
            ParamDefinition(
                name="season_period",
                type="integer",
                default=None,
                min=2,
                max=365,
                description="Seasonal period (required when season is set)",
            ),
            ParamDefinition(
                name="trees", type="integer", default=None, min=1, max=2000, tunable=True
            ),
            ParamDefinition(
                name="tree_depth", type="integer", default=None, min=1, max=20, tunable=True
            ),
            ParamDefinition(
                name="learn_rate",
                type="float",
                default=None,
                min=0.001,
                max=1.0,
                tunable=True,
                scale="log",
            ),
            ParamDefinition(
                name="min_n", type="integer", default=None, min=1, max=100, tunable=True
            ),
            ParamDefinition(
                name="sample_size", type="float", default=None, min=0.1, max=1.0, tunable=True
            ),
            ParamDefinition(
                name="mtry", type="float", default=None, min=0.1, max=1.0, tunable=True
            ),
            ParamDefinition(
                name="stop_iter",
                type="integer",
                default=None,
                min=1,
                max=100,
                description="Early stopping rounds",
            ),
        ],
    ),
    "lm_gam": ModelDefinition(
        type="lm_gam",
        category="Hybrid",
        description="Linear Model + GAM residuals (interpretable linear structure with smooth non-linear correction)",
        icon="📐📈",
        engines=["hybrid_lm_gam"],
        default_engine="hybrid_lm_gam",
        params=[
            ParamDefinition(
                name="penalty",
                type="float",
                default=0,
                min=0,
                max=10,
                tunable=True,
                scale="log",
                description="0=OLS, >0 activates Ridge/Lasso/ElasticNet",
            ),
            ParamDefinition(
                name="mixture",
                type="float",
                default=0,
                min=0,
                max=1,
                tunable=True,
                description="0=Ridge, 1=Lasso, between=ElasticNet",
            ),
            ParamDefinition(
                name="intercept",
                type="boolean",
                default=True,
                description="Fit intercept in linear stage",
            ),
            ParamDefinition(
                name="n_splines",
                type="integer",
                default=10,
                min=4,
                max=50,
                tunable=True,
                description="Spline basis functions per predictor in GAM stage",
            ),
            ParamDefinition(
                name="select_splines",
                type="boolean",
                default=False,
                description="Auto-tune GAM lambda regularization via gridsearch",
            ),
        ],
    ),
    "gam_boost": ModelDefinition(
        type="gam_boost",
        category="Hybrid",
        description="GAM + XGBoost hybrid (smooth splines + non-linear residuals)",
        icon="📈🚀",
        engines=["hybrid_gam_xgboost"],
        default_engine="hybrid_gam_xgboost",
        params=[
            ParamDefinition(
                name="select_splines",
                type="boolean",
                default=False,
                description="Enable spline regularization via gridsearch",
            ),
            ParamDefinition(
                name="adjust_deg_free",
                type="float",
                default=10,
                min=2,
                max=50,
                description="Number of splines per term (controls smoothness)",
            ),
            ParamDefinition(
                name="trees", type="integer", default=None, min=1, max=2000, tunable=True
            ),
            ParamDefinition(
                name="tree_depth", type="integer", default=None, min=1, max=20, tunable=True
            ),
            ParamDefinition(
                name="learn_rate",
                type="float",
                default=None,
                min=0.001,
                max=1.0,
                tunable=True,
                scale="log",
            ),
            ParamDefinition(
                name="min_n", type="integer", default=None, min=1, max=100, tunable=True
            ),
            ParamDefinition(
                name="sample_size", type="float", default=None, min=0.1, max=1.0, tunable=True
            ),
            ParamDefinition(
                name="mtry", type="float", default=None, min=0.1, max=1.0, tunable=True
            ),
            ParamDefinition(
                name="stop_iter",
                type="integer",
                default=None,
                min=1,
                max=100,
                description="Early stopping rounds",
            ),
        ],
    ),
    "stl_boost": ModelDefinition(
        type="stl_boost",
        category="Hybrid",
        description="STL + XGBoost hybrid (seasonal decomposition + non-linear residuals)",
        icon="📈🚀",
        engines=["hybrid_stl_xgboost"],
        default_engine="hybrid_stl_xgboost",
        params=[
            ParamDefinition(
                name="season_period",
                type="integer",
                default=12,
                min=2,
                max=365,
                description="Seasonal period (e.g. 12=monthly, 7=daily)",
            ),
            ParamDefinition(
                name="trend_deg",
                type="integer",
                default=1,
                min=0,
                max=1,
                description="Trend polynomial degree (0=constant, 1=linear)",
            ),
            ParamDefinition(
                name="seasonal_deg",
                type="integer",
                default=1,
                min=0,
                max=1,
                description="Seasonal polynomial degree (0=constant, 1=linear)",
            ),
            ParamDefinition(
                name="robust",
                type="boolean",
                default=False,
                description="Robust LOESS fitting (down-weights outliers)",
            ),
            ParamDefinition(
                name="trees", type="integer", default=None, min=1, max=2000, tunable=True
            ),
            ParamDefinition(
                name="tree_depth", type="integer", default=None, min=1, max=20, tunable=True
            ),
            ParamDefinition(
                name="learn_rate",
                type="float",
                default=None,
                min=0.001,
                max=1.0,
                tunable=True,
                scale="log",
            ),
            ParamDefinition(
                name="min_n", type="integer", default=None, min=1, max=100, tunable=True
            ),
            ParamDefinition(
                name="sample_size", type="float", default=None, min=0.1, max=1.0, tunable=True
            ),
            ParamDefinition(
                name="mtry", type="float", default=None, min=0.1, max=1.0, tunable=True
            ),
            ParamDefinition(
                name="stop_iter",
                type="integer",
                default=None,
                min=1,
                max=100,
                description="Early stopping rounds",
            ),
        ],
    ),
    "hybrid_model": ModelDefinition(
        type="hybrid_model",
        category="Hybrid",
        description="Combine any two models (residual/weighted/split)",
        icon="🔀",
        engines=["generic_hybrid"],
        default_engine="generic_hybrid",
        params=[
            ParamDefinition(
                name="model1",
                type="string",
                default=None,
                description="Type name of first model (e.g. prophet_reg)",
            ),
            ParamDefinition(
                name="model2",
                type="string",
                default=None,
                description="Type name of second model (e.g. boost_tree)",
            ),
            ParamDefinition(
                name="strategy",
                type="select",
                default="residual",
                options=["residual", "weighted", "split"],
            ),
            ParamDefinition(
                name="weight1",
                type="float",
                default=0.5,
                min=0,
                max=1,
                description="Weight for model 1 (weighted strategy)",
            ),
            ParamDefinition(
                name="weight2",
                type="float",
                default=0.5,
                min=0,
                max=1,
                description="Weight for model 2 (weighted strategy)",
            ),
            ParamDefinition(
                name="split_point",
                type="integer",
                default=None,
                description="Row index for train/test split (split strategy)",
            ),
            ParamDefinition(name="blend_predictions", type="boolean", default=True),
        ],
    ),
    "null_model": ModelDefinition(
        type="null_model",
        category="Baseline",
        description="Baseline model predicting mean/mode",
        icon="📏",
        engines=["parsnip"],
        default_engine="parsnip",
        params=[
            ParamDefinition(
                name="strategy", type="select", default="mean", options=["mean", "mode"]
            ),
        ],
    ),
    "naive_reg": ModelDefinition(
        type="naive_reg",
        category="Time Series Baseline",
        description="Naive forecasting methods (last value, seasonal, drift)",
        icon="🎯",
        engines=["parsnip"],
        default_engine="parsnip",
        params=[
            ParamDefinition(
                name="strategy",
                type="select",
                default="naive",
                options=["naive", "seasonal_naive", "drift", "window"],
            ),
            ParamDefinition(name="seasonal_period", type="integer", default=None, min=1, max=365),
            ParamDefinition(name="window_size", type="integer", default=None, min=1, max=100),
        ],
    ),
    "sarimax_reg": ModelDefinition(
        type="sarimax_reg",
        category="Time Series",
        description="Seasonal ARIMA with exogenous variables",
        icon="📊",
        engines=["statsmodels"],
        default_engine="statsmodels",
        deprecated=True,
        deprecation_message="Deprecated: use arima_reg instead. arima_reg supports all SARIMAX features including seasonal components.",
        replaced_by="arima_reg",
        params=[
            ParamDefinition(name="seasonal_period", type="integer", default=1, min=1, max=365),
            ParamDefinition(
                name="non_seasonal_ar", type="integer", default=1, min=0, max=10, tunable=True
            ),
            ParamDefinition(
                name="non_seasonal_differences", type="integer", default=0, min=0, max=2
            ),
            ParamDefinition(
                name="non_seasonal_ma", type="integer", default=1, min=0, max=10, tunable=True
            ),
            ParamDefinition(
                name="seasonal_ar", type="integer", default=0, min=0, max=5, tunable=True
            ),
            ParamDefinition(name="seasonal_differences", type="integer", default=0, min=0, max=1),
            ParamDefinition(
                name="seasonal_ma", type="integer", default=0, min=0, max=5, tunable=True
            ),
            ParamDefinition(name="with_intercept", type="boolean", default=True),
        ],
    ),
    "recursive_reg": ModelDefinition(
        type="recursive_reg",
        category="Time Series",
        description=(
            "Multi-step forecasting. skforecast is recursive; skforecast_direct is "
            "ForecasterDirect; skforecast_multiseries fits one model across series_col."
        ),
        icon="🔄",
        engines=["skforecast", "skforecast_direct", "skforecast_multiseries"],
        default_engine="skforecast",
        params=[
            ParamDefinition(
                name="lags", type="integer", default=None, min=1, max=365, tunable=True
            ),
            ParamDefinition(name="differentiation", type="integer", default=0, min=0, max=2),
            ParamDefinition(
                name="steps",
                type="integer",
                default=3,
                min=1,
                max=60,
                unsupported_engines=["skforecast", "skforecast_multiseries"],
                description="Horizon trained by the direct engine",
            ),
            ParamDefinition(
                name="series_col",
                type="string",
                default="id",
                unsupported_engines=["skforecast", "skforecast_direct"],
                description="Panel id column for the multi-series engine",
            ),
        ],
    ),
    "window_reg": ModelDefinition(
        type="window_reg",
        category="Time Series",
        description="Direct multi-step forecasting with sliding window",
        icon="🪟",
        engines=["parsnip"],
        default_engine="parsnip",
        params=[
            ParamDefinition(
                name="window_size", type="integer", default=None, min=1, max=365, tunable=True
            ),
            ParamDefinition(
                name="method", type="select", default="mean", options=["mean", "median", "weighted"]
            ),
            ParamDefinition(
                name="weights",
                type="select",
                default="uniform",
                options=["uniform", "exponential", "linear"],
            ),
            ParamDefinition(name="min_periods", type="integer", default=1, min=1, max=100),
        ],
    ),
    "manual_reg": ModelDefinition(
        type="manual_reg",
        category="Special",
        description="Manually specify prediction coefficients",
        icon="✏️",
        engines=["parsnip"],
        default_engine="parsnip",
        params=[
            ParamDefinition(
                name="coefficients",
                type="string",
                default=None,
                description="JSON dict of variable:coefficient pairs",
            ),
            ParamDefinition(name="intercept", type="float", default=0),
        ],
    ),
    "rule_fit": ModelDefinition(
        type="rule_fit",
        category="Special",
        description="Rule ensemble model",
        icon="📋",
        engines=["imodels", "xrf"],
        default_engine="imodels",
        params=[
            ParamDefinition(
                name="max_rules", type="integer", default=None, min=10, max=1000, tunable=True
            ),
            ParamDefinition(
                name="tree_depth", type="integer", default=None, min=2, max=20, tunable=True
            ),
            ParamDefinition(
                name="penalty", type="float", default=None, min=0, max=10, tunable=True, scale="log"
            ),
            ParamDefinition(
                name="tree_generator",
                type="select",
                default="random_forest",
                options=["xgboost", "random_forest"],
            ),
        ],
    ),
    "cubist_rules": ModelDefinition(
        type="cubist_rules",
        category="Special",
        description="Cubist rule-based model trees with committees and neighbour correction (cubist extra)",
        icon="📋",
        engines=["cubist"],
        default_engine="cubist",
        params=[
            ParamDefinition(
                name="committees", type="integer", default=1, min=1, max=100, tunable=True
            ),
            ParamDefinition(
                name="neighbors", type="integer", default=0, min=0, max=9, tunable=True
            ),
            ParamDefinition(
                name="max_rules", type="integer", default=None, min=1, max=1000, tunable=True
            ),
        ],
    ),
    "C5_rules": ModelDefinition(
        type="C5_rules",
        category="Special",
        description="C5-style rule-set classifier with boosting (pure-Python re-implementation, not the C5.0 binary)",
        icon="📋",
        engines=["c5"],
        default_engine="c5",
        params=[
            ParamDefinition(name="trees", type="integer", default=1, min=1, max=100, tunable=True),
            ParamDefinition(name="min_n", type="integer", default=2, min=1, max=100, tunable=True),
        ],
    ),
    "pls": ModelDefinition(
        type="pls",
        category="Special",
        description="Partial Least Squares regression",
        icon="📐",
        engines=["sklearn"],
        default_engine="sklearn",
        params=[
            ParamDefinition(
                name="num_comp", type="integer", default=None, min=1, max=50, tunable=True
            ),
            ParamDefinition(
                name="predictor_prop",
                type="float",
                default=1.0,
                min=0,
                max=1,
                description="Proportion of predictors to use",
            ),
        ],
    ),
    "panel_reg": ModelDefinition(
        type="panel_reg",
        category="Special",
        description="Panel/grouped data with fixed or random effects",
        icon="📊",
        engines=["statsmodels"],
        default_engine="statsmodels",
        params=[
            ParamDefinition(
                name="random_effects",
                type="boolean",
                default=False,
                description="Use random effects (true) or fixed effects (false)",
            ),
            ParamDefinition(name="penalty", type="float", default=0, min=0, max=10, tunable=True),
            ParamDefinition(name="intercept", type="boolean", default=True),
            ParamDefinition(
                name="slope_var",
                type="string",
                default=None,
                description="Predictor for random slopes (required when random_effects is 'slope' or 'both')",
            ),
        ],
    ),
    "poisson_bayes": ModelDefinition(
        type="poisson_bayes",
        category="Bayesian",
        description="Bayesian Poisson regression for count data",
        icon="🎲",
        engines=["pymc"],
        default_engine="pymc",
        params=[
            ParamDefinition(name="draws", type="integer", default=2000, min=500, max=10000),
            ParamDefinition(name="chains", type="integer", default=4, min=1, max=8),
            ParamDefinition(name="tune", type="integer", default=1000, min=500, max=5000),
            ParamDefinition(name="target_accept", type="float", default=0.8, min=0.5, max=1.0),
        ],
    ),
    "logistic_bayes": ModelDefinition(
        type="logistic_bayes",
        category="Bayesian",
        description="Bayesian logistic regression for classification",
        icon="🎯",
        engines=["pymc"],
        default_engine="pymc",
        params=[
            ParamDefinition(name="draws", type="integer", default=2000, min=500, max=10000),
            ParamDefinition(name="chains", type="integer", default=4, min=1, max=8),
            ParamDefinition(name="tune", type="integer", default=1000, min=500, max=5000),
            ParamDefinition(name="target_accept", type="float", default=0.8, min=0.5, max=1.0),
        ],
    ),
    "extra_trees": ModelDefinition(
        type="extra_trees",
        category="Tree-Based",
        description="Extremely Randomized Trees (random split thresholds)",
        icon="🌲",
        engines=["sklearn"],
        default_engine="sklearn",
        params=[
            ParamDefinition(
                name="trees", type="integer", default=None, min=10, max=2000, tunable=True
            ),
            ParamDefinition(
                name="min_n", type="integer", default=None, min=2, max=100, tunable=True
            ),
            ParamDefinition(
                name="mtry",
                type="integer",
                default=None,
                min=1,
                max=100,
                tunable=True,
                description="Features per split (None=auto)",
            ),
        ],
    ),
    "logistic_reg": ModelDefinition(
        type="logistic_reg",
        category="Classification",
        description="Logistic regression. predict type='class' and type='prob'. Binomial glm() uses the same class/prob contract.",
        icon="🎯",
        engines=["sklearn"],
        default_engine="sklearn",
        params=[
            ParamDefinition(
                name="penalty",
                type="float",
                default=None,
                min=0,
                max=10,
                tunable=True,
                scale="log",
                description="Regularization amount. Blank keeps C=1. 0 is unpenalized. Positive values map to C=1/penalty.",
            ),
            ParamDefinition(
                name="mixture",
                type="float",
                default=None,
                min=0,
                max=1,
                description="Elastic-net mix. 0 is L2. Above 0 uses the saga solver.",
            ),
        ],
    ),
    "naive_bayes": ModelDefinition(
        type="naive_bayes",
        category="Classification",
        description="Gaussian Naive Bayes classifier",
        icon="🎯",
        engines=["sklearn"],
        default_engine="sklearn",
        params=[
            # 04-H1: factory param is `smoothness` (sklearn engine maps it to
            # GaussianNB var_smoothing); `var_smoothing` raised TypeError.
            ParamDefinition(
                name="smoothness",
                type="float",
                default=1e-9,
                min=1e-12,
                max=1e-3,
                tunable=True,
                scale="log",
                description="Variance smoothing for numerical stability (maps to GaussianNB var_smoothing)",
            ),
        ],
    ),
    "discrim_linear": ModelDefinition(
        type="discrim_linear",
        category="Classification",
        description="Linear discriminant analysis (shared-covariance Gaussian classifier)",
        icon="🎯",
        engines=["sklearn"],
        default_engine="sklearn",
        params=[
            ParamDefinition(
                name="penalty",
                type="float",
                default=None,
                min=0,
                max=1,
                tunable=True,
                description=(
                    "Covariance shrinkage in [0, 1] (maps to sklearn shrinkage). "
                    "Supplying it switches the solver from 'svd' to 'lsqr', which "
                    "is the only solver that can apply shrinkage."
                ),
            ),
            # Only 'shrink_cov' is implementable on sklearn's LDA. R's
            # 'diagonal'/'min_distance'/'shrink_mean' (sparsediscrim) raise a
            # ValueError at fit time, so they are deliberately not offered.
            ParamDefinition(
                name="regularization_method",
                type="select",
                default=None,
                options=["shrink_cov"],
                description=(
                    "'shrink_cov' shrinks the covariance estimate — Ledoit-Wolf "
                    "(shrinkage='auto') when no penalty is given, otherwise the "
                    "explicit penalty amount."
                ),
            ),
        ],
    ),
    "discrim_quad": ModelDefinition(
        type="discrim_quad",
        category="Classification",
        description="Quadratic discriminant analysis (per-class-covariance Gaussian classifier)",
        icon="🎯",
        engines=["sklearn"],
        default_engine="sklearn",
        params=[
            ParamDefinition(
                name="regularization",
                type="float",
                default=None,
                min=0,
                max=1,
                tunable=True,
                description=(
                    "Per-class covariance regularization in [0, 1] (maps to sklearn "
                    "reg_param): cov = (1 - reg_param) * S + reg_param * I. Use it "
                    "when a class has fewer observations than predictors."
                ),
            ),
        ],
    ),
    "stl_reg": ModelDefinition(
        type="stl_reg",
        category="Time Series",
        description="STL decomposition with ARIMA residual model",
        icon="📊",
        engines=["statsmodels"],
        default_engine="statsmodels",
        params=[
            ParamDefinition(
                name="seasonal_period",
                type="integer",
                default=12,
                min=2,
                max=365,
                description="e.g. 12=monthly, 4=quarterly, 7=daily-weekly",
            ),
            ParamDefinition(
                name="trend_deg",
                type="integer",
                default=1,
                min=0,
                max=1,
                description="0=constant, 1=linear",
            ),
            ParamDefinition(
                name="seasonal_deg",
                type="integer",
                default=1,
                min=0,
                max=1,
                description="0=constant, 1=linear",
            ),
            ParamDefinition(
                name="robust",
                type="boolean",
                default=False,
                description="Robust LOESS fitting (down-weights outliers)",
            ),
        ],
    ),
    "causal_forest": ModelDefinition(
        type="causal_forest",
        category="Causal",
        description="Heterogeneous treatment effect estimation via CausalForestDML",
        icon="🔬",
        engines=["econml"],
        default_engine="econml",
        params=[
            # treatment_col is EXECUTOR-handled (04-H4): the executor renames
            # the chosen column to `treatment` before fitting; it is never
            # passed to the causal_forest factory.
            ParamDefinition(
                name="treatment_col",
                type="string",
                default=None,
                description="Binary 0/1 column holding the treatment assignment (required)",
            ),
            ParamDefinition(
                name="n_estimators", type="integer", default=200, min=10, max=1000, tunable=True
            ),
            ParamDefinition(
                name="max_depth", type="integer", default=None, min=1, max=20, tunable=True
            ),
            ParamDefinition(
                name="min_samples_leaf", type="integer", default=5, min=1, max=100, tunable=True
            ),
        ],
    ),
    # ------------------------------------------------------------------
    # Causal meta-learners (engine py_causal). Pure-sklearn under the hood
    # (default base learner is a GradientBoostingRegressor); estimate the
    # CATE from a binary `treatment` column. Do NOT require econml.
    # ------------------------------------------------------------------
    "tlearner_reg": ModelDefinition(
        type="tlearner_reg",
        category="Causal",
        description="T-Learner — separate outcome models per treatment arm; CATE = mu_1(x) - mu_0(x)",
        icon="🔬",
        engines=["py_causal"],
        default_engine="py_causal",
        params=[
            ParamDefinition(
                name="treatment_col",
                type="string",
                default=None,
                description="Binary 0/1 column holding the treatment assignment (required)",
            ),
        ],
    ),
    "slearner_reg": ModelDefinition(
        type="slearner_reg",
        category="Causal",
        description="S-Learner — single outcome model with treatment as a feature; CATE via treatment toggle",
        icon="🔬",
        engines=["py_causal"],
        default_engine="py_causal",
        params=[
            ParamDefinition(
                name="treatment_col",
                type="string",
                default=None,
                description="Binary 0/1 column holding the treatment assignment (required)",
            ),
        ],
    ),
    "xlearner_reg": ModelDefinition(
        type="xlearner_reg",
        category="Causal",
        description="X-Learner — imputed treatment-effect models combined by a propensity weight",
        icon="🔬",
        engines=["py_causal"],
        default_engine="py_causal",
        params=[
            ParamDefinition(
                name="treatment_col",
                type="string",
                default=None,
                description="Binary 0/1 column holding the treatment assignment (required)",
            ),
        ],
    ),
    "rlearner_reg": ModelDefinition(
        type="rlearner_reg",
        category="Causal",
        description="R-Learner — residual-on-residual (Robinson) treatment-effect estimation",
        icon="🔬",
        engines=["py_causal"],
        default_engine="py_causal",
        params=[
            ParamDefinition(
                name="treatment_col",
                type="string",
                default=None,
                description="Binary 0/1 column holding the treatment assignment (required)",
            ),
            ParamDefinition(
                name="n_folds",
                type="integer",
                default=2,
                min=2,
                max=10,
                description="Cross-fitting folds for nuisance models",
            ),
            ParamDefinition(
                name="propensity_clip",
                type="float",
                default=0.01,
                min=0.0,
                max=0.5,
                description="Clip propensity scores to [clip, 1-clip] for stability",
            ),
        ],
    ),
    # ------------------------------------------------------------------
    # H1: second-wave models — previously wired into the Python core but
    # missing from the dashboard registry. Params mirror the py_parsnip
    # model spec signatures exactly.
    # ------------------------------------------------------------------
    "auto_ces": ModelDefinition(
        type="auto_ces",
        category="Time Series",
        description="Auto Complex Exponential Smoothing (CES)",
        icon="📊",
        engines=["statsforecast"],
        default_engine="statsforecast",
        params=[
            ParamDefinition(
                name="season_length",
                type="integer",
                default=None,
                min=1,
                max=365,
                description="Seasonal period; None = no seasonality",
            ),
            ParamDefinition(
                name="model",
                type="select",
                default="Z",
                options=["Z", "N", "S", "P", "F"],
                description="CES model type; Z = auto-select",
            ),
        ],
    ),
    "auto_theta": ModelDefinition(
        type="auto_theta",
        category="Time Series",
        description="Auto Theta method with optimal theta selection",
        icon="📐",
        engines=["statsforecast"],
        default_engine="statsforecast",
        params=[
            ParamDefinition(
                name="season_length",
                type="integer",
                default=None,
                min=1,
                max=365,
                description="Seasonal period; None = no seasonality",
            ),
            ParamDefinition(
                name="decomposition_type",
                type="select",
                default="multiplicative",
                options=["additive", "multiplicative"],
            ),
        ],
    ),
    "bayesian_ridge": ModelDefinition(
        type="bayesian_ridge",
        category="Linear & GLM",
        description="Bayesian Ridge regression with automatic regularization",
        icon="📈",
        engines=["sklearn"],
        default_engine="sklearn",
        params=[
            ParamDefinition(
                name="alpha_1",
                type="float",
                default=1e-6,
                min=0,
                max=1,
                description="Gamma prior shape on noise precision",
            ),
            ParamDefinition(
                name="alpha_2",
                type="float",
                default=1e-6,
                min=0,
                max=1,
                description="Gamma prior inverse-scale on noise precision",
            ),
            ParamDefinition(
                name="lambda_1",
                type="float",
                default=1e-6,
                min=0,
                max=1,
                description="Gamma prior shape on coefficient precision",
            ),
            ParamDefinition(
                name="lambda_2",
                type="float",
                default=1e-6,
                min=0,
                max=1,
                description="Gamma prior inverse-scale on coefficient precision",
            ),
        ],
    ),
    "glm": ModelDefinition(
        type="glm",
        category="Linear & GLM",
        description="Generalized Linear Model with selectable family and link",
        icon="📈",
        engines=["statsmodels"],
        default_engine="statsmodels",
        params=[
            ParamDefinition(
                name="family",
                type="select",
                default="gaussian",
                options=[
                    "gaussian",
                    "poisson",
                    "gamma",
                    "binomial",
                    "inverse_gaussian",
                    "negative_binomial",
                    "tweedie",
                ],
            ),
            ParamDefinition(
                name="link",
                type="select",
                default=None,
                options=["identity", "log", "logit", "inverse", "sqrt", "probit", "cloglog"],
                description="Link function; canonical link if unset",
            ),
        ],
    ),
    "huber_reg": ModelDefinition(
        type="huber_reg",
        category="Linear & GLM",
        description="Huber regression — robust to outliers (quadratic/linear loss)",
        icon="📈",
        engines=["sklearn"],
        default_engine="sklearn",
        params=[
            ParamDefinition(
                name="epsilon",
                type="float",
                default=1.35,
                min=1.0,
                max=10.0,
                tunable=True,
                description="Outlier threshold; lower = more robust",
            ),
            ParamDefinition(
                name="penalty",
                type="float",
                default=None,
                min=0,
                max=10,
                tunable=True,
                scale="log",
                description="L2 regularization strength",
            ),
        ],
    ),
    "quantile_reg": ModelDefinition(
        type="quantile_reg",
        category="Linear & GLM",
        description="Quantile regression — estimates conditional quantiles",
        icon="📈",
        engines=["sklearn"],
        default_engine="sklearn",
        params=[
            ParamDefinition(
                name="quantile",
                type="float",
                default=0.5,
                min=0.0,
                max=1.0,
                tunable=True,
                description="Quantile to estimate; 0.5 = median",
            ),
            ParamDefinition(
                name="penalty",
                type="float",
                default=None,
                min=0,
                max=10,
                tunable=True,
                scale="log",
                description="L1 regularization strength",
            ),
            ParamDefinition(
                name="mode",
                type="select",
                default=None,
                options=["regression", "quantile regression"],
                description="Leave blank for a single quantile. Quantile regression returns one column per level.",
            ),
            ParamDefinition(
                name="quantile_levels",
                type="string",
                default=None,
                description="Comma-separated levels for quantile regression mode, e.g. 0.1,0.5,0.9.",
            ),
        ],
    ),
    "robust_reg": ModelDefinition(
        type="robust_reg",
        category="Linear & GLM",
        description="Robust regression via M-estimators (outlier-resistant)",
        icon="📈",
        engines=["statsmodels"],
        default_engine="statsmodels",
        params=[
            ParamDefinition(
                name="m_estimator",
                type="select",
                default="huber",
                options=[
                    "huber",
                    "bisquare",
                    "hampel",
                    "andrews",
                    "ramsay",
                    "talwar",
                    "trimmed_mean",
                ],
            ),
        ],
    ),
    "garch_reg": ModelDefinition(
        type="garch_reg",
        category="Time Series",
        description="GARCH-family conditional-variance forecast (GARCH/GJR/EGARCH/APARCH/FIGARCH/HARCH). Formula predictors enter the mean equation and need future values to forecast. Fit needs the optional arch extra.",
        icon="📈",
        engines=["arch", "pymc"],
        default_engine="arch",
        params=[
            ParamDefinition(name="p", type="integer", default=1, min=1, max=5),
            ParamDefinition(name="q", type="integer", default=1, min=0, max=5),
            ParamDefinition(
                name="o",
                type="integer",
                default=0,
                min=0,
                max=2,
                description="Asymmetry order; 1 is GJR-GARCH",
            ),
            ParamDefinition(
                name="mean", type="select", default="constant", options=["constant", "zero", "ar"]
            ),
            ParamDefinition(name="ar_lags", type="integer", default=1, min=1, max=10),
            ParamDefinition(
                name="vol",
                type="select",
                default="garch",
                options=["garch", "gjr", "egarch", "aparch", "figarch", "harch"],
                description="Variance model; figarch needs p, q <= 1 and o = 0; harch uses lags 1..p",
            ),
            ParamDefinition(
                name="distribution",
                type="select",
                default="normal",
                options=["normal", "t", "skewt", "ged"],
                description="Error distribution: normal, Student-t, Hansen skewed-t, or generalised error",
            ),
            ParamDefinition(
                name="return_type",
                type="select",
                default="none",
                options=["none", "log_return", "diff"],
                description="none = outcome is already a return; log_return needs strictly positive prices",
            ),
        ],
    ),
    "garch_multivariate_reg": ModelDefinition(
        type="garch_multivariate_reg",
        category="Time Series",
        description="Multivariate GARCH with constant (CCC) or dynamic (DCC) conditional correlation. Multivariate outcome (y1 + y2 ~ date); fit needs the optional arch extra.",
        icon="📈",
        engines=["mgarch"],
        default_engine="mgarch",
        params=[
            ParamDefinition(name="type", type="select", default="dcc", options=["dcc", "ccc"]),
            ParamDefinition(name="p", type="integer", default=1, min=1, max=3),
            ParamDefinition(name="q", type="integer", default=1, min=1, max=3),
            ParamDefinition(name="a_order", type="integer", default=1, min=1, max=3),
            ParamDefinition(name="b_order", type="integer", default=1, min=1, max=3),
            ParamDefinition(
                name="distribution", type="select", default="normal", options=["normal", "t"]
            ),
        ],
    ),
    "stoch_vol_reg": ModelDefinition(
        type="stoch_vol_reg",
        category="Time Series",
        description="Bayesian stochastic volatility (AR(1) latent log-variance; PyMC).",
        icon="📈",
        engines=["pymc"],
        default_engine="pymc",
        params=[
            ParamDefinition(
                name="mean", type="select", default="constant", options=["constant", "zero"]
            ),
            ParamDefinition(
                name="distribution", type="select", default="normal", options=["normal", "t"]
            ),
            ParamDefinition(
                name="return_type",
                type="select",
                default="none",
                options=["none", "log_return", "diff"],
                description="none = outcome is already a return; log_return needs strictly positive prices",
            ),
            ParamDefinition(name="draws", type="integer", default=1000, min=500, max=10000),
            ParamDefinition(name="chains", type="integer", default=4, min=1, max=8),
            ParamDefinition(name="tune", type="integer", default=1000, min=500, max=5000),
            ParamDefinition(name="target_accept", type="float", default=0.95, min=0.5, max=1.0),
        ],
    ),
    "arfima_reg": ModelDefinition(
        type="arfima_reg",
        category="Time Series",
        description="ARFIMA(p,d,q) long-memory model with fractional d (Whittle/CSS maximum likelihood)",
        icon="📉",
        engines=["mle"],
        default_engine="mle",
        params=[
            ParamDefinition(name="non_seasonal_ar", type="integer", default=0, min=0, max=5),
            ParamDefinition(name="non_seasonal_ma", type="integer", default=0, min=0, max=5),
            ParamDefinition(
                name="non_seasonal_differences", type="integer", default=0, min=0, max=2
            ),
            ParamDefinition(
                name="method", type="select", default="whittle", options=["whittle", "css"]
            ),
        ],
    ),
    "markov_switch_reg": ModelDefinition(
        type="markov_switch_reg",
        category="Time Series",
        description="Hamilton regime-switching regression. order=0 is Markov regression; order>0 is a Markov autoregression.",
        icon="📈",
        engines=["statsmodels"],
        default_engine="statsmodels",
        params=[
            ParamDefinition(name="k_regimes", type="integer", default=2, min=2, max=5),
            ParamDefinition(name="order", type="integer", default=0, min=0, max=5),
            ParamDefinition(name="switching_variance", type="boolean", default=True),
            ParamDefinition(name="switching_exog", type="boolean", default=True),
            ParamDefinition(name="search_reps", type="integer", default=10, min=1, max=50),
        ],
    ),
    "unobs_comp_reg": ModelDefinition(
        type="unobs_comp_reg",
        category="Time Series",
        description="Structural unobserved-components model (level, trend, optional season and AR).",
        icon="📈",
        engines=["statsmodels"],
        default_engine="statsmodels",
        params=[
            ParamDefinition(
                name="level",
                type="select",
                default="local level",
                options=[
                    "irregular",
                    "fixed intercept",
                    "deterministic constant",
                    "local level",
                    "random walk",
                    "fixed slope",
                    "deterministic trend",
                    "local linear deterministic trend",
                    "random walk with drift",
                    "local linear trend",
                    "smooth trend",
                    "random trend",
                ],
            ),
            ParamDefinition(name="seasonal_period", type="integer", default=None, min=2, max=365),
            ParamDefinition(name="stochastic_seasonal", type="boolean", default=True),
            ParamDefinition(name="autoregressive", type="integer", default=None, min=1, max=5),
        ],
    ),
    "neural_forecast_reg": ModelDefinition(
        type="neural_forecast_reg",
        category="Time Series",
        description="N-HiTS window-to-window forecaster. Fit needs the neural extra (torch); not installed on the default Space image.",
        icon="🧠",
        engines=["nhits"],
        default_engine="nhits",
        params=[
            ParamDefinition(name="horizon", type="integer", default=12, min=1, max=365),
            ParamDefinition(name="input_size", type="integer", default=None, min=1, max=1024, description="Lookback window; blank uses 3 * horizon"),
            ParamDefinition(name="max_steps", type="integer", default=200, min=1, max=5000),
            ParamDefinition(name="learn_rate", type="float", default=0.001, min=0.00001, max=1.0),
            ParamDefinition(
                name="scaler_type",
                type="select",
                default="standard",
                options=["identity", "standard", "robust", "minmax", "boxcox", "revin"],
            ),
            ParamDefinition(name="random_seed", type="integer", default=1, min=0, max=99999),
        ],
    ),
    "survival_reg": ModelDefinition(
        type="survival_reg",
        category="Survival",
        description=(
            "Censored regression. Mode is censored. dist='cox' is proportional hazards. "
            "Quantile predictions use type='quantile'; intervals use type='pred_int'. "
            "Fit needs the survival extra."
        ),
        icon="⏱️",
        engines=["lifelines"],
        default_engine="lifelines",
        params=[
            ParamDefinition(
                name="dist",
                type="select",
                default="weibull",
                options=["weibull", "lognormal", "loglogistic", "cox"],
                description="weibull/lognormal/loglogistic are AFT; cox is proportional hazards",
            ),
            ParamDefinition(
                name="penalty",
                type="float",
                default=None,
                min=0,
                max=10,
                description="lifelines penalizer; omitted when blank",
            ),
        ],
    ),
}


def _merge_engine_names(existing: List[str], catalog_engines: List[str]) -> List[str]:
    """Keep the hand-written engine order and append catalog engines that are new."""
    catalog_set = set(catalog_engines)
    kept = [engine for engine in existing if engine in catalog_set]
    return kept + [engine for engine in catalog_engines if engine not in kept]


def _copy_definition(model: ModelDefinition, **changes: Any) -> ModelDefinition:
    if hasattr(model, "model_copy"):
        return model.model_copy(update=changes)
    return model.copy(update=changes)


def _model_definitions_from_catalog(
    definitions: Dict[str, ModelDefinition],
) -> Dict[str, ModelDefinition]:
    """Names and engines come from ``py_core.catalog.list_models``.

    Display copy, icons, and parameter forms stay on the hand-written entry.
    A catalog model with no entry yet is still advertised.
    """
    synced: Dict[str, ModelDefinition] = {}
    for row in catalog_list_models():
        name = row["name"]
        engines = list(row["engines"])
        current = definitions.get(name)
        if current is None:
            synced[name] = ModelDefinition(
                type=name,
                category=row["category"],
                description=name,
                icon="•",
                engines=engines,
                default_engine=engines[0] if engines else "",
                params=[],
            )
            continue
        merged = _merge_engine_names(list(current.engines), engines)
        default_engine = (
            current.default_engine
            if current.default_engine in merged
            else (merged[0] if merged else current.default_engine)
        )
        synced[name] = _copy_definition(
            current, engines=merged, default_engine=default_engine
        )
    return synced


MODEL_DEFINITIONS = _model_definitions_from_catalog(MODEL_DEFINITIONS)

# Engine information
ENGINES: Dict[str, EngineInfo] = {
    "sklearn": EngineInfo(
        name="sklearn", package="scikit-learn", description="Scikit-learn implementation"
    ),
    "statsmodels": EngineInfo(
        name="statsmodels", package="statsmodels", description="Statsmodels implementation"
    ),
    "xgboost": EngineInfo(
        name="xgboost", package="xgboost", description="XGBoost gradient boosting"
    ),
    "lightgbm": EngineInfo(
        name="lightgbm", package="lightgbm", description="LightGBM gradient boosting"
    ),
    "catboost": EngineInfo(
        name="catboost", package="catboost", description="CatBoost gradient boosting"
    ),
    "hist_gradient": EngineInfo(
        name="hist_gradient",
        package="scikit-learn",
        description="sklearn HistGradientBoosting",
    ),
    "prophet": EngineInfo(name="prophet", package="prophet", description="Facebook Prophet"),
    "auto_arima": EngineInfo(
        name="auto_arima", package="pmdarima", description="Auto ARIMA with pmdarima"
    ),
    "generic_hybrid": EngineInfo(
        name="generic_hybrid", package="py-tidymodels", description="Generic hybrid model combiner"
    ),
    "hybrid_arima_xgboost": EngineInfo(
        name="hybrid_arima_xgboost", package="py-tidymodels", description="ARIMA + XGBoost hybrid"
    ),
    "hybrid_auto_arima_xgboost": EngineInfo(
        name="hybrid_auto_arima_xgboost",
        package="py-tidymodels",
        description="Auto ARIMA + XGBoost hybrid",
    ),
    "hybrid_prophet_xgboost": EngineInfo(
        name="hybrid_prophet_xgboost",
        package="py-tidymodels",
        description="Prophet + XGBoost hybrid",
    ),
    "hybrid_arima_lightgbm": EngineInfo(
        name="hybrid_arima_lightgbm",
        package="py-tidymodels",
        description="ARIMA + LightGBM hybrid",
    ),
    "hybrid_auto_arima_lightgbm": EngineInfo(
        name="hybrid_auto_arima_lightgbm",
        package="py-tidymodels",
        description="Auto ARIMA + LightGBM hybrid",
    ),
    "hybrid_arima_catboost": EngineInfo(
        name="hybrid_arima_catboost",
        package="py-tidymodels",
        description="ARIMA + CatBoost hybrid",
    ),
    "hybrid_auto_arima_catboost": EngineInfo(
        name="hybrid_auto_arima_catboost",
        package="py-tidymodels",
        description="Auto ARIMA + CatBoost hybrid",
    ),
    "hybrid_prophet_lightgbm": EngineInfo(
        name="hybrid_prophet_lightgbm",
        package="py-tidymodels",
        description="Prophet + LightGBM hybrid",
    ),
    "hybrid_prophet_catboost": EngineInfo(
        name="hybrid_prophet_catboost",
        package="py-tidymodels",
        description="Prophet + CatBoost hybrid",
    ),
    "hybrid_lm_xgboost": EngineInfo(
        name="hybrid_lm_xgboost",
        package="py-tidymodels",
        description="Linear Regression + XGBoost hybrid",
    ),
    "hybrid_lm_lightgbm": EngineInfo(
        name="hybrid_lm_lightgbm",
        package="py-tidymodels",
        description="Linear Regression + LightGBM hybrid",
    ),
    "hybrid_lm_catboost": EngineInfo(
        name="hybrid_lm_catboost",
        package="py-tidymodels",
        description="Linear Regression + CatBoost hybrid",
    ),
    "hybrid_stl_xgboost": EngineInfo(
        name="hybrid_stl_xgboost",
        package="py-tidymodels",
        description="STL Decomposition + XGBoost hybrid",
    ),
    "hybrid_ets_xgboost": EngineInfo(
        name="hybrid_ets_xgboost", package="py-tidymodels", description="ETS + XGBoost hybrid"
    ),
    "hybrid_gam_xgboost": EngineInfo(
        name="hybrid_gam_xgboost", package="py-tidymodels", description="GAM + XGBoost hybrid"
    ),
    "hybrid_lm_gam": EngineInfo(
        name="hybrid_lm_gam",
        package="py-tidymodels",
        description="Linear Regression + GAM residuals hybrid",
    ),
    "econml": EngineInfo(name="econml", package="econml", description="EconML causal inference"),
    "py_causal": EngineInfo(
        name="py_causal",
        package="py-tidymodels",
        description="Causal meta-learner (T/S/X/R-learner) CATE estimation",
    ),
    "parsnip": EngineInfo(
        name="parsnip", package="py-tidymodels", description="py-tidymodels native implementation"
    ),
    "lifelines": EngineInfo(
        name="lifelines",
        package="lifelines",
        description="Survival regression (optional extra; not installed on the Space image)",
    ),
    "skforecast": EngineInfo(
        name="skforecast",
        package="skforecast",
        description="Recursive forecasting with sklearn models",
    ),
    "skforecast_direct": EngineInfo(
        name="skforecast_direct",
        package="skforecast",
        description="Direct multi-step forecasting (ForecasterDirect)",
    ),
    "skforecast_multiseries": EngineInfo(
        name="skforecast_multiseries",
        package="skforecast",
        description="Global multi-series recursive forecasting",
    ),
    "pymc": EngineInfo(name="pymc", package="pymc", description="Bayesian inference with PyMC"),
    "pymc_hierarchical": EngineInfo(
        name="pymc_hierarchical", package="pymc", description="Hierarchical Bayesian with PyMC"
    ),
    "pygam": EngineInfo(name="pygam", package="pygam", description="Generalized Additive Models"),
    "pyearth": EngineInfo(
        name="pyearth", package="sklearn-contrib-py-earth", description="MARS implementation"
    ),
    "neuralprophet": EngineInfo(
        name="neuralprophet", package="neuralprophet", description="Neural Prophet time series"
    ),
    "statsforecast": EngineInfo(
        name="statsforecast", package="statsforecast", description="Statistical forecasting models"
    ),
    "imodels": EngineInfo(
        name="imodels", package="imodels", description="Interpretable machine learning models"
    ),
    "xrf": EngineInfo(
        name="xrf",
        package="xgboost",
        description=(
            "xrf-style RuleFit: XGBoost-generated rules with lasso "
            "(binary classification and regression)"
        ),
    ),
    "smooth": EngineInfo(
        name="smooth",
        package="smooth",
        description="ADAM state-space forecasting (openforecast-org/smooth)",
    ),
    "arch": EngineInfo(
        name="arch", package="arch", description="GARCH conditional-variance models"
    ),
    "mgarch": EngineInfo(
        name="mgarch",
        package="arch",
        description="Multivariate GARCH (CCC/DCC): arch univariate fits + scipy correlation stage",
    ),
    "mle": EngineInfo(
        name="mle", package="scipy", description="ARFIMA maximum likelihood (Whittle/CSS)"
    ),
    "cubist": EngineInfo(
        name="cubist", package="cubist", description="Cubist rule-based model trees (cubist extra)"
    ),
    "c5": EngineInfo(
        name="c5",
        package="py-tidymodels",
        description="C5-style rule-set classifier (pure-Python re-implementation)",
    ),
    "nhits": EngineInfo(
        name="nhits",
        package="neuralforecast",
        description="N-HiTS neural forecaster (optional neural extra)",
    ),
    "lifelines": EngineInfo(
        name="lifelines",
        package="lifelines",
        description="Survival and Cox models (optional survival extra)",
    ),
}


@router.get("/", response_model=List[ModelDefinition])
async def list_models() -> List[ModelDefinition]:
    """List all available models with metadata."""
    return list(MODEL_DEFINITIONS.values())


# pip distribution name -> top-level import name, for the few where they differ.
# Everything else imports under its pip name with "-" -> "_".
_PIP_TO_IMPORT: Dict[str, str] = {
    "scikit-learn": "sklearn",
    "sklearn-contrib-py-earth": "pyearth",
}
# Engines whose "package" is this repo itself ship in the image, so there is
# nothing third-party to look for.
_IN_REPO_PACKAGES = {"py-tidymodels"}


def _import_name(package: str) -> str:
    return _PIP_TO_IMPORT.get(package, package.replace("-", "_"))


# import name -> pip distribution name, for the few where they differ.
_IMPORT_TO_PIP: Dict[str, str] = {"sklearn": "scikit-learn"}
# In-repo packages whose modules an engine may import; the scan follows these
# (their own third-party imports count) and never counts them as requirements.
_FOLLOWED_PREFIXES = ("py_parsnip.engines.", "py_causal.")


def _module_file(dotted: str) -> Optional[Path]:
    """Source file for an in-repo dotted module, found without importing it."""
    root, _, rest = dotted.partition(".")
    try:
        spec = importlib.util.find_spec(root)
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    base = Path(list(spec.submodule_search_locations)[0])
    candidate = base.joinpath(*rest.split(".")) if rest else base
    if candidate.with_suffix(".py").is_file():
        return candidate.with_suffix(".py")
    if (candidate / "__init__.py").is_file():
        return candidate / "__init__.py"
    return None


def _scan_imports(path: Path, seen: set) -> set:
    """Third-party top-level import names in ``path``, following in-repo engine helpers."""
    if path in seen:
        return set()
    seen.add(path)
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return set()
    found: set = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            modules = [node.module]
        else:
            continue
        for mod in modules:
            top = mod.split(".")[0]
            if top in sys.stdlib_module_names or top == "__future__":
                continue
            if top.startswith("py_"):
                if (mod + ".").startswith(_FOLLOWED_PREFIXES):
                    target = _module_file(mod)
                    if target is not None:
                        found |= _scan_imports(target, seen)
                continue
            found.add(top)
    return found


@functools.lru_cache(maxsize=1)
def _engine_file_map() -> Dict[str, Tuple[Path, ...]]:
    """Map each engine name to the py_parsnip/engines modules that register it.

    Each module is read and parsed once (not once per engine). A module is listed
    under every name it passes as the second constant argument of a
    ``register_engine(...)`` call; files keep sorted path order.
    """
    try:
        spec = importlib.util.find_spec("py_parsnip")
    except (ImportError, ValueError):
        return {}
    if spec is None or not spec.submodule_search_locations:
        return {}
    engines_dir = Path(list(spec.submodule_search_locations)[0]) / "engines"
    out: Dict[str, List[Path]] = {}
    for path in sorted(engines_dir.glob("*.py")):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (OSError, SyntaxError, UnicodeDecodeError):
            continue
        names: set = set()
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and getattr(node.func, "id", getattr(node.func, "attr", None)) == "register_engine"
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
            ):
                names.add(node.args[1].value)
        for name in names:
            out.setdefault(name, []).append(path)
    return {name: tuple(paths) for name, paths in out.items()}


def _registered_engine_files(engine: str) -> List[Path]:
    """Engine modules (under py_parsnip/engines) that ``@register_engine(_, engine)``."""
    return list(_engine_file_map().get(engine, ()))


@functools.lru_cache(maxsize=None)
def _engine_third_party_imports(engine: str) -> Tuple[str, ...]:
    """Third-party import names an in-repo engine needs, read from its module source."""
    seen: set = set()
    found: set = set()
    for path in _registered_engine_files(engine):
        found |= _scan_imports(path, seen)
    return tuple(sorted(found))


def _has_spec(import_name: str) -> bool:
    try:
        return importlib.util.find_spec(import_name) is not None
    except (ImportError, ValueError):
        return False


def _engine_availability(engine: str) -> Dict[str, Any]:
    """Whether the engine's Python packages import in this runtime.

    Uses ``importlib.util.find_spec`` so nothing heavy is imported. An engine
    that ships in this repo is checked against the third-party imports of its own
    module source (AST scan), so hybrid and causal engines report their real
    dependencies. An engine with no catalogue entry and no module has no
    declared requirement and counts as available.
    """
    info = ENGINES.get(engine)
    if info is None or info.package in _IN_REPO_PACKAGES:
        missing = [
            _IMPORT_TO_PIP.get(name, name)
            for name in _engine_third_party_imports(engine)
            if not _has_spec(name)
        ]
        return {"available": not missing, "missing_packages": missing}
    found = _has_spec(_import_name(info.package))
    return {"available": found, "missing_packages": [] if found else [info.package]}


@router.get("/availability")
def model_availability(refresh: bool = False) -> Dict[str, Dict[str, Any]]:
    """Per model: is at least one engine's package importable, and which are missing.

    A model is ``available`` when any of its engines imports. ``missing_packages``
    lists what to install, drawn from every engine when the model is unavailable
    and from none when it is (the model still runs on its working engine).
    Models stay selectable either way; this only informs the UI.

    The per-engine import scan is cached for the process lifetime. Pass
    ``?refresh=true`` to clear that cache and the import-system finder caches
    first, so a package installed after the backend started is seen without a
    restart. The default path keeps using the cache.
    """
    if refresh:
        _engine_third_party_imports.cache_clear()
        _engine_file_map.cache_clear()
        importlib.invalidate_caches()
    out: Dict[str, Dict[str, Any]] = {}
    for model_type, model in MODEL_DEFINITIONS.items():
        engines = {e: _engine_availability(e) for e in model.engines}
        available = (not engines) or any(v["available"] for v in engines.values())
        missing: List[str] = []
        if not available:
            for v in engines.values():
                for pkg in v["missing_packages"]:
                    if pkg not in missing:
                        missing.append(pkg)
        out[model_type] = {"available": available, "missing_packages": missing, "engines": engines}
    return out


# ============================================================================
# Saved Models - Save/Load/List/Delete
# ============================================================================

SAVED_MODELS_DIR = settings.RESULTS_DIR / "saved_models"
SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)


class SavedModelMetadata(BaseModel):
    """Metadata for a saved model."""

    id: str
    name: str
    model_type: str
    engine: str
    formula: str
    training_date: str
    metrics: Dict[str, Any]
    config: Dict[str, Any]
    file_size_bytes: int
    has_fitted_pkl: bool = False


@router.get("/saved", response_model=List[SavedModelMetadata])
async def list_saved_models() -> List[SavedModelMetadata]:
    """List all saved models with their metadata."""
    saved = []

    if not SAVED_MODELS_DIR.exists():
        return saved

    for model_dir in sorted(SAVED_MODELS_DIR.iterdir(), reverse=True):
        if not model_dir.is_dir():
            continue

        metadata_path = model_dir / "metadata.json"
        if not metadata_path.exists():
            continue

        try:
            with open(metadata_path, "r") as f:
                meta = json.load(f)

            results_path = model_dir / "results.json"
            file_size = results_path.stat().st_size if results_path.exists() else 0

            fitted_pkl_path = model_dir / "fitted.pkl"
            saved.append(
                SavedModelMetadata(
                    id=meta.get("id", model_dir.name),
                    name=meta.get("name", model_dir.name),
                    model_type=meta.get("model_type", "unknown"),
                    engine=meta.get("engine", "unknown"),
                    formula=meta.get("formula", ""),
                    training_date=meta.get("training_date", ""),
                    metrics=meta.get("metrics", {}),
                    config=meta.get("config", {}),
                    file_size_bytes=file_size,
                    has_fitted_pkl=fitted_pkl_path.exists(),
                )
            )
        except Exception:
            continue

    return saved


@router.get("/{model_type}", response_model=ModelDefinition)
async def get_model_info(model_type: str) -> ModelDefinition:
    """Get detailed model information."""
    if model_type not in MODEL_DEFINITIONS:
        raise HTTPException(status_code=404, detail=f"Model type '{model_type}' not found")
    return MODEL_DEFINITIONS[model_type]


@router.get("/{model_type}/engines", response_model=List[EngineInfo])
async def list_engines(model_type: str) -> List[EngineInfo]:
    """List available engines for a model type."""
    if model_type not in MODEL_DEFINITIONS:
        raise HTTPException(status_code=404, detail=f"Model type '{model_type}' not found")

    model = MODEL_DEFINITIONS[model_type]
    return [ENGINES[engine] for engine in model.engines if engine in ENGINES]


@router.get("/{model_type}/params", response_model=List[ParamDefinition])
async def get_model_params(model_type: str, engine: Optional[str] = None) -> List[ParamDefinition]:
    """Get parameter definitions for model+engine combination."""
    if model_type not in MODEL_DEFINITIONS:
        raise HTTPException(status_code=404, detail=f"Model type '{model_type}' not found")

    model = MODEL_DEFINITIONS[model_type]

    if engine and engine not in model.engines:
        raise HTTPException(
            status_code=400,
            detail=f"Engine '{engine}' not available for model '{model_type}'. Available: {model.engines}",
        )

    params = model.params
    if engine:
        # Prefer catalog annotations; fall back to the shared capability matrix.
        from py_parsnip.engine_capabilities import unsupported_params

        blocked = unsupported_params(model_type, engine)
        filtered = []
        for p in params:
            unsupported = set(p.unsupported_engines or []) | (
                {engine} if p.name in blocked else set()
            )
            if engine in unsupported:
                continue
            filtered.append(p)
        return filtered
    return params


@router.get("/categories/list")
async def list_categories() -> List[str]:
    """List all model categories."""
    categories = set()
    for model in MODEL_DEFINITIONS.values():
        categories.add(model.category)
    return sorted(list(categories))


class ModelConfig(BaseModel):
    """Model configuration."""

    name: str
    model_type: str
    engine: str
    params: Dict[str, Any]


class ValidationResult(BaseModel):
    """Result of validation."""

    valid: bool
    errors: List[str]
    warnings: List[str]


def _is_tune_param(value: Any) -> bool:
    """Check if a parameter value is a tune() placeholder."""
    if isinstance(value, dict):
        return value.get("_tune") is True
    return False


def _validate_tune_param(
    param_name: str, tune_value: Dict[str, Any], param_def: ParamDefinition
) -> List[str]:
    """Validate tune() parameter range against parameter constraints."""
    errors = []

    # Extract range bounds
    range_min = tune_value.get("range_min")
    range_max = tune_value.get("range_max")

    if range_min is None or range_max is None:
        errors.append(f"Parameter '{param_name}': tune() requires 'range_min' and 'range_max'")
        return errors

    # Validate type compatibility
    if param_def.type == "integer":
        if not isinstance(range_min, (int, float)) or not isinstance(range_max, (int, float)):
            errors.append(
                f"Parameter '{param_name}': tune() range must be numeric for integer parameter"
            )
            return errors
        # Convert to int for validation
        range_min = int(range_min)
        range_max = int(range_max)
    elif param_def.type == "float":
        if not isinstance(range_min, (int, float)) or not isinstance(range_max, (int, float)):
            errors.append(
                f"Parameter '{param_name}': tune() range must be numeric for float parameter"
            )
            return errors
        range_min = float(range_min)
        range_max = float(range_max)
    elif param_def.type == "select":
        errors.append(
            f"Parameter '{param_name}': tune() not supported for 'select' type parameters"
        )
        return errors
    elif param_def.type == "boolean":
        errors.append(f"Parameter '{param_name}': tune() not supported for boolean parameters")
        return errors

    # Check range bounds are valid
    if range_min >= range_max:
        errors.append(
            f"Parameter '{param_name}': tune() range_min ({range_min}) must be less than range_max ({range_max})"
        )

    # Validate against parameter constraints
    if param_def.min is not None:
        if range_min < param_def.min:
            errors.append(
                f"Parameter '{param_name}': tune() range_min ({range_min}) is below minimum ({param_def.min})"
            )
        if range_max < param_def.min:
            errors.append(
                f"Parameter '{param_name}': tune() range_max ({range_max}) is below minimum ({param_def.min})"
            )

    if param_def.max is not None:
        if range_min > param_def.max:
            errors.append(
                f"Parameter '{param_name}': tune() range_min ({range_min}) exceeds maximum ({param_def.max})"
            )
        if range_max > param_def.max:
            errors.append(
                f"Parameter '{param_name}': tune() range_max ({range_max}) exceeds maximum ({param_def.max})"
            )

    return errors


def _validate_param_value(param_name: str, value: Any, param_def: ParamDefinition) -> List[str]:
    """Validate a parameter value against its definition."""
    errors = []

    # Handle None values
    if value is None:
        # None is allowed for parameters with None as default (represents "auto" mode)
        # This is common for params like mtry, tree_depth where None means automatic selection
        if param_def.default is None:
            return errors  # Valid - None means use automatic/default behavior
        # For parameters with explicit defaults, None indicates missing required value
        errors.append(
            f"Parameter '{param_name}': None is not allowed (default is {param_def.default})"
        )
        return errors

    # Type-specific validation
    if param_def.type == "integer":
        if not isinstance(value, (int, float)):
            errors.append(f"Parameter '{param_name}': expected integer, got {type(value).__name__}")
            return errors

        value = int(value)

        if param_def.min is not None and value < param_def.min:
            errors.append(
                f"Parameter '{param_name}': value {value} is below minimum {param_def.min}"
            )

        if param_def.max is not None and value > param_def.max:
            errors.append(
                f"Parameter '{param_name}': value {value} exceeds maximum {param_def.max}"
            )

    elif param_def.type == "float":
        if not isinstance(value, (int, float)):
            errors.append(f"Parameter '{param_name}': expected float, got {type(value).__name__}")
            return errors

        value = float(value)

        if param_def.min is not None and value < param_def.min:
            errors.append(
                f"Parameter '{param_name}': value {value} is below minimum {param_def.min}"
            )

        if param_def.max is not None and value > param_def.max:
            errors.append(
                f"Parameter '{param_name}': value {value} exceeds maximum {param_def.max}"
            )

    elif param_def.type == "select":
        if not isinstance(value, str):
            errors.append(f"Parameter '{param_name}': expected string, got {type(value).__name__}")
            return errors

        if param_def.options and value not in param_def.options:
            errors.append(
                f"Parameter '{param_name}': invalid option '{value}'. "
                f"Valid options: {', '.join(param_def.options)}"
            )

    elif param_def.type == "boolean":
        if not isinstance(value, bool):
            errors.append(f"Parameter '{param_name}': expected boolean, got {type(value).__name__}")

    elif param_def.type == "string":
        if not isinstance(value, str):
            errors.append(f"Parameter '{param_name}': expected string, got {type(value).__name__}")

    return errors


@router.post("/validate", response_model=ValidationResult)
async def validate_model(model: ModelConfig) -> ValidationResult:
    """
    Validate model configuration including parameter constraints.

    Validates:
    - Model type exists
    - Engine is available for the model type
    - All parameter values meet min/max/options constraints
    - tune() parameters have valid ranges
    """
    errors = []
    warnings = []

    # Validate model type
    if model.model_type not in MODEL_DEFINITIONS:
        errors.append(f"Unknown model type: {model.model_type}")
        return ValidationResult(valid=False, errors=errors, warnings=warnings)

    model_def = MODEL_DEFINITIONS[model.model_type]

    # Warn if model is deprecated
    if model_def.deprecated:
        warnings.append(
            model_def.deprecation_message or f"Model '{model.model_type}' is deprecated"
        )

    # Validate engine
    if model.engine not in model_def.engines:
        errors.append(
            f"Engine '{model.engine}' not available for model '{model.model_type}'. "
            f"Available engines: {', '.join(model_def.engines)}"
        )

    # Create parameter definition lookup
    param_defs = {p.name: p for p in model_def.params}

    # Validate each parameter
    for param_name, param_value in model.params.items():
        # Check if parameter is defined for this model
        if param_name not in param_defs:
            warnings.append(
                f"Parameter '{param_name}' is not defined for model '{model.model_type}' and will be ignored"
            )
            continue

        param_def = param_defs[param_name]

        # Handle tune() parameters
        if _is_tune_param(param_value):
            # Check if parameter is tunable
            if not param_def.tunable:
                errors.append(f"Parameter '{param_name}' is not marked as tunable")
                continue

            # Validate tune() range
            tune_errors = _validate_tune_param(param_name, param_value, param_def)
            errors.extend(tune_errors)
        else:
            # Validate regular parameter value
            value_errors = _validate_param_value(param_name, param_value, param_def)
            errors.extend(value_errors)

    # Check for missing required parameters (parameters without defaults)
    for param_def in model_def.params:
        if param_def.name not in model.params:
            # If parameter has no default and wasn't provided, it might be required
            # In this implementation, we'll just add a warning since most params have defaults
            if param_def.default is None and param_def.name not in model.params:
                warnings.append(f"Parameter '{param_def.name}' not provided (will use None)")

    return ValidationResult(valid=len(errors) == 0, errors=errors, warnings=warnings)


class SaveModelRequest(BaseModel):
    """Request to save a model."""

    name: str
    job_id: str
    model_id: Optional[str] = None
    metrics: Optional[Dict[str, Any]] = None
    config: Optional[Dict[str, Any]] = None


class LoadModelRequest(BaseModel):
    """Request to load a saved model."""

    model_id: str


@router.post("/save")
async def save_model(request: SaveModelRequest) -> Dict[str, Any]:
    """
    Save model results to disk with metadata.

    Copies the results JSON to saved_models/ with a metadata sidecar.
    """
    # Validate job_id before using it in any path to prevent traversal
    # (it is concatenated into both the results JSON and the fitted-pkl path).
    job_id = validate_safe_id(request.job_id, "job_id")
    # Load the source results
    result_path = settings.RESULTS_DIR / f"{job_id}.json"
    if not result_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Results not found for job '{request.job_id}'. Run a workflow first.",
        )

    try:
        with open(result_path, "r") as f:
            results = json.load(f)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read results: {e}")

    # Create a safe directory name from the model name
    safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in request.name)
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    model_dir_name = f"{safe_name}_{timestamp}"
    model_dir = SAVED_MODELS_DIR / model_dir_name
    model_dir.mkdir(parents=True, exist_ok=True)

    # Extract model info from results
    stats = results.get("stats", [])
    model_type = "unknown"
    engine = "unknown"
    formula = ""

    if request.model_id:
        matching = [
            s
            for s in stats
            if s.get("model_id") == request.model_id or s.get("wflow_id") == request.model_id
        ]
        if matching:
            model_type = matching[0].get("model", model_type)
            engine = matching[0].get("engine", engine)
            formula = matching[0].get("formula", formula)
    elif stats:
        model_type = stats[0].get("model", model_type)
        engine = stats[0].get("engine", engine)
        formula = stats[0].get("formula", formula)

    # Build metrics from request or extract from results
    metrics = request.metrics or {}
    if not metrics and stats:
        target_stat = (
            stats[0]
            if not request.model_id
            else (next((s for s in stats if s.get("model_id") == request.model_id), stats[0]))
        )
        for key in ["test_rmse", "test_mae", "test_smape", "test_rsq", "train_rmse", "train_rsq"]:
            if key in target_stat and target_stat[key] is not None:
                metrics[key] = target_stat[key]

    # Save the results JSON
    results_dest = model_dir / "results.json"
    with open(results_dest, "w") as f:
        json.dump(results, f)

    # Copy fitted pkl if it exists (needed for predictions/forecasting)
    has_fitted_pkl = False
    fitted_pkl_src = settings.RESULTS_DIR / f"{job_id}_fitted.pkl"
    if fitted_pkl_src.exists():
        fitted_pkl_dest = model_dir / "fitted.pkl"
        shutil.copy2(fitted_pkl_src, fitted_pkl_dest)
        has_fitted_pkl = True

    # Save metadata
    metadata = {
        "id": model_dir_name,
        "name": request.name,
        "model_type": model_type,
        "engine": engine,
        "formula": formula,
        "training_date": datetime.utcnow().isoformat(),
        "metrics": metrics,
        "config": request.config or {},
        "job_id": request.job_id,
        "model_id": request.model_id,
        "has_fitted_pkl": has_fitted_pkl,
    }
    metadata_path = model_dir / "metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    file_size = results_dest.stat().st_size

    return {
        "status": "ok",
        "id": model_dir_name,
        "name": request.name,
        "file_size_bytes": file_size,
        "has_fitted_pkl": has_fitted_pkl,
        "message": f"Model '{request.name}' saved successfully.",
    }


@router.post("/load")
async def load_model(request: LoadModelRequest) -> Dict[str, Any]:
    """Load a previously saved model's results."""
    # H-D4: Validate model_id before path construction to prevent path traversal.
    model_id = validate_safe_id(request.model_id, "model_id")
    model_dir = SAVED_MODELS_DIR / model_id

    if not model_dir.exists() or not model_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Saved model '{request.model_id}' not found.")

    results_path = model_dir / "results.json"
    if not results_path.exists():
        raise HTTPException(
            status_code=404, detail=f"Results file missing for saved model '{request.model_id}'."
        )

    try:
        with open(results_path, "r") as f:
            results = json.load(f)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load results: {e}")

    # Check for fitted pkl availability (needed for predictions/forecasting)
    fitted_pkl_path = model_dir / "fitted.pkl"
    has_fitted_pkl = fitted_pkl_path.exists()

    return {
        "status": "ok",
        "model_id": request.model_id,
        "results": results,
        "has_fitted_pkl": has_fitted_pkl,
        "fitted_pkl_path": str(fitted_pkl_path) if has_fitted_pkl else None,
    }


@router.delete("/saved/{model_id}")
async def delete_saved_model(model_id: str) -> Dict[str, Any]:
    """Delete a saved model."""
    # Reject "", ".", "..", and separators before building the path: "." would
    # otherwise resolve to SAVED_MODELS_DIR itself and rmtree every saved model.
    if (
        not model_id
        or not model_id.strip()
        or model_id.strip() in (".", "..")
        or "/" in model_id
        or "\\" in model_id
    ):
        raise HTTPException(status_code=400, detail="Invalid model ID.")
    model_id = validate_safe_id(model_id, "model_id")
    model_dir = SAVED_MODELS_DIR / model_id

    # Must be strictly inside SAVED_MODELS_DIR (never the directory itself).
    root = SAVED_MODELS_DIR.resolve()
    resolved = model_dir.resolve()
    if resolved == root or root not in resolved.parents:
        raise HTTPException(status_code=400, detail="Invalid model ID.")

    if not model_dir.exists() or not model_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Saved model '{model_id}' not found.")

    shutil.rmtree(model_dir)

    return {
        "status": "ok",
        "message": f"Saved model '{model_id}' deleted.",
    }
