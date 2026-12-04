"""
Recipe routes for step management and recipe building.
"""

from fastapi import APIRouter, HTTPException
from typing import List, Dict, Any, Optional
from functools import lru_cache
from pydantic import BaseModel
import logging

from api.validation import validate_safe_id, validate_path_within_directory
from py_core.catalog import list_steps as catalog_list_steps
from services.feature_selection_catalogue import load_feature_selection_catalogue
from services.workflow_executor import (
    resolve_step_date_features,
    _parse_int_list,
    parse_columns_config,
)
from services.as_of import apply_as_of
from services.csv_dates import parse_date_like_columns

logger = logging.getLogger(__name__)

router = APIRouter()


class StepDefinition(BaseModel):
    """Definition of a recipe step."""

    type: str
    category: str
    description: str
    params: Dict[str, Any]


class RecipeStep(BaseModel):
    """A configured recipe step."""

    type: str
    columns: Dict[str, Any]
    params: Dict[str, Any]


class RecipeConfig(BaseModel):
    """Recipe configuration.

    Payload shape for ``POST /api/recipes/validate`` and callers of the
    internal recipe pipeline. The ``name`` field is used for labelling in
    saved-recipe lists and log messages; it's optional for validate-only
    calls and defaults to ``"unnamed"`` when omitted (L-P4-2).
    """

    name: Optional[str] = "unnamed"
    formula: str
    steps: List[RecipeStep]


class RecipeTemplate(BaseModel):
    """Recipe template."""

    id: str
    name: str
    description: str
    steps: List[RecipeStep]


class ValidationResult(BaseModel):
    """Result of validation."""

    valid: bool
    errors: List[str]
    warnings: List[str]


class RecommendRequest(BaseModel):
    """Request body for ``POST /api/recipes/recommend``.

    Mirrors the inputs of the ``recommend_recipe_steps`` rule engine in
    ``py_mcp/tools/recipes.py`` so the dashboard can surface "Recommended
    for your data" steps without re-implementing any rules.
    """

    dataset_id: str
    outcome: str
    model_type: Optional[str] = None
    intent: Optional[str] = None
    as_of: Optional[Dict[str, Any]] = None
    date_column: Optional[str] = None
    group_column: Optional[str] = None


class RecommendedStep(BaseModel):
    """A single recommended recipe step in one tier.

    Maps the engine's ``step_dict`` (keys ``step``/``columns``/``params``)
    plus its human-readable ``reason`` onto the shape the frontend depends
    on. ``columns`` is rendered as a comma-joined string (or ``None`` when
    the engine emits the default/all-columns selector) and ``params`` is the
    raw step parameter object (or ``None`` when empty).
    """

    step: str
    reason: str
    params: Optional[Dict[str, Any]] = None
    columns: Optional[str] = None


class RecommendResponse(BaseModel):
    """Tiered recipe-step recommendations.

    The three tiers come straight from the engine's priority field
    (``essential`` / ``recommended`` / ``optional``).
    """

    essential: List[RecommendedStep]
    recommended: List[RecommendedStep]
    optional: List[RecommendedStep]


# Step definitions registry
STEP_DEFINITIONS: Dict[str, StepDefinition] = {
    # Row Operations
    "step_sample": StepDefinition(
        type="step_sample",
        category="Row Operations",
        description="Random sampling of rows",
        params={
            "columns": {"type": "column_selector", "required": False},
            "size": {"type": "float", "default": 0.8, "min": 0, "max": 1},
            "replace": {"type": "boolean", "default": False},
        },
    ),
    "step_slice": StepDefinition(
        type="step_slice",
        category="Row Operations",
        description="Select rows by index range",
        params={
            "columns": {"type": "column_selector", "required": False},
            "start": {"type": "integer", "default": 0, "min": 0},
            "end": {"type": "integer", "default": 100, "min": 1},
        },
    ),
    "step_filter": StepDefinition(
        type="step_filter",
        category="Row Operations",
        description="Filter rows by condition",
        params={
            "columns": {"type": "column_selector", "required": False},
            "expr": {"type": "string", "required": True},
        },
    ),
    "step_naomit": StepDefinition(
        type="step_naomit",
        category="Row Operations",
        description="Remove rows with NA values",
        params={"columns": {"type": "column_selector", "required": True}},
    ),
    "step_rm": StepDefinition(
        type="step_rm",
        category="Row Operations",
        description="Remove specific columns from the data",
        params={"columns": {"type": "column_selector", "required": True}},
    ),
    # Imputation
    "step_impute_mean": StepDefinition(
        type="step_impute_mean",
        category="Imputation",
        description="Impute missing values with column mean",
        params={"columns": {"type": "column_selector", "required": True}},
    ),
    "step_impute_median": StepDefinition(
        type="step_impute_median",
        category="Imputation",
        description="Impute missing values with column median",
        params={"columns": {"type": "column_selector", "required": True}},
    ),
    "step_impute_mode": StepDefinition(
        type="step_impute_mode",
        category="Imputation",
        description="Impute missing values with column mode",
        params={"columns": {"type": "column_selector", "required": True}},
    ),
    "step_impute_knn": StepDefinition(
        type="step_impute_knn",
        category="Imputation",
        description="Impute missing values using k-nearest neighbors",
        params={
            "columns": {"type": "column_selector", "required": True},
            "neighbors": {"type": "integer", "default": 5, "min": 1, "max": 50},
        },
    ),
    "step_impute_bag": StepDefinition(
        type="step_impute_bag",
        category="Imputation",
        description="Impute missing values using bagging-based imputation",
        params={
            "columns": {"type": "column_selector", "required": True},
            "trees": {"type": "integer", "default": 25, "min": 5, "max": 100},
            "seed": {"type": "integer", "default": None},
        },
    ),
    "step_impute_linear": StepDefinition(
        type="step_impute_linear",
        category="Imputation",
        description="Impute missing values using linear interpolation. Useful for time series.",
        params={
            "columns": {"type": "column_selector", "required": True},
            "limit": {"type": "integer", "default": None},
            "limit_direction": {"type": "string", "default": "both"},
        },
    ),
    # NOTE: step_impute_roll - no executor handler yet; recipe method exists in py_recipes
    "step_impute_roll": StepDefinition(
        type="step_impute_roll",
        category="Imputation",
        description="Impute missing values using rolling window statistics",
        params={
            "columns": {"type": "column_selector", "required": True},
            "window": {"type": "integer", "default": 5, "min": 2, "max": 100},
            "statistic": {"type": "string", "default": "mean"},
        },
    ),
    "step_indicate_na": StepDefinition(
        type="step_indicate_na",
        category="Imputation",
        description="Create indicator columns for missing values",
        params={
            "columns": {"type": "column_selector", "required": True},
            "prefix": {"type": "string", "default": "na_"},
        },
    ),
    # Normalization
    "step_normalize": StepDefinition(
        type="step_normalize",
        category="Normalization",
        description="Normalize columns to zero mean and unit variance",
        params={"columns": {"type": "column_selector", "required": True}},
    ),
    "step_scale": StepDefinition(
        type="step_scale",
        category="Normalization",
        description="Scale columns to unit variance",
        params={"columns": {"type": "column_selector", "required": True}},
    ),
    "step_center": StepDefinition(
        type="step_center",
        category="Normalization",
        description="Center columns to zero mean",
        params={"columns": {"type": "column_selector", "required": True}},
    ),
    "step_range": StepDefinition(
        type="step_range",
        category="Normalization",
        description="Scale columns to a range [min_val, max_val]",
        params={
            "columns": {"type": "column_selector", "required": True},
            "min_val": {"type": "float", "default": 0},
            "max_val": {"type": "float", "default": 1},
        },
    ),
    # Time Series
    "step_lag": StepDefinition(
        type="step_lag",
        category="Time Series",
        description="Create lag features",
        params={
            "columns": {"type": "column_selector", "required": True},
            # Library API uses `lags` (plural). `lag` kept as a back-compat
            # alias in the executor (C-P3-4).
            "lags": {"type": "integer_list", "default": [1]},
            "group_by": {"type": "column_selector", "required": False},
        },
    ),
    "step_diff": StepDefinition(
        type="step_diff",
        category="Time Series",
        description="Create difference features",
        params={
            "columns": {"type": "column_selector", "required": True},
            "lag": {"type": "integer", "default": 1},
        },
    ),
    "step_rolling": StepDefinition(
        type="step_rolling",
        category="Time Series",
        description="Create rolling window features",
        params={
            "columns": {"type": "column_selector", "required": True},
            "window": {"type": "integer", "default": 7},
            "stats": {"type": "string_list", "default": ["mean"]},
            "closed": {"type": "string", "default": "left"},
            "group_by": {"type": "column_selector", "required": False},
        },
    ),
    "step_date": StepDefinition(
        type="step_date",
        category="Time Series",
        description="Extract date features (year, month, day, etc.)",
        params={
            "columns": {"type": "column_selector", "required": True},
            "features": {"type": "string_list", "default": ["year", "month", "day", "dow"]},
        },
    ),
    "step_lead": StepDefinition(
        type="step_lead",
        category="Time Series",
        description="Create lead features (future values)",
        params={
            "columns": {"type": "column_selector", "required": True},
            # Library API uses `leads` (plural), matching step_lag's `lags`.
            "leads": {"type": "integer_list", "default": [1]},
        },
    ),
    "step_ewm": StepDefinition(
        type="step_ewm",
        category="Time Series",
        description="Exponential weighted moving features",
        params={
            "columns": {"type": "column_selector", "required": True},
            "span": {"type": "integer", "default": 7, "min": 2, "max": 365},
            "statistics": {"type": "string_list", "default": ["mean"]},
        },
    ),
    "step_pct_change": StepDefinition(
        type="step_pct_change",
        category="Time Series",
        description="Percentage change features",
        params={
            "columns": {"type": "column_selector", "required": True},
            "periods": {"type": "integer", "default": 1, "min": 1, "max": 100},
        },
    ),
    "step_fourier": StepDefinition(
        type="step_fourier",
        category="Time Series",
        description="Fourier transform features for seasonality",
        params={
            "columns": {"type": "column_selector", "required": True},
            "period": {"type": "integer", "default": 365, "min": 2, "max": 1000},
            "K": {"type": "integer", "default": 3, "min": 1, "max": 20},
        },
    ),
    "step_holiday": StepDefinition(
        type="step_holiday",
        category="Time Series",
        description="Holiday indicator features",
        params={
            "columns": {"type": "column_selector", "required": True},
            "country": {"type": "string", "default": "US"},
        },
    ),
    # Encoding
    "step_dummy": StepDefinition(
        type="step_dummy",
        category="Encoding",
        description="Create dummy variables for categorical columns",
        params={
            "columns": {"type": "column_selector", "required": True},
            # NOTE: py_recipes' Recipe.step_dummy defaults one_hot=True, but
            # both the executor and this dispatcher's step_dummy branch (and
            # the frontend catalog) default to False (reference encoding) --
            # match that actual, consistently-applied dashboard default here.
            "one_hot": {"type": "boolean", "default": False},
        },
    ),
    "step_ordinal": StepDefinition(
        type="step_ordinal",
        category="Encoding",
        description="Encode categorical columns as ordinal integers",
        params={"columns": {"type": "column_selector", "required": True}},
    ),
    "step_integer": StepDefinition(
        type="step_integer",
        category="Encoding",
        description="Integer encoding for categorical columns",
        params={"columns": {"type": "column_selector", "required": True}},
    ),
    "step_lencode_bayes": StepDefinition(
        type="step_lencode_bayes",
        category="Encoding",
        description=(
            "Empirical-Bayes shrinkage of category means toward the grand mean. "
            "Does not replace step_target_encode."
        ),
        params={
            "columns": {"type": "column_selector", "required": True},
            "prior_count": {"type": "float", "default": 5.0, "min": 0.1},
        },
    ),
    "step_lencode_glm": StepDefinition(
        type="step_lencode_glm",
        category="Encoding",
        description=(
            "Ridge regression of a numeric outcome on one-hot category levels. "
            "Not a binomial GLM."
        ),
        params={
            "columns": {"type": "column_selector", "required": True},
            "alpha": {"type": "float", "default": 1.0, "min": 0},
        },
    ),
    "step_lencode_mixed": StepDefinition(
        type="step_lencode_mixed",
        category="Encoding",
        description=(
            "Method-of-moments partial pooling of category means. Not a MixedLM fit."
        ),
        params={"columns": {"type": "column_selector", "required": True}},
    ),
    "step_novel": StepDefinition(
        type="step_novel",
        category="Encoding",
        description="Handle novel factor levels in categorical columns",
        params={
            "columns": {"type": "column_selector", "required": True},
            "novel_label": {"type": "string", "default": "new"},
        },
    ),
    "step_other": StepDefinition(
        type="step_other",
        category="Encoding",
        description="Collapse rare categories into 'other' level",
        params={
            "columns": {"type": "column_selector", "required": True},
            "threshold": {"type": "float", "default": 0.05, "min": 0, "max": 1},
            "other_label": {"type": "string", "default": "other"},
        },
    ),
    "step_unknown": StepDefinition(
        type="step_unknown",
        category="Encoding",
        description="Handle unknown factor levels in categorical columns",
        params={
            "columns": {"type": "column_selector", "required": True},
            "unknown_label": {"type": "string", "default": "unknown"},
        },
    ),
    "step_discretize": StepDefinition(
        type="step_discretize",
        category="Encoding",
        description="Discretize continuous variables into bins",
        params={
            "columns": {"type": "column_selector", "required": True},
            "num_breaks": {"type": "integer", "default": 4, "min": 2, "max": 20},
            "min_unique": {"type": "integer", "default": 10, "min": 2, "max": 100},
        },
    ),
    # Feature Engineering
    "step_poly": StepDefinition(
        type="step_poly",
        category="Feature Engineering",
        description="Create polynomial features",
        params={
            "columns": {"type": "column_selector", "required": True},
            "degree": {"type": "integer", "default": 2, "min": 2, "max": 5},
        },
    ),
    "step_interact": StepDefinition(
        type="step_interact",
        category="Feature Engineering",
        description="Create interaction features",
        params={"columns": {"type": "column_selector", "required": True}},
    ),
    # NOTE: step_spline_b - no executor handler; use step_bs instead
    "step_spline_b": StepDefinition(
        type="step_spline_b",
        category="Feature Engineering",
        description="B-spline basis expansion",
        params={
            "columns": {"type": "column_selector", "required": True},
            "deg_free": {"type": "integer", "default": 5, "min": 2, "max": 20},
            "degree": {"type": "integer", "default": 3, "min": 1, "max": 5},
        },
    ),
    "step_mutate": StepDefinition(
        type="step_mutate",
        category="Feature Engineering",
        description="Create new columns via custom expressions",
        params={
            "columns": {"type": "column_selector", "required": False},
            "expressions": {"type": "dict", "default": {}},
        },
    ),
    "step_ratio": StepDefinition(
        type="step_ratio",
        category="Feature Engineering",
        description="Create ratio features from numerator and denominator columns",
        params={
            "columns": {"type": "column_selector", "required": True},
            "denom_cols": {"type": "column_selector", "required": True},
        },
    ),
    # Splines
    "step_ns": StepDefinition(
        type="step_ns",
        category="Feature Engineering",
        description="Natural spline basis expansion",
        params={
            "columns": {"type": "column_selector", "required": True},
            "deg_free": {"type": "integer", "default": 5, "min": 2, "max": 20},
        },
    ),
    "step_bs": StepDefinition(
        type="step_bs",
        category="Feature Engineering",
        description="B-spline basis expansion",
        params={
            "columns": {"type": "column_selector", "required": True},
            "deg_free": {"type": "integer", "default": 5, "min": 2, "max": 20},
            "degree": {"type": "integer", "default": 3, "min": 1, "max": 5},
        },
    ),
    # Dimension Reduction
    "step_pca": StepDefinition(
        type="step_pca",
        category="Dimension Reduction",
        description="Apply PCA to reduce dimensions",
        params={
            "columns": {"type": "column_selector", "required": True},
            "num_comp": {"type": "integer", "default": 5, "min": 1, "max": 50},
        },
    ),
    "step_ica": StepDefinition(
        type="step_ica",
        category="Dimension Reduction",
        description="Apply Independent Component Analysis (ICA)",
        params={
            "columns": {"type": "column_selector", "required": True},
            "num_comp": {"type": "integer", "default": 5, "min": 1, "max": 50},
        },
    ),
    "step_pls": StepDefinition(
        type="step_pls",
        category="Dimension Reduction",
        description="Apply Partial Least Squares (PLS)",
        params={
            "columns": {"type": "column_selector", "required": True},
            "num_comp": {"type": "integer", "default": 5, "min": 1, "max": 50},
        },
    ),
    "step_kpca": StepDefinition(
        type="step_kpca",
        category="Dimension Reduction",
        description="Apply Kernel PCA with nonlinear dimensionality reduction",
        params={
            "columns": {"type": "column_selector", "required": True},
            "num_comp": {"type": "integer", "default": 5, "min": 1, "max": 50},
            "kernel": {"type": "string", "default": "rbf"},
            "gamma": {"type": "float", "default": None},
        },
    ),
    "step_pca_sparse": StepDefinition(
        type="step_pca_sparse",
        category="Dimension Reduction",
        description="Sparse PCA (sklearn SparsePCA). Unsupervised L1-sparse components.",
        params={
            "columns": {"type": "column_selector", "required": True},
            "num_comp": {"type": "integer", "default": 2, "min": 1, "max": 50},
            "alpha": {"type": "float", "default": 1.0, "min": 0},
        },
    ),
    "step_umap": StepDefinition(
        type="step_umap",
        category="Dimension Reduction",
        description="UMAP embedding. Requires the optional umap extra (umap-learn).",
        params={
            "columns": {"type": "column_selector", "required": True},
            "n_neighbors": {"type": "integer", "default": 15, "min": 2, "max": 100},
            "n_components": {"type": "integer", "default": 2, "min": 1, "max": 50},
            "min_dist": {"type": "float", "default": 0.1, "min": 0, "max": 1},
        },
    ),
    # Feature Selection
    "step_corr": StepDefinition(
        type="step_corr",
        category="Feature Selection",
        description="Remove highly correlated features",
        params={
            "columns": {"type": "column_selector", "required": True},
            "threshold": {"type": "float", "default": 0.9, "min": 0, "max": 1},
        },
    ),
    "step_zv": StepDefinition(
        type="step_zv",
        category="Feature Selection",
        description="Remove zero-variance features",
        params={"columns": {"type": "column_selector", "required": True}},
    ),
    "step_nzv": StepDefinition(
        type="step_nzv",
        category="Feature Selection",
        description="Remove near-zero-variance features",
        params={
            "columns": {"type": "column_selector", "required": True},
            "freq_cut": {"type": "float", "default": 95 / 5},
            "unique_cut": {"type": "float", "default": 10},
        },
    ),
    "step_select_lasso": StepDefinition(
        type="step_select_lasso",
        category="Feature Selection",
        description="LASSO-based feature selection with L1 regularization",
        params={
            "columns": {"type": "column_selector", "required": True},
            "penalty": {"type": "float", "default": 0.1, "min": 0.001, "max": 10},
            "threshold": {"type": "float", "default": 0.01, "min": 0, "max": 1},
        },
    ),
    "step_select_permutation": StepDefinition(
        type="step_select_permutation",
        category="Feature Selection",
        # Library: step_select_permutation(outcome, model, threshold, top_n, ...)
        # — `outcome` and `model` are required (H-P4-1 / M-P4-4).
        description="Permutation importance-based feature selection",
        params={
            "outcome": {"type": "string", "required": True},
            "model": {"type": "string", "default": "rf"},  # rf / gbm / linear
            "columns": {"type": "column_selector", "required": False},
            "top_n": {"type": "integer", "default": 10, "min": 1, "max": 100},
            "n_repeats": {"type": "integer", "default": 10, "min": 1, "max": 100},
            # M-P4-6: user-controllable internal RF size. Default 50 matches
            # the prior hardcode in workflow_executor.
            "n_estimators": {"type": "integer", "default": 50, "min": 5, "max": 500},
            "cv_folds": {"type": "integer", "default": 5, "min": 2, "max": 10},
            "cv_type": {
                "type": "string",
                "default": "timeseries",
                "enum": ["timeseries", "blocked", "kfold"],  # L-P4-3
            },
            "cv_gap": {"type": "integer", "default": 0, "min": 0, "max": 20},
        },
    ),
    "step_select_univariate": StepDefinition(
        type="step_select_univariate",
        category="Feature Selection",
        description="Univariate statistical feature selection",
        params={
            "columns": {"type": "column_selector", "required": True},
            "score_func": {"type": "string", "default": "f_regression"},
            "k": {"type": "integer", "default": 10, "min": 1, "max": 100},
        },
    ),
    "step_select_variance_threshold": StepDefinition(
        type="step_select_variance_threshold",
        category="Feature Selection",
        description="Remove features with variance below threshold",
        params={
            "columns": {"type": "column_selector", "required": True},
            "threshold": {"type": "float", "default": 0.0, "min": 0, "max": 1},
        },
    ),
    "step_select_corr": StepDefinition(
        type="step_select_corr",
        category="Feature Selection",
        description="Remove features with high correlation to other features",
        params={
            "columns": {"type": "column_selector", "required": True},
            "threshold": {"type": "float", "default": 0.9, "min": 0, "max": 1},
        },
    ),
    # Library names for the desirability blend. step_select_auto is the
    # implementation; the plural R names and their singular spellings delegate
    # to it. All five are Recipe methods and must stay in this catalog.
    "step_select_auto": StepDefinition(
        type="step_select_auto",
        category="Feature Selection",
        description="Blend correlation, variance, and mutual information by desirability",
        params={
            "outcome": {"type": "string", "required": True},
            "scores": {"type": "string", "default": "corr"},
            "prop_terms": {"type": "float", "default": 0.5, "min": 0.05, "max": 1},
            "top_n": {"type": "integer", "min": 1, "max": 100},
        },
    ),
    "step_predictors_best": StepDefinition(
        type="step_predictors_best",
        category="Feature Selection",
        description="Keep the highest-scoring predictors. Same selection as step_select_auto",
        params={
            "outcome": {"type": "string", "required": True},
            "scores": {"type": "string", "default": "corr"},
            "prop_terms": {"type": "float", "default": 0.5, "min": 0.05, "max": 1},
            "top_n": {"type": "integer", "min": 1, "max": 100},
        },
    ),
    "step_predictor_best": StepDefinition(
        type="step_predictor_best",
        category="Feature Selection",
        description="Singular spelling of step_predictors_best",
        params={
            "outcome": {"type": "string", "required": True},
            "scores": {"type": "string", "default": "corr"},
            "prop_terms": {"type": "float", "default": 0.5, "min": 0.05, "max": 1},
            "top_n": {"type": "integer", "min": 1, "max": 100},
        },
    ),
    "step_predictors_desirability": StepDefinition(
        type="step_predictors_desirability",
        category="Feature Selection",
        description="Blend correlation, variance, and mutual information by desirability",
        params={
            "outcome": {"type": "string", "required": True},
            "scores": {"type": "string", "default": "corr,variance,mutual_info"},
            "prop_terms": {"type": "float", "default": 0.5, "min": 0.05, "max": 1},
            "top_n": {"type": "integer", "min": 1, "max": 100},
        },
    ),
    "step_predictor_desirability": StepDefinition(
        type="step_predictor_desirability",
        category="Feature Selection",
        description="Singular spelling of step_predictors_desirability",
        params={
            "outcome": {"type": "string", "required": True},
            "scores": {"type": "string", "default": "corr,variance,mutual_info"},
            "prop_terms": {"type": "float", "default": 0.5, "min": 0.05, "max": 1},
            "top_n": {"type": "integer", "min": 1, "max": 100},
        },
    ),
    "step_predictor_retain": StepDefinition(
        type="step_predictor_retain",
        category="Feature Selection",
        description=(
            "Keep predictors whose filter scores satisfy a boolean expression, e.g. "
            "'cor_pearson > 0.3 | roc_auc > 0.6'. Scores (py_recipes.filter_scores): "
            "cor_pearson, cor_spearman, variance, aov_fstat, aov_pval, roc_auc, mutual_info, "
            "info_gain, gain_ratio, symmetrical_uncertainty, chisq_pval, fisher_pval, "
            "imp_rf, imp_rf_permutation, imp_rf_conditional"
        ),
        params={
            "expression": {
                "type": "string",
                "required": True,
                "default": "cor_pearson > 0.3 | roc_auc > 0.6",
            },
            "outcome": {"type": "string"},
        },
    ),
    "step_rfe": StepDefinition(
        type="step_rfe",
        category="Feature Selection",
        # Library: step_rfe(outcome, n_features=None, step=1, estimator=None)
        # — no `columns` param (H-P4-1).
        description="Recursive Feature Elimination (RFE) for feature selection",
        params={
            "outcome": {"type": "string", "required": True},
            "n_features": {"type": "integer", "default": 10, "min": 1, "max": 100},
            "step": {"type": "integer", "default": 1, "min": 1, "max": 10},
            "estimator": {"type": "string", "default": "linear"},  # linear / rf / gbm (M-P4-2)
        },
    ),
    "step_vif": StepDefinition(
        type="step_vif",
        category="Feature Selection",
        description="Remove features with high Variance Inflation Factor (VIF)",
        params={
            "columns": {"type": "column_selector", "required": True},
            "threshold": {"type": "float", "default": 10.0, "min": 1, "max": 100},
            "method": {"type": "string", "default": "standard"},
        },
    ),
    "step_filter_missing": StepDefinition(
        type="step_filter_missing",
        category="Feature Selection",
        description="Filter features by proportion of missing values",
        params={
            "columns": {"type": "column_selector", "required": True},
            "threshold": {"type": "float", "default": 0.5, "min": 0, "max": 1},
        },
    ),
    "step_select_shap": StepDefinition(
        type="step_select_shap",
        category="Feature Selection",
        # Library: step_select_shap(outcome, model, threshold, top_n, ...) —
        # no `columns` (H-P4-1).
        description="SHAP-based feature selection using model-agnostic interpretability",
        params={
            "outcome": {"type": "string", "required": True},
            "model": {"type": "string", "default": "rf"},  # rf / gbm / linear
            "threshold": {"type": "float", "default": 0.01, "min": 0, "max": 1},
            "top_n": {"type": "integer", "default": None, "min": 1, "max": 100},
            # M-P4-6: user-controllable internal RF size for the SHAP model.
            "n_estimators": {"type": "integer", "default": 50, "min": 5, "max": 500},
        },
    ),
    # Causal Selection
    "step_select_pcmci": StepDefinition(
        type="step_select_pcmci",
        category="Causal Selection",
        description="PCMCI causal discovery algorithm for time series",
        params={
            "columns": {"type": "column_selector", "required": True},
            "pc_alpha": {"type": "float", "default": 0.05, "min": 0.001, "max": 0.5},
            "tau_max": {"type": "integer", "default": 5, "min": 1, "max": 20},
        },
    ),
    "step_select_varlingam": StepDefinition(
        type="step_select_varlingam",
        category="Causal Selection",
        description="VARLiNGAM causal discovery for vector autoregression",
        params={
            "columns": {"type": "column_selector", "required": True},
            "lags": {"type": "integer", "default": 5, "min": 1, "max": 20},
        },
    ),
    "step_select_corr_cluster": StepDefinition(
        type="step_select_corr_cluster",
        category="Feature Selection",
        description="Groups correlated features into clusters and selects a representative from each",
        params={
            "outcome": {"type": "string", "required": True},
            "threshold": {"type": "float", "default": 0.8, "min": 0.0, "max": 1.0},
            "corr_method": {"type": "string", "default": "pearson"},
            "linkage": {"type": "string", "default": "ward"},
            "representative": {"type": "string", "default": "max_target_corr"},
        },
    ),
    "step_select_ts_cv": StepDefinition(
        type="step_select_ts_cv",
        category="Feature Selection",
        description="Selects features based on cross-validated importance using time series CV",
        params={
            "outcome": {"type": "string", "required": True},
            "top_n": {"type": "integer", "default": 10, "min": 1},
            "n_splits": {"type": "integer", "default": 5, "min": 2},
        },
    ),
    # Transformations
    "step_log": StepDefinition(
        type="step_log",
        category="Transformations",
        description="Apply log transformation",
        params={
            "columns": {"type": "column_selector", "required": True},
            "offset": {"type": "float", "default": 0},
        },
    ),
    "step_sqrt": StepDefinition(
        type="step_sqrt",
        category="Transformations",
        description="Apply square root transformation",
        params={"columns": {"type": "column_selector", "required": True}},
    ),
    "step_boxcox": StepDefinition(
        type="step_boxcox",
        category="Transformations",
        description="Apply Box-Cox transformation",
        params={"columns": {"type": "column_selector", "required": True}},
    ),
    "step_yeojohnson": StepDefinition(
        type="step_yeojohnson",
        category="Transformations",
        description="Apply Yeo-Johnson transformation (supports negative values)",
        params={"columns": {"type": "column_selector", "required": True}},
    ),
    "step_inverse": StepDefinition(
        type="step_inverse",
        category="Transformations",
        description="Apply inverse transformation (1/x)",
        params={
            "columns": {"type": "column_selector", "required": True},
            "offset": {"type": "float", "default": 0},
        },
    ),
    # Financial Indicators
    # NOTE: step_macd/rsi/bollinger/atr/adx/sma/ema - no individual executor handlers;
    # use step_oscillators (MACD+RSI), step_volatility (ATR+Bollinger), step_trend (SMA+EMA+ADX) instead
    "step_macd": StepDefinition(
        type="step_macd",
        category="Financial Indicators",
        description="Moving Average Convergence Divergence (MACD) indicator",
        params={
            "columns": {"type": "column_selector", "required": True},
            "fast_period": {"type": "integer", "default": 12, "min": 2, "max": 50},
            "slow_period": {"type": "integer", "default": 26, "min": 2, "max": 100},
            "signal_period": {"type": "integer", "default": 9, "min": 2, "max": 50},
        },
    ),
    "step_rsi": StepDefinition(
        type="step_rsi",
        category="Financial Indicators",
        description="Relative Strength Index (RSI) oscillator",
        params={
            "columns": {"type": "column_selector", "required": True},
            "period": {"type": "integer", "default": 14, "min": 2, "max": 100},
        },
    ),
    "step_bollinger": StepDefinition(
        type="step_bollinger",
        category="Financial Indicators",
        description="Bollinger Bands volatility indicator",
        params={
            "columns": {"type": "column_selector", "required": True},
            "period": {"type": "integer", "default": 20, "min": 2, "max": 100},
            "std_dev": {"type": "float", "default": 2.0, "min": 0.5, "max": 5.0},
        },
    ),
    "step_atr": StepDefinition(
        type="step_atr",
        category="Financial Indicators",
        description="Average True Range (ATR) volatility indicator",
        params={
            "columns": {"type": "column_selector", "required": True},
            "period": {"type": "integer", "default": 14, "min": 2, "max": 100},
        },
    ),
    "step_adx": StepDefinition(
        type="step_adx",
        category="Financial Indicators",
        description="Average Directional Index (ADX) trend indicator",
        params={
            "columns": {"type": "column_selector", "required": True},
            "period": {"type": "integer", "default": 14, "min": 2, "max": 100},
        },
    ),
    "step_sma": StepDefinition(
        type="step_sma",
        category="Financial Indicators",
        description="Simple Moving Average (SMA)",
        params={
            "columns": {"type": "column_selector", "required": True},
            "period": {"type": "integer", "default": 20, "min": 2, "max": 365},
        },
    ),
    "step_ema": StepDefinition(
        type="step_ema",
        category="Financial Indicators",
        description="Exponential Moving Average (EMA)",
        params={
            "columns": {"type": "column_selector", "required": True},
            "period": {"type": "integer", "default": 20, "min": 2, "max": 365},
            "span": {"type": "integer", "default": None},
        },
    ),
    # Advanced Feature Selection
    "step_select_genetic_algorithm": StepDefinition(
        type="step_select_genetic_algorithm",
        category="Feature Selection",
        description="Genetic algorithm-based feature selection with optional NSGA-II multi-objective optimization",
        params={
            "columns": {"type": "column_selector", "required": True},
            "metric": {"type": "string", "default": "rmse"},
            "maximize": {"type": "boolean", "default": False},
            "top_n": {"type": "integer", "default": 10, "min": 1, "max": 100},
            "population_size": {"type": "integer", "default": 50, "min": 10, "max": 200},
            "generations": {"type": "integer", "default": 100, "min": 10, "max": 500},
            "mutation_rate": {"type": "float", "default": 0.1, "min": 0.01, "max": 0.5},
            "crossover_rate": {"type": "float", "default": 0.8, "min": 0.5, "max": 1.0},
            "cv_folds": {"type": "integer", "default": 5, "min": 2, "max": 10},
            "use_nsga2": {"type": "boolean", "default": False},
        },
    ),
    # Advanced Feature Extraction
    "step_safe_v2": StepDefinition(
        type="step_safe_v2",
        category="Feature Engineering",
        description="SAFE v2: Surrogate Assisted Feature Extraction with changepoint detection",
        params={
            "columns": {"type": "column_selector", "required": True},
            "penalty": {"type": "float", "default": 10.0, "min": 1.0, "max": 100.0},
            "top_n": {"type": "integer", "default": None, "min": 1, "max": 100},
            "max_thresholds": {"type": "integer", "default": 5, "min": 1, "max": 20},
            "keep_original_cols": {"type": "boolean", "default": True},
            "grid_resolution": {"type": "integer", "default": 100, "min": 10, "max": 1000},
            "feature_type": {"type": "string", "default": "both"},
            "output_mode": {"type": "string", "default": "dummies"},
            "importance_method": {"type": "string", "default": "lasso"},
        },
    ),
    # Advanced Time Series
    # NOTE: step_detect_regime - no executor handler yet; recipe method exists in py_recipes
    "step_detect_regime": StepDefinition(
        type="step_detect_regime",
        category="Time Series",
        description="Detect changepoints and regime shifts using ruptures library",
        # Param names must match py_recipes.steps.step_regime.StepDetectRegime
        # (model / n_bkps / penalty / min_size) — not ruptures-native aliases
        # (method / n_changepoints / pen / min_segment_size) the schema used
        # before (C-P3-2).
        params={
            "columns": {"type": "column_selector", "required": True},
            "model": {"type": "string", "default": "l2"},
            "n_bkps": {"type": "integer", "default": 3, "min": 1, "max": 50},
            "penalty": {"type": "float", "default": 3.0, "min": 0, "max": 100},
            "min_size": {"type": "integer", "default": 10, "min": 2, "max": 100},
        },
    ),
    "step_stationary": StepDefinition(
        type="step_stationary",
        category="Time Series",
        description="Apply transformations to achieve stationarity in time series",
        params={
            "columns": {"type": "column_selector", "required": True},
            # Library param is `test` (adf/kpss/both), not `method`.
            "test": {"type": "string", "default": "adf"},
            "max_diff": {"type": "integer", "default": 2},
            "alpha": {"type": "float", "default": 0.05},
            "group_by": {"type": "column_selector", "required": False},
            "suffix": {"type": "string", "default": "_diff"},
            "keep_original": {"type": "boolean", "default": True},
        },
    ),
    # NOTE: step_cointegration - no executor handler yet; use step_select_cointegration for selection
    # Advanced Feature Selection
    # NOTE: step_select_ensemble - no executor handler yet; recipe method exists in py_recipes
    "step_select_ensemble": StepDefinition(
        type="step_select_ensemble",
        category="Feature Selection",
        description="Combine multiple selection methods via voting, Borda count, or rank aggregation",
        params={
            "columns": {"type": "column_selector", "required": True},
            "aggregation": {"type": "string", "default": "voting"},
            "top_n": {"type": "integer", "default": 10, "min": 1, "max": 100},
        },
    ),
    # NOTE: step_select_consensus_boruta - no executor handler yet; recipe method exists in py_recipes
    "step_select_consensus_boruta": StepDefinition(
        type="step_select_consensus_boruta",
        category="Feature Selection",
        description="Boruta feature selection with consensus across multiple iterations",
        params={
            "columns": {"type": "column_selector", "required": True},
            "n_iterations": {"type": "integer", "default": 5, "min": 2, "max": 20},
            "perc": {"type": "integer", "default": 100, "min": 50, "max": 100},
            "alpha": {"type": "float", "default": 0.05, "min": 0.01, "max": 0.2},
        },
    ),
    # NOTE: step_select_monotonic - no executor handler yet; recipe method exists in py_recipes
    "step_select_monotonic": StepDefinition(
        type="step_select_monotonic",
        category="Feature Selection",
        description="Select features with monotonic relationship to outcome",
        params={
            "columns": {"type": "column_selector", "required": True},
            "direction": {"type": "string", "default": "any"},
            "threshold": {"type": "float", "default": 0.8, "min": 0, "max": 1},
        },
    ),
    # NOTE: step_select_screening - no executor handler yet; recipe method exists in py_recipes
    "step_select_screening": StepDefinition(
        type="step_select_screening",
        category="Feature Selection",
        description="Fast initial screening followed by detailed feature selection",
        params={
            "columns": {"type": "column_selector", "required": True},
            "stage1_method": {"type": "string", "default": "correlation"},
            "stage2_method": {"type": "string", "default": "shap"},
            "stage1_threshold": {"type": "float", "default": 0.5, "min": 0, "max": 1},
        },
    ),
    # NOTE: step_select_regime_aware - no executor handler yet; recipe method exists in py_recipes
    "step_select_regime_aware": StepDefinition(
        type="step_select_regime_aware",
        category="Feature Selection",
        description="Feature selection considering regime/changepoint structure",
        params={
            "columns": {"type": "column_selector", "required": True},
            "regime_col": {"type": "string", "default": None},
        },
    ),
    # NOTE: step_select_aggregator - no executor handler yet; recipe method exists in py_recipes
    "step_select_aggregator": StepDefinition(
        type="step_select_aggregator",
        category="Feature Selection",
        description="Meta-selector combining results from multiple selection methods",
        params={
            "columns": {"type": "column_selector", "required": True},
            "aggregation_strategy": {"type": "string", "default": "voting"},
            "min_votes": {"type": "integer", "default": 2, "min": 1, "max": 10},
        },
    ),
    "step_select_two_stage": StepDefinition(
        type="step_select_two_stage",
        category="Feature Selection",
        description="Run selector A then selector B on the remaining columns (e.g. VIF then Lasso)",
        params={
            "first": {"type": "string", "default": "vif"},
            "second": {"type": "string", "default": "lasso"},
            "first_threshold": {"type": "float", "default": None},
            "second_top_n": {"type": "integer", "default": None},
        },
    ),
    "step_select_granger": StepDefinition(
        type="step_select_granger",
        category="Feature Selection",
        description="Select features using Granger causality tests (bidirectional support)",
        params={
            "columns": {"type": "column_selector", "required": True},
            "max_lag": {"type": "integer", "default": 5, "min": 1, "max": 20},
            "alpha": {"type": "float", "default": 0.05, "min": 0.01, "max": 0.2},
            "bidirectional": {"type": "boolean", "default": False},
        },
    ),
    # --- Encoding steps handled by executor ---
    "step_one_hot": StepDefinition(
        type="step_one_hot",
        category="Encoding",
        description="One-hot encode categorical columns (alias for step_dummy with one_hot=True)",
        params={"columns": {"type": "column_selector", "required": True}},
    ),
    "step_target": StepDefinition(
        type="step_target",
        category="Encoding",
        description="Target encoding for categorical columns (falls back to dummy encoding)",
        params={
            "columns": {"type": "column_selector", "required": True},
            "smoothing": {"type": "float", "default": 1.0, "min": 0, "max": 100},
        },
    ),
    "step_bin": StepDefinition(
        type="step_bin",
        category="Encoding",
        description="Bin continuous variables into discrete groups",
        params={
            "columns": {"type": "column_selector", "required": True},
            "num_bins": {"type": "integer", "default": 5, "min": 2, "max": 50},
            "method": {"type": "string", "default": "uniform"},
        },
    ),
    "step_cut": StepDefinition(
        type="step_cut",
        category="Encoding",
        description="Cut continuous variables into categories at specified breakpoints",
        params={
            "columns": {"type": "column_selector", "required": True},
            "breaks": {"type": "integer", "default": 4, "min": 2, "max": 20},
        },
    ),
    "step_percentile": StepDefinition(
        type="step_percentile",
        category="Encoding",
        description="Convert values to percentile ranks",
        params={"columns": {"type": "column_selector", "required": True}},
    ),
    # --- Feature Engineering steps handled by executor ---
    "step_spline": StepDefinition(
        type="step_spline",
        category="Feature Engineering",
        description="Natural spline basis expansion (alias for step_ns)",
        params={
            "columns": {"type": "column_selector", "required": True},
            "deg_free": {"type": "integer", "default": 3, "min": 2, "max": 20},
        },
    ),
    "step_harmonic": StepDefinition(
        type="step_harmonic",
        category="Feature Engineering",
        description="Create harmonic (sine/cosine) features for cyclic data",
        params={
            "columns": {"type": "column_selector", "required": True},
            "frequency": {"type": "integer", "default": 1, "min": 1, "max": 100},
            "cycle_size": {"type": "integer", "default": 12, "min": 2, "max": 1000},
        },
    ),
    "step_h_stat": StepDefinition(
        type="step_h_stat",
        category="Feature Engineering",
        description="Compute Friedman's H-statistic for interaction detection",
        params={"columns": {"type": "column_selector", "required": True}},
    ),
    "step_eix": StepDefinition(
        type="step_eix",
        category="Feature Engineering",
        description=(
            "EIX: fit a small XGBoost/LightGBM booster on the training rows inside "
            "prep, then keep the highest-gain variables and create parent x child "
            "interaction features from its tree structure"
        ),
        params={
            "engine": {"type": "select", "options": ["xgboost", "lightgbm"], "default": "xgboost"},
            "trees": {"type": "integer", "default": 50},
            "tree_depth": {"type": "integer", "default": 3},
            "option": {
                "type": "select",
                "options": ["both", "variables", "interactions"],
                "default": "both",
            },
            "top_n": {"type": "integer", "default": None},
            "min_gain": {"type": "number", "default": 0.0},
            "create_interactions": {"type": "boolean", "default": True},
            "keep_original_cols": {"type": "boolean", "default": False},
        },
    ),
    "step_splitwise": StepDefinition(
        type="step_splitwise",
        category="Feature Engineering",
        description="Split data processing by group column",
        params={
            "columns": {"type": "column_selector", "required": True},
            "by": {"type": "string", "required": True},
        },
    ),
    "step_safe": StepDefinition(
        type="step_safe",
        category="Feature Engineering",
        description="SAFE: Surrogate Assisted Feature Extraction",
        params={"columns": {"type": "column_selector", "required": True}},
    ),
    # --- Time Series steps handled by executor ---
    "step_expanding": StepDefinition(
        type="step_expanding",
        category="Time Series",
        description="Create expanding window features (cumulative statistics)",
        params={
            "columns": {"type": "column_selector", "required": True},
            "statistic": {"type": "string", "default": "mean"},
        },
    ),
    "step_timeseries_signature": StepDefinition(
        type="step_timeseries_signature",
        category="Time Series",
        description="Extract comprehensive time series signature features from datetime column",
        params={"columns": {"type": "column_selector", "required": True}},
    ),
    "step_best_lag": StepDefinition(
        type="step_best_lag",
        category="Time Series",
        description="Automatically select optimal lag features based on correlation with outcome",
        params={
            "columns": {"type": "column_selector", "required": True},
            "max_lag": {"type": "integer", "default": 10, "min": 1, "max": 100},
        },
    ),
    "step_detrend": StepDefinition(
        type="step_detrend",
        category="Time Series",
        description="Remove trend component from time series",
        params={
            "columns": {"type": "column_selector", "required": True},
            "method": {"type": "string", "default": "linear"},
        },
    ),
    "step_deseasonalize": StepDefinition(
        type="step_deseasonalize",
        category="Time Series",
        description="Remove seasonal component from time series",
        params={
            "columns": {"type": "column_selector", "required": True},
            "period": {"type": "integer", "default": 12, "min": 2, "max": 365},
        },
    ),
    "step_volatility_ewm": StepDefinition(
        type="step_volatility_ewm",
        category="Time Series",
        description="Compute exponentially weighted moving volatility",
        params={
            "columns": {"type": "column_selector", "required": True},
            "span": {"type": "integer", "default": 20, "min": 2, "max": 365},
        },
    ),
    "step_weight_time_decay": StepDefinition(
        type="step_weight_time_decay",
        category="Time Series",
        description="Apply time-decay weighting to observations",
        params={
            "columns": {"type": "column_selector", "required": True},
            "decay": {"type": "float", "default": 0.95, "min": 0.5, "max": 1.0},
        },
    ),
    "step_permutation_entropy": StepDefinition(
        type="step_permutation_entropy",
        category="Time Series",
        description="Compute permutation entropy as a complexity measure",
        params={
            "columns": {"type": "column_selector", "required": True},
            "order": {"type": "integer", "default": 3, "min": 2, "max": 10},
            "delay": {"type": "integer", "default": 1, "min": 1, "max": 10},
        },
    ),
    # --- DateTime steps handled by executor ---
    "step_dt_features": StepDefinition(
        type="step_dt_features",
        category="Time Series",
        description="Extract datetime features (year, month, day, dayofweek, etc.)",
        params={
            "columns": {"type": "column_selector", "required": True},
            "features": {"type": "string_list", "default": ["year", "month", "day", "dayofweek"]},
        },
    ),
    "step_dt_discretiser": StepDefinition(
        type="step_dt_discretiser",
        category="Time Series",
        description="Discretize datetime column into period bins",
        params={
            "columns": {"type": "column_selector", "required": True},
            "period": {"type": "string", "default": "month"},
        },
    ),
    # --- Financial steps handled by executor (grouped indicators) ---
    "step_trend": StepDefinition(
        type="step_trend",
        category="Financial Indicators",
        description="Trend indicators (SMA, EMA, ADX) computed together",
        params={
            "columns": {"type": "column_selector", "required": True},
            "periods": {"type": "integer_list", "default": [5, 20, 50]},
        },
    ),
    "step_volatility": StepDefinition(
        type="step_volatility",
        category="Financial Indicators",
        description="Volatility indicators (ATR, Bollinger Bands) computed together",
        params={
            "columns": {"type": "column_selector", "required": True},
            "window": {"type": "integer", "default": 14, "min": 2, "max": 365},
        },
    ),
    "step_oscillators": StepDefinition(
        type="step_oscillators",
        category="Financial Indicators",
        description="Oscillator indicators (MACD, RSI) computed together",
        params={
            "columns": {"type": "column_selector", "required": True},
            "window": {"type": "integer", "default": 14, "min": 2, "max": 100},
        },
    ),
    "step_risk": StepDefinition(
        type="step_risk",
        category="Financial Indicators",
        description="Risk metrics (VaR, CVaR) for financial time series",
        params={
            "columns": {"type": "column_selector", "required": True},
            "window": {"type": "integer", "default": 252, "min": 20, "max": 1000},
            "confidence": {"type": "float", "default": 0.95, "min": 0.8, "max": 0.999},
        },
    ),
    "step_fractional_diff": StepDefinition(
        type="step_fractional_diff",
        category="Financial Indicators",
        description="Fractional differencing to achieve stationarity while preserving memory",
        params={
            "columns": {"type": "column_selector", "required": True},
            "d": {"type": "float", "default": 0.5, "min": 0, "max": 1},
            "threshold": {"type": "float", "default": 1e-5, "min": 0, "max": 0.01},
        },
    ),
    # --- Row Operation steps handled by executor ---
    "step_arrange": StepDefinition(
        type="step_arrange",
        category="Row Operations",
        description="Sort rows by one or more columns",
        params={
            "columns": {"type": "column_selector", "required": True},
            "descending": {"type": "boolean", "default": False},
        },
    ),
    "step_shuffle": StepDefinition(
        type="step_shuffle",
        category="Row Operations",
        description="Randomly shuffle row order",
        params={
            "columns": {"type": "column_selector", "required": False},
            "seed": {"type": "integer", "default": None},
        },
    ),
    "step_select": StepDefinition(
        type="step_select",
        category="Row Operations",
        description="Select specific columns to keep in the dataset",
        params={"columns": {"type": "column_selector", "required": True}},
    ),
    # --- Transformation steps handled by executor ---
    "step_winsorizer": StepDefinition(
        type="step_winsorizer",
        category="Transformations",
        description="Winsorize values to specified quantile bounds",
        params={
            "columns": {"type": "column_selector", "required": True},
            "lower": {"type": "float", "default": 0.05, "min": 0, "max": 0.5},
            "upper": {"type": "float", "default": 0.95, "min": 0.5, "max": 1},
        },
    ),
    "step_outlier_trimmer": StepDefinition(
        type="step_outlier_trimmer",
        category="Transformations",
        description="Trim outlier values beyond quantile bounds",
        params={
            "columns": {"type": "column_selector", "required": True},
            "lower": {"type": "float", "default": 0.01, "min": 0, "max": 0.5},
            "upper": {"type": "float", "default": 0.99, "min": 0.5, "max": 1},
        },
    ),
    "step_clean_anomalies": StepDefinition(
        type="step_clean_anomalies",
        category="Transformations",
        description="Detect and clean anomalous values",
        params={
            "columns": {"type": "column_selector", "required": True},
            "method": {"type": "string", "default": "iqr"},
        },
    ),
    # --- Feature Selection steps handled by executor ---
    "step_lincomb": StepDefinition(
        type="step_lincomb",
        category="Feature Selection",
        description="Remove features that are linear combinations of other features",
        params={"columns": {"type": "column_selector", "required": False}},
    ),
    "step_pvalue": StepDefinition(
        type="step_pvalue",
        category="Feature Selection",
        # Library: step_pvalue(outcome, threshold=0.05, model_type='auto',
        # columns=None, ...) — outcome required (H-P4-1).
        description="Remove features with p-value above threshold",
        params={
            "outcome": {"type": "string", "required": True},
            "columns": {"type": "column_selector", "required": False},
            "threshold": {"type": "float", "default": 0.05, "min": 0.001, "max": 0.5},
            "model_type": {"type": "string", "default": "auto"},  # auto / linear / logistic
        },
    ),
    "step_vip": StepDefinition(
        type="step_vip",
        category="Feature Selection",
        # Library: step_vip(outcome, threshold=1.0, num_comp=2, top_n=None)
        # — no `columns` (H-P4-1). `top_n` added in v0.9.8 (M-P4-6) for
        # rank-based selection when a VIP threshold isn't the user's preferred
        # semantic. `top_n` and `threshold` are mutually exclusive at bake
        # time (top_n wins when set).
        description="Variable Importance in Projection feature selection",
        params={
            "outcome": {"type": "string", "required": True},
            "threshold": {"type": "float", "default": 1.0, "min": 0, "max": 5},
            "num_comp": {"type": "integer", "default": 2, "min": 1, "max": 20},
            "top_n": {"type": "integer", "default": None, "min": 1, "max": 100},
        },
    ),
    "step_boruta": StepDefinition(
        type="step_boruta",
        category="Feature Selection",
        # Library: step_boruta(outcome, max_iter=100, random_state=None,
        # perc=100, alpha=0.05, n_estimators="auto") — no `columns`, outcome
        # required (H-P4-1). `n_estimators` accepts an int (fixes Boruta's
        # internal RF size) or the sentinel string "auto" (BorutaPy adaptive).
        description="Boruta all-relevant feature selection (direct method call)",
        params={
            "outcome": {"type": "string", "required": True},
            "max_iter": {"type": "integer", "default": 100, "min": 10, "max": 500},
            "perc": {"type": "integer", "default": 100, "min": 50, "max": 100},
            "alpha": {"type": "float", "default": 0.05, "min": 0.001, "max": 0.5},
            "random_state": {"type": "integer", "default": None, "min": 0, "max": 999999},
            # M-P4-6: Boruta's internal RF n_estimators. Accepts int or "auto".
            # Validator allows either via union-ish type="integer_or_auto".
            "n_estimators": {"type": "integer_or_auto", "default": "auto"},
        },
    ),
    "step_filter_anova": StepDefinition(
        type="step_filter_anova",
        category="Feature Selection",
        description="Filter features using ANOVA F-test",
        params={
            "columns": {"type": "column_selector", "required": True},
            "top_n": {"type": "integer", "default": 10, "min": 1, "max": 100},
        },
    ),
    "step_filter_rf_importance": StepDefinition(
        type="step_filter_rf_importance",
        category="Feature Selection",
        description="Filter features using Random Forest importance scores",
        params={
            "columns": {"type": "column_selector", "required": True},
            "top_n": {"type": "integer", "default": 10, "min": 1, "max": 100},
            "n_estimators": {"type": "integer", "default": 100, "min": 10, "max": 500},
        },
    ),
    "step_filter_mutual_info": StepDefinition(
        type="step_filter_mutual_info",
        category="Feature Selection",
        description="Filter features using mutual information scores",
        params={
            "columns": {"type": "column_selector", "required": True},
            "top_n": {"type": "integer", "default": 10, "min": 1, "max": 100},
        },
    ),
    "step_select_ridge": StepDefinition(
        type="step_select_ridge",
        category="Feature Selection",
        description="Ridge regression-based feature selection with L2 regularization",
        params={
            "columns": {"type": "column_selector", "required": True},
            "alpha": {"type": "float", "default": 1.0, "min": 0.001, "max": 100},
        },
    ),
    "step_select_elastic_net": StepDefinition(
        type="step_select_elastic_net",
        category="Feature Selection",
        description="Elastic Net feature selection combining L1 and L2 regularization",
        params={
            "columns": {"type": "column_selector", "required": True},
            "alpha": {"type": "float", "default": 0.5, "min": 0.001, "max": 10},
            "l1_ratio": {"type": "float", "default": 0.5, "min": 0, "max": 1},
        },
    ),
    "step_select_stepwise": StepDefinition(
        type="step_select_stepwise",
        category="Feature Selection",
        description="Stepwise feature selection (forward, backward, or both)",
        params={
            "columns": {"type": "column_selector", "required": True},
            "direction": {"type": "string", "default": "forward"},
        },
    ),
    "step_select_stability": StepDefinition(
        type="step_select_stability",
        category="Feature Selection",
        description="Stability-based feature selection using bootstrap sampling",
        params={
            "columns": {"type": "column_selector", "required": True},
            "n_bootstrap": {"type": "integer", "default": 100, "min": 10, "max": 500},
            "threshold": {"type": "float", "default": 0.5, "min": 0, "max": 1},
        },
    ),
    "step_select_probe": StepDefinition(
        type="step_select_probe",
        category="Feature Selection",
        description="Probe-based feature selection using random noise features",
        params={
            "columns": {"type": "column_selector", "required": True},
            "n_probes": {"type": "integer", "default": 10, "min": 1, "max": 50},
        },
    ),
    "step_select_lofo": StepDefinition(
        type="step_select_lofo",
        category="Feature Selection",
        description="Leave-One-Feature-Out importance-based selection",
        params={"columns": {"type": "column_selector", "required": True}},
    ),
    "step_select_cointegration": StepDefinition(
        type="step_select_cointegration",
        category="Feature Selection",
        description="Select features cointegrated with the outcome for long-run relationships",
        params={"columns": {"type": "column_selector", "required": True}},
    ),
    "step_select_stationary": StepDefinition(
        type="step_select_stationary",
        category="Feature Selection",
        description="Select features that are stationary (pass ADF test)",
        params={"columns": {"type": "column_selector", "required": True}},
    ),
    "step_select_seasonal": StepDefinition(
        type="step_select_seasonal",
        category="Feature Selection",
        description="Select features with significant seasonal patterns",
        params={
            "columns": {"type": "column_selector", "required": True},
            "period": {"type": "integer", "default": 12, "min": 2, "max": 365},
        },
    ),
    "step_select_smart_corr": StepDefinition(
        type="step_select_smart_corr",
        category="Feature Selection",
        description="Smart correlation-based selection with VIF and outcome awareness",
        params={
            "columns": {"type": "column_selector", "required": True},
            "threshold": {"type": "float", "default": 0.9, "min": 0, "max": 1},
        },
    ),
    "step_select_psi": StepDefinition(
        type="step_select_psi",
        category="Feature Selection",
        description="Remove features with high Population Stability Index (data drift)",
        params={
            "columns": {"type": "column_selector", "required": True},
            "threshold": {"type": "float", "default": 0.25, "min": 0, "max": 1},
        },
    ),
    "step_filter_chisq": StepDefinition(
        type="step_filter_chisq",
        category="Feature Selection",
        description="Filter features using Chi-squared test for categorical variables",
        params={
            "columns": {"type": "column_selector", "required": True},
            "k": {"type": "integer", "default": 10, "min": 1, "max": 100},
        },
    ),
    "step_filter_roc_auc": StepDefinition(
        type="step_filter_roc_auc",
        category="Feature Selection",
        description="Filter features based on individual ROC-AUC scores",
        params={
            "columns": {"type": "column_selector", "required": True},
            "threshold": {"type": "float", "default": 0.5, "min": 0, "max": 1},
        },
    ),
    # Library steps synced from Recipe.step_* (gap review rows 7 and 10).
    "step_best_normalize": StepDefinition(
        type="step_best_normalize",
        category="Normalization",
        description='Automatically select best normalizing transformation',
        params={
            "columns": {"type": "column_selector", "required": False},
            "cv_folds": {"type": "integer", "default": 5, "min": 0},
            "cv_type": {"type": "string", "default": 'timeseries'},
            "date_col": {"type": "string"},
            "normality_test": {"type": "string", "default": 'shapiro'},
            "standardize": {"type": "boolean", "default": True},
        },
    ),
    "step_breakpoint_dummies": StepDefinition(
        type="step_breakpoint_dummies",
        category="Time Series",
        description='Create dummy variables for structural breakpoints',
        params={
            "columns": {"type": "column_selector", "required": False},
            "method": {"type": "string", "default": 'pelt'},
            "cost_model": {"type": "string", "default": 'l2'},
            "min_segment_size": {"type": "integer", "default": 10, "min": 0},
            "penalty": {"type": "float"},
            "encoding": {"type": "string", "default": 'dummies'},
            "drop_original": {"type": "boolean", "default": False},
        },
    ),
    "step_cumcount_sign": StepDefinition(
        type="step_cumcount_sign",
        category="Time Series",
        description='Consecutive same-sign run length (sign streak) features',
        params={
            "columns": {"type": "column_selector", "required": False},
            "zero_handling": {"type": "string", "default": 'own_sign'},
            "nan_handling": {"type": "string", "default": 'skip'},
            "start_at": {"type": "integer", "default": 1, "min": 0},
            "suffix": {"type": "string", "default": '_signrun'},
            "keep_original": {"type": "boolean", "default": True},
        },
    ),
    "step_cyclic_encode": StepDefinition(
        type="step_cyclic_encode",
        category="Encoding",
        description='Cyclic (sin/cos) encoding for circular/periodic datetime features',
        params={
            "column": {"type": "string"},
            "include_original": {"type": "boolean", "default": False},
            "keep_original_date": {"type": "boolean", "default": False},
        },
    ),
    "step_degree_days": StepDefinition(
        type="step_degree_days",
        category="Time Series",
        description='Heating/cooling degree days with a base-temperature search and a kink test',
        params={
            "temperature_column": {"type": "string", "default": 'temperature'},
            "kind": {"type": "string", "default": 'hdd'},
            "base": {"type": "float"},
            "outcome": {"type": "string"},
            "alpha": {"type": "float", "default": 0.05},
            "suffix": {"type": "string"},
        },
    ),
    "step_dt_pred_features": StepDefinition(
        type="step_dt_pred_features",
        category="Feature Engineering",
        description='Create prediction features from decision tree models',
        params={
            "outcome": {"type": "string"},
            "columns": {"type": "column_selector", "required": False},
            "max_depth": {"type": "integer", "default": 3, "min": 0},
            "min_samples_leaf": {"type": "integer", "default": 20, "min": 0},
            "task": {"type": "string", "default": 'regression'},
            "n_trees": {"type": "integer", "default": 1, "min": 0},
            "random_state": {"type": "integer"},
            "drop_original": {"type": "boolean", "default": False},
        },
    ),
    "step_fpca": StepDefinition(
        type="step_fpca",
        category="Feature Engineering",
        description='Functional PCA for time series features',
        params={
            "columns": {"type": "column_selector", "required": False},
            "n_components": {"type": "integer", "default": 2, "min": 0},
            "smooth": {"type": "boolean", "default": False},
            "n_basis": {"type": "integer", "default": 10, "min": 0},
        },
    ),
    "step_hampel": StepDefinition(
        type="step_hampel",
        category="Row Operations",
        description='Rolling-MAD Hampel despiker (flag / impute / cap)',
        params={
            "columns": {"type": "column_selector", "required": False},
            "window": {"type": "integer", "default": 7, "min": 0},
            "n_sigmas": {"type": "float", "default": 3.0},
            "strategy": {"type": "string", "default": 'flag'},
            "center": {"type": "boolean", "default": False},
            "suffix": {"type": "string", "default": '_hampel_outlier'},
        },
    ),
    "step_impute_locf": StepDefinition(
        type="step_impute_locf",
        category="Imputation",
        description='Last-observation-carried-forward / next-observation-carried-backward fill',
        params={
            "columns": {"type": "column_selector", "required": False},
            "direction": {"type": "string", "default": 'forward'},
            "max_gap": {"type": "integer"},
        },
    ),
    "step_impute_mice": StepDefinition(
        type="step_impute_mice",
        category="Imputation",
        description='Impute missing values using MICE (Multiple Imputation by Chained Equations)',
        params={
            "columns": {"type": "column_selector", "required": False},
            "max_iter": {"type": "integer", "default": 10, "min": 0},
            "random_state": {"type": "string"},
            "estimator": {"type": "string"},
        },
    ),
    "step_inverse_log": StepDefinition(
        type="step_inverse_log",
        category="Time Series",
        description='Back-transform a log-scale column with Duan smearing bias correction',
        params={
            "columns": {"type": "column_selector", "required": False},
            "residual_column": {"type": "string"},
            "offset": {"type": "float", "default": 0.0},
            "suffix": {"type": "string", "default": '_orig'},
            "inplace": {"type": "boolean", "default": False},
        },
    ),
    "step_lag_auto": StepDefinition(
        type="step_lag_auto",
        category="Time Series",
        description='Auto-select lag features via ACF/PACF/CCF significance',
        params={
            "columns": {"type": "column_selector", "required": False},
            "outcome": {"type": "string"},
            "max_lag": {"type": "integer", "default": 20, "min": 0},
            "alpha": {"type": "float", "default": 0.05},
            "method": {"type": "string", "default": 'acf'},
            "min_lags": {"type": "integer", "default": 1, "min": 0},
            "max_lags": {"type": "integer"},
        },
    ),
    "step_math_features": StepDefinition(
        type="step_math_features",
        category="Feature Engineering",
        description='Create mathematical combination features',
        params={
            "columns": {"type": "column_selector", "required": False},
            "drop_original": {"type": "boolean", "default": False},
            "prefix": {"type": "string"},
            "missing_values": {"type": "string", "default": 'ignore'},
        },
    ),
    "step_mrmr": StepDefinition(
        type="step_mrmr",
        category="Feature Selection",
        description='Minimum Redundancy Maximum Relevance feature selection',
        params={
            "outcome": {"type": "string"},
            "columns": {"type": "column_selector", "required": False},
            "relevance_method": {"type": "string", "default": 'f_regression'},
            "redundancy_method": {"type": "string", "default": 'correlation'},
            "scheme": {"type": "string", "default": 'MID'},
            "ts_mode": {"type": "boolean", "default": False},
        },
    ),
    "step_optimal_bin": StepDefinition(
        type="step_optimal_bin",
        category="Transformations",
        description='Optimal binning using supervised decision tree splits',
        params={
            "outcome": {"type": "string"},
            "columns": {"type": "column_selector", "required": False},
            "max_n_bins": {"type": "integer", "default": 5, "min": 0},
            "min_bin_size": {"type": "float", "default": 0.05},
            "monotonic_trend": {"type": "string"},
            "strategy": {"type": "string", "default": 'cart'},
            "output_type": {"type": "string", "default": 'bin_index'},
        },
    ),
    "step_outlier": StepDefinition(
        type="step_outlier",
        category="Row Operations",
        description='Detect and treat outliers in numeric columns',
        params={
            "columns": {"type": "column_selector", "required": False},
            "method": {"type": "string", "default": 'iqr'},
            "strategy": {"type": "string", "default": 'flag'},
            "factor": {"type": "float", "default": 1.5},
            "threshold": {"type": "float", "default": 3.0},
            "contamination": {"type": "float", "default": 0.05},
            "n_neighbors": {"type": "integer", "default": 20, "min": 0},
        },
    ),
    "step_quantile_encode": StepDefinition(
        type="step_quantile_encode",
        category="Encoding",
        description='Quantile-based encoding for categorical variables',
        params={
            "outcome": {"type": "string"},
            "columns": {"type": "column_selector", "required": False},
            "quantile": {"type": "float", "default": 0.5},
            "smoothing": {"type": "float", "default": 1.0},
            "handle_unknown": {"type": "string", "default": 'global'},
            "min_samples": {"type": "integer", "default": 1, "min": 0},
        },
    ),
    "step_ragged_edge": StepDefinition(
        type="step_ragged_edge",
        category="Time Series",
        description='Aggregate an incomplete current period using only observations available at the as-of date',
        params={
            "date_column": {"type": "string"},
            "rule": {"type": "string", "default": 'M'},
            "columns": {"type": "column_selector", "required": False},
            "date_col": {"type": "string"},
            "time_column": {"type": "string"},
        },
    ),
    "step_relative_features": StepDefinition(
        type="step_relative_features",
        category="Feature Engineering",
        description='Create relative/ratio features between columns',
        params={
            "columns": {"type": "column_selector", "required": False},
            "reference": {"type": "string"},
            "drop_original": {"type": "boolean", "default": False},
            "fill_value": {"type": "float"},
        },
    ),
    "step_remove_original_predictors": StepDefinition(
        type="step_remove_original_predictors",
        category="Row Operations",
        description='Drop the original predictor columns, keeping only engineered features (lags, rolling, …) + outcome + date/group',
        params={
            "numeric_only": {"type": "boolean", "default": True},
        },
    ),
    "step_scaled_pca": StepDefinition(
        type="step_scaled_pca",
        category="Feature Engineering",
        description='Scaled PCA (supervised scaling before PCA)',
        params={
            "outcome": {"type": "string"},
            "columns": {"type": "column_selector", "required": False},
            "n_components": {"type": "integer", "default": 2, "min": 0},
            "scale_method": {"type": "string", "default": 'ols'},
        },
    ),
    "step_select_autocorr_filter": StepDefinition(
        type="step_select_autocorr_filter",
        category="Feature Selection",
        description='Filter features by autocorrelation profile similarity to target',
        params={
            "outcome": {"type": "string"},
            "p": {"type": "integer"},
            "threshold": {"type": "float", "default": 0.1},
            "max_lag_ccf": {"type": "integer", "default": 5, "min": 0},
            "columns": {"type": "column_selector", "required": False},
            "random_state": {"type": "integer"},
        },
    ),
    "step_select_block_permutation": StepDefinition(
        type="step_select_block_permutation",
        category="Feature Selection",
        description='Block permutation importance preserving autocorrelation structure',
        params={
            "outcome": {"type": "string"},
            "n_repeats": {"type": "integer", "default": 30, "min": 0},
            "threshold": {"type": "float", "default": 0.0},
            "n_features_to_select": {"type": "integer"},
            "fdr_method": {"type": "string", "default": 'by'},
            "alpha": {"type": "float", "default": 0.1},
            "scoring": {"type": "string", "default": 'neg_mean_squared_error'},
            "random_state": {"type": "integer"},
        },
    ),
    "step_select_causal_impact": StepDefinition(
        type="step_select_causal_impact",
        category="Feature Selection",
        description='Causal Impact intervention effect analysis',
        params={
            "outcome": {"type": "string"},
            "top_n": {"type": "integer", "default": 10, "min": 0},
            "prior_level_sd": {"type": "float", "default": 0.01},
            "n_samples": {"type": "integer", "default": 1000, "min": 0},
        },
    ),
    "step_select_ccm": StepDefinition(
        type="step_select_ccm",
        category="Feature Selection",
        description='Convergent Cross Mapping for dynamical systems',
        params={
            "outcome": {"type": "string"},
            "embedding_dim": {"type": "integer", "default": 3, "min": 0},
            "tau": {"type": "integer", "default": 1, "min": 0},
            "top_n": {"type": "integer", "default": 10, "min": 0},
            "n_neighbors": {"type": "integer"},
        },
    ),
    "step_select_ci_tests": StepDefinition(
        type="step_select_ci_tests",
        category="Feature Selection",
        description='Multiple Conditional Independence tests',
        params={
            "outcome": {"type": "string"},
            "alpha": {"type": "float", "default": 0.05},
            "top_n": {"type": "integer", "default": 10, "min": 0},
            "conditioning_set_size": {"type": "integer", "default": 2, "min": 0},
        },
    ),
    "step_select_domain_constraints": StepDefinition(
        type="step_select_domain_constraints",
        category="Feature Selection",
        description='Enforce must-keep/forbidden/monotonicity domain rules',
        params={
            "on_violation": {"type": "string", "default": 'remove'},
            "columns": {"type": "column_selector", "required": False},
        },
    ),
    "step_select_dowhy": StepDefinition(
        type="step_select_dowhy",
        category="Feature Selection",
        description='DoWhy causal inference framework',
        params={
            "outcome": {"type": "string"},
            "method": {"type": "string", "default": 'backdoor'},
            "top_n": {"type": "integer", "default": 10, "min": 0},
        },
    ),
    "step_select_dynotears": StepDefinition(
        type="step_select_dynotears",
        category="Feature Selection",
        description='DYNOTEARS continuous optimization DAG learning',
        params={
            "outcome": {"type": "string"},
            "max_lag": {"type": "integer", "default": 1, "min": 0},
            "top_n": {"type": "integer", "default": 10, "min": 0},
            "lambda_1": {"type": "float", "default": 0.01},
            "lambda_2": {"type": "float", "default": 0.01},
            "max_iter": {"type": "integer", "default": 100, "min": 0},
        },
    ),
    "step_select_fold_aware_importance": StepDefinition(
        type="step_select_fold_aware_importance",
        category="Feature Selection",
        description='RF importance with holdout/embargo leakage guards for time series',
        params={
            "outcome": {"type": "string"},
            "method": {"type": "string", "default": 'permutation'},
            "guard": {"type": "string", "default": 'inner_cv'},
            "n_splits": {"type": "integer", "default": 3, "min": 0},
            "cv_initial": {"type": "integer"},
            "cv_assess": {"type": "integer"},
            "cv_skip": {"type": "integer", "default": 0, "min": 0},
            "cv_slice_limit": {"type": "integer"},
            "cv_window": {"type": "string", "default": 'expanding'},
            "holdout_frac": {"type": "float", "default": 0.2},
            "threshold": {"type": "float", "default": 0.0},
            "n_features_to_select": {"type": "integer"},
            "random_state": {"type": "integer"},
        },
    ),
    "step_select_for_model": StepDefinition(
        type="step_select_for_model",
        category="Feature Selection",
        description='Route to model-type-appropriate selection (tree/linear/ts/neural)',
        params={
            "outcome": {"type": "string"},
            "model_type": {"type": "string"},
            "top_n": {"type": "integer", "default": 20, "min": 0},
            "vif_threshold": {"type": "float", "default": 5.0},
            "adf_p_threshold": {"type": "float", "default": 0.05},
            "columns": {"type": "column_selector", "required": False},
        },
    ),
    "step_select_genetic_rl": StepDefinition(
        type="step_select_genetic_rl",
        category="Feature Selection",
        description='GA+RL hybrid selection (learned RL mutation policy over a GA)',
        params={
            "rl_policy_class": {"type": "string", "default": 'MLPPolicy'},
            "rl_offline_algorithm": {"type": "string", "default": 'cql'},
            "rl_offline_train": {"type": "boolean", "default": True},
            "rl_offline_epochs": {"type": "integer", "default": 50, "min": 0},
            "rl_offline_batch_size": {"type": "integer", "default": 32, "min": 0},
            "rl_replay_buffer_size": {"type": "integer", "default": 10000, "min": 0},
            "rl_cql_alpha": {"type": "float", "default": 1.0},
            "rl_iql_expectile": {"type": "float", "default": 0.7},
            "rl_iql_temperature": {"type": "float", "default": 3.0},
            "rl_online_train": {"type": "boolean", "default": False},
            "rl_importance_method": {"type": "string", "default": 'permutation'},
            "rl_importance_refresh_every": {"type": "integer", "default": 1, "min": 0},
            "rl_seed": {"type": "integer", "default": 42, "min": 0},
        },
    ),
    "step_select_ges": StepDefinition(
        type="step_select_ges",
        category="Feature Selection",
        description='Greedy Equivalence Search DAG structure learning',
        params={
            "outcome": {"type": "string"},
            "score_type": {"type": "string", "default": 'bic'},
            "top_n": {"type": "integer", "default": 10, "min": 0},
            "max_parents": {"type": "integer", "default": 5, "min": 0},
        },
    ),
    "step_select_grouped": StepDefinition(
        type="step_select_grouped",
        category="Feature Selection",
        description='Two-phase panel selection: pooled then per-group pruning',
        params={
            "outcome": {"type": "string"},
            "group_col": {"type": "string"},
            "min_global_features": {"type": "integer", "default": 3, "min": 0},
            "min_local_features": {"type": "integer", "default": 1, "min": 0},
            "pool_mode": {"type": "string", "default": 'pooled_then_prune'},
            "columns": {"type": "column_selector", "required": False},
        },
    ),
    "step_select_hsic_lasso": StepDefinition(
        type="step_select_hsic_lasso",
        category="Feature Selection",
        description='HSIC Lasso nonlinear feature selection (requires [hsic] extra)',
        params={
            "outcome": {"type": "string"},
            "n_features": {"type": "integer", "default": 10, "min": 0},
            "B": {"type": "integer", "default": 20, "min": 0},
            "M": {"type": "integer", "default": 3, "min": 0},
            "kernel": {"type": "string", "default": 'Gaussian'},
            "discrete_x": {"type": "boolean", "default": False},
            "columns": {"type": "column_selector", "required": False},
        },
    ),
    "step_select_iv": StepDefinition(
        type="step_select_iv",
        category="Feature Selection",
        description='Instrumental Variables causal inference',
        params={
            "outcome": {"type": "string"},
            "treatment_col": {"type": "string"},
            "top_n": {"type": "integer", "default": 10, "min": 0},
            "min_f_stat": {"type": "float", "default": 10.0},
        },
    ),
    "step_select_knockoff": StepDefinition(
        type="step_select_knockoff",
        category="Feature Selection",
        description='Knockoff FDR-controlled selection (requires [knockoff] extra)',
        params={
            "outcome": {"type": "string"},
            "fdr_level": {"type": "float", "default": 0.1},
            "ko_type": {"type": "string", "default": 'gaussian'},
            "statistic": {"type": "string", "default": 'lasso'},
            "seed": {"type": "integer", "default": 42, "min": 0},
            "columns": {"type": "column_selector", "required": False},
        },
    ),
    "step_select_powershap": StepDefinition(
        type="step_select_powershap",
        category="Feature Selection",
        description='PowerSHAP feature selection with statistical testing',
        params={
            "outcome": {"type": "string"},
            "columns": {"type": "column_selector", "required": False},
            "iterations": {"type": "integer", "default": 10, "min": 0},
            "power_alpha": {"type": "float", "default": 0.01},
            "role": {"type": "string", "default": 'predictor'},
        },
    ),
    "step_select_purged_background_shap": StepDefinition(
        type="step_select_purged_background_shap",
        category="Feature Selection",
        description='SHAP selection with a temporally purged background set to avoid leakage in time series',
        params={
            "outcome": {"type": "string"},
            "n_background": {"type": "integer", "default": 256, "min": 0},
            "embargo_rows": {"type": "integer", "default": 0, "min": 0},
            "background_mode": {"type": "string", "default": 'expanding'},
            "rolling_window": {"type": "integer", "default": 500, "min": 0},
            "feature_perturbation": {"type": "string", "default": 'interventional'},
            "threshold": {"type": "float", "default": 0.0},
            "n_features_to_select": {"type": "integer"},
            "random_state": {"type": "integer"},
        },
    ),
    "step_select_sage": StepDefinition(
        type="step_select_sage",
        category="Feature Selection",
        description='SAGE (Shapley Additive Global importancE) feature selection',
        params={
            "outcome": {"type": "string"},
            "loss": {"type": "string", "default": 'mse'},
            "n_background": {"type": "integer", "default": 256, "min": 0},
            "embargo_rows": {"type": "integer", "default": 0, "min": 0},
            "threshold": {"type": "float", "default": 0.0},
            "top_n": {"type": "integer"},
            "n_permutations": {"type": "integer", "default": 512, "min": 0},
            "random_state": {"type": "integer"},
        },
    ),
    "step_select_sgl": StepDefinition(
        type="step_select_sgl",
        category="Feature Selection",
        description='Sparse Group LASSO feature selection',
        params={
            "outcome": {"type": "string"},
            "columns": {"type": "column_selector", "required": False},
            "alpha": {"type": "float", "default": 0.05},
            "l1_ratio": {"type": "float", "default": 0.5},
            "penalization": {"type": "string", "default": 'sgl'},
            "model_type": {"type": "string", "default": 'lm'},
            "max_iter": {"type": "integer", "default": 500, "min": 0},
            "role": {"type": "string", "default": 'predictor'},
        },
    ),
    "step_select_shaprfecv": StepDefinition(
        type="step_select_shaprfecv",
        category="Feature Selection",
        description='SHAP-based Recursive Feature Elimination with CV',
        params={
            "outcome": {"type": "string"},
            "columns": {"type": "column_selector", "required": False},
            "cv": {"type": "integer", "default": 5, "min": 0},
            "cv_initial": {"type": "integer"},
            "cv_assess": {"type": "integer"},
            "cv_skip": {"type": "integer", "default": 0, "min": 0},
            "cv_slice_limit": {"type": "integer"},
            "cv_window": {"type": "string", "default": 'expanding'},
            "scoring": {"type": "string"},
            "n_jobs": {"type": "integer", "default": 1, "min": 0},
            "n_features_to_select": {"type": "integer"},
            "role": {"type": "string", "default": 'predictor'},
        },
    ),
    "step_select_transfer_entropy": StepDefinition(
        type="step_select_transfer_entropy",
        category="Feature Selection",
        description='Transfer Entropy nonlinear causal detection',
        params={
            "outcome": {"type": "string"},
            "k": {"type": "integer", "default": 5, "min": 0},
            "embedding_dim": {"type": "integer", "default": 1, "min": 0},
            "delay": {"type": "integer", "default": 1, "min": 0},
            "top_n": {"type": "integer", "default": 10, "min": 0},
            "significance_level": {"type": "float", "default": 0.05},
            "n_permutations": {"type": "integer", "default": 100, "min": 0},
        },
    ),
    "step_select_ts_stability": StepDefinition(
        type="step_select_ts_stability",
        category="Feature Selection",
        description='Stability selection across TimeSeriesSplit folds (wraps any base step)',
        params={
            "outcome": {"type": "string"},
            "base_step": {"type": "string"},
            "cv_folds": {"type": "integer", "default": 5, "min": 0},
            "slice_limit": {"type": "integer"},
            "cumulative": {"type": "boolean", "default": True},
            "frequency_threshold": {"type": "float", "default": 0.6},
            "pool_mode": {"type": "string", "default": 'independent'},
            "columns": {"type": "column_selector", "required": False},
        },
    ),
    "step_sir": StepDefinition(
        type="step_sir",
        category="Feature Engineering",
        description='Sliced Inverse Regression for supervised dimensionality reduction',
        params={
            "outcome": {"type": "string"},
            "columns": {"type": "column_selector", "required": False},
            "n_directions": {"type": "integer", "default": 2, "min": 0},
            "n_slices": {"type": "integer", "default": 10, "min": 0},
            "standardize": {"type": "boolean", "default": True},
            "prefix": {"type": "string", "default": 'SIR'},
            "drop_original": {"type": "boolean", "default": True},
        },
    ),
    "step_spectral": StepDefinition(
        type="step_spectral",
        category="Time Series",
        description='Extract frequency-domain (FFT / spectral) features',
        params={
            "columns": {"type": "column_selector", "required": False},
            "fft_coefficients": {"type": "integer", "default": 10, "min": 0},
            "include_phase": {"type": "boolean", "default": False},
            "welch_psd": {"type": "boolean", "default": True},
            "welch_nperseg": {"type": "integer"},
            "spectral_entropy": {"type": "boolean", "default": True},
            "dominant_frequencies": {"type": "integer", "default": 3, "min": 0},
        },
    ),
    "step_target_encode": StepDefinition(
        type="step_target_encode",
        category="Encoding",
        description='Target (mean) encoding of categorical variables with smoothing',
        params={
            "columns": {"type": "column_selector", "required": False},
            "outcome": {"type": "string"},
        },
    ),
    "step_temporal_resample": StepDefinition(
        type="step_temporal_resample",
        category="Time Series",
        description='Aggregate a series onto a coarser pandas offset',
        params={
            "date_column": {"type": "string"},
            "rule": {"type": "string", "default": 'W'},
            "columns": {"type": "column_selector", "required": False},
            "label": {"type": "string", "default": 'right'},
            "closed": {"type": "string", "default": 'right'},
            "date_col": {"type": "string"},
            "time_column": {"type": "string"},
        },
    ),
    "step_tsfresh": StepDefinition(
        type="step_tsfresh",
        category="Time Series",
        description='Automated time series feature extraction using tsfresh',
        params={
            "columns": {"type": "column_selector", "required": False},
            "id_column": {"type": "string"},
            "time_column": {"type": "string"},
            "feature_set": {"type": "string", "default": 'efficient'},
            "select_features": {"type": "boolean", "default": True},
            "outcome": {"type": "string"},
            "fdr_level": {"type": "float", "default": 0.05},
            "n_jobs": {"type": "integer", "default": 1, "min": 0},
            "disable_progressbar": {"type": "boolean", "default": True},
        },
    ),
    "step_vmd": StepDefinition(
        type="step_vmd",
        category="Time Series",
        description='Variational Mode Decomposition for time series',
        params={
            "columns": {"type": "column_selector", "required": False},
            "K": {"type": "integer", "default": 3, "min": 0},
            "alpha": {"type": "float", "default": 2000.0},
            "tau": {"type": "float", "default": 0.0},
            "tol": {"type": "float", "default": 1e-07},
            "max_iter": {"type": "integer", "default": 500, "min": 0},
            "init": {"type": "integer", "default": 1, "min": 0},
            "drop_original": {"type": "boolean", "default": False},
            "prefix": {"type": "string"},
        },
    ),
    "step_wavelet": StepDefinition(
        type="step_wavelet",
        category="Time Series",
        description='Extract wavelet transform (time-frequency) features',
        params={
            "columns": {"type": "column_selector", "required": False},
            "wavelet": {"type": "string", "default": 'db4'},
            "level": {"type": "integer", "default": 4, "min": 0},
        },
    ),
    "step_woe": StepDefinition(
        type="step_woe",
        category="Encoding",
        description='Weight of Evidence encoding for categorical variables (binary target)',
        params={
            "columns": {"type": "column_selector", "required": False},
            "outcome": {"type": "string"},
            "min_bin_size": {"type": "integer", "default": 10, "min": 0},
        },
    ),
}


def _steps_from_catalog(
    definitions: Dict[str, StepDefinition],
) -> Dict[str, StepDefinition]:
    """Every ``list_steps()`` name is advertised. Hand entries keep their params.

    Dashboard aliases (``step_corr``, ``step_sma``, and the other names that are
    not Recipe methods) stay after the library steps.
    """
    ordered: Dict[str, StepDefinition] = {}
    for row in catalog_list_steps():
        name = row["name"]
        existing = definitions.get(name)
        if existing is not None:
            ordered[name] = existing
            continue
        ordered[name] = StepDefinition(
            type=name,
            category=str(row["module"]).rsplit(".", 1)[-1],
            description=name,
            params={},
        )
    for name, definition in definitions.items():
        if name not in ordered:
            ordered[name] = definition
    return ordered


STEP_DEFINITIONS = _steps_from_catalog(STEP_DEFINITIONS)


@router.get("/steps", response_model=List[StepDefinition])
async def list_steps() -> List[StepDefinition]:
    """List all available recipe steps with parameters."""
    return list(STEP_DEFINITIONS.values())


@router.get("/steps/{step_type}")
async def get_step_schema(step_type: str) -> StepDefinition:
    """Get parameter schema for a step type."""
    if step_type not in STEP_DEFINITIONS:
        raise HTTPException(status_code=404, detail=f"Step type '{step_type}' not found")
    return STEP_DEFINITIONS[step_type]


# M-P3-4: selector-type aliases. Library-canonical names (all_numeric_predictors,
# all_nominal_predictors) are the first-class set; the shorthand variants
# (all_numeric, all_nominal) stay supported for backward compatibility but
# are deprecated. Shorthand → canonical mapping is applied by
# ``normalize_selector_type``; unknown names return None.
_SELECTOR_SHORTHAND_ALIASES = {
    "all_numeric": "all_numeric_predictors",
    "all_nominal": "all_nominal_predictors",
}

_SELECTOR_CANONICAL_SET = {
    "all_numeric_predictors",
    "all_nominal_predictors",
    "all_outcomes",
    "all_predictors",
    "specific",
}

_DEPRECATED_SELECTOR_SHORTHAND_SEEN: set = set()


def normalize_selector_type(selector_type: str) -> Optional[str]:
    """Return the library-canonical selector name, or None for unknown.

    - ``all_numeric`` → ``all_numeric_predictors``  (deprecated shorthand)
    - ``all_nominal`` → ``all_nominal_predictors``  (deprecated shorthand)
    - ``all_numeric_predictors`` / ``all_nominal_predictors`` / ``all_predictors``
      / ``all_outcomes`` / ``specific`` → returned as-is
    - everything else → None

    Emits a single deprecation warning (per process, per shorthand) when
    the shorthand form is used.
    """
    if not isinstance(selector_type, str):
        return None
    canonical = _SELECTOR_SHORTHAND_ALIASES.get(selector_type, selector_type)
    if canonical not in _SELECTOR_CANONICAL_SET:
        return None
    if selector_type in _SELECTOR_SHORTHAND_ALIASES:
        if selector_type not in _DEPRECATED_SELECTOR_SHORTHAND_SEEN:
            _DEPRECATED_SELECTOR_SHORTHAND_SEEN.add(selector_type)
            logger.warning(
                "Deprecated selector shorthand %r — use library-canonical " "%r instead. (M-P3-4)",
                selector_type,
                canonical,
            )
    return canonical


def _validate_step_param(
    step_idx: int, param_name: str, param_value: Any, param_schema: Dict[str, Any]
) -> List[str]:
    """Validate a step parameter value against its schema."""
    errors = []
    step_num = step_idx + 1

    param_type = param_schema.get("type")
    is_required = param_schema.get("required", False)

    # Handle None values
    if param_value is None:
        if is_required:
            errors.append(f"Step {step_num}: Parameter '{param_name}' is required but not provided")
        return errors

    # Type-specific validation
    if param_type == "integer":
        if not isinstance(param_value, (int, float)):
            errors.append(
                f"Step {step_num}: Parameter '{param_name}' expected integer, got {type(param_value).__name__}"
            )
            return errors

        value = int(param_value)

        param_min = param_schema.get("min")
        param_max = param_schema.get("max")

        if param_min is not None and value < param_min:
            errors.append(
                f"Step {step_num}: Parameter '{param_name}' value {value} is below minimum {param_min}"
            )

        if param_max is not None and value > param_max:
            errors.append(
                f"Step {step_num}: Parameter '{param_name}' value {value} exceeds maximum {param_max}"
            )

    elif param_type == "float":
        if not isinstance(param_value, (int, float)):
            errors.append(
                f"Step {step_num}: Parameter '{param_name}' expected float, got {type(param_value).__name__}"
            )
            return errors

        value = float(param_value)

        param_min = param_schema.get("min")
        param_max = param_schema.get("max")

        if param_min is not None and value < param_min:
            errors.append(
                f"Step {step_num}: Parameter '{param_name}' value {value} is below minimum {param_min}"
            )

        if param_max is not None and value > param_max:
            errors.append(
                f"Step {step_num}: Parameter '{param_name}' value {value} exceeds maximum {param_max}"
            )

    elif param_type == "boolean":
        if not isinstance(param_value, bool):
            errors.append(
                f"Step {step_num}: Parameter '{param_name}' expected boolean, got {type(param_value).__name__}"
            )

    elif param_type == "string":
        if not isinstance(param_value, str):
            errors.append(
                f"Step {step_num}: Parameter '{param_name}' expected string, got {type(param_value).__name__}"
            )
            return errors

        # L-P4-3: enforce enum constraints when declared in the schema
        # (previously enum was documentation-only).
        allowed = param_schema.get("enum")
        if allowed is not None and param_value not in allowed:
            allowed_str = ", ".join(repr(v) for v in allowed)
            errors.append(
                f"Step {step_num}: Parameter '{param_name}' value {param_value!r} "
                f"is not one of the allowed values ({allowed_str})"
            )

    elif param_type == "integer_list":
        if not isinstance(param_value, list):
            errors.append(
                f"Step {step_num}: Parameter '{param_name}' expected list, got {type(param_value).__name__}"
            )
            return errors

        for i, item in enumerate(param_value):
            if not isinstance(item, (int, float)):
                errors.append(
                    f"Step {step_num}: Parameter '{param_name}[{i}]' expected integer, got {type(item).__name__}"
                )

    elif param_type == "string_list":
        if not isinstance(param_value, list):
            errors.append(
                f"Step {step_num}: Parameter '{param_name}' expected list, got {type(param_value).__name__}"
            )
            return errors

        for i, item in enumerate(param_value):
            if not isinstance(item, str):
                errors.append(
                    f"Step {step_num}: Parameter '{param_name}[{i}]' expected string, got {type(item).__name__}"
                )

    elif param_type == "integer_or_auto":
        # M-P4-6: Boruta's n_estimators. Accepts an int OR the sentinel
        # string "auto". Anything else is an error.
        if isinstance(param_value, bool) or not (
            param_value == "auto" or isinstance(param_value, (int, float))
        ):
            errors.append(
                f"Step {step_num}: Parameter '{param_name}' expected int or 'auto', "
                f"got {param_value!r}"
            )

    elif param_type == "column_selector":
        if not isinstance(param_value, dict):
            errors.append(
                f"Step {step_num}: Parameter '{param_name}' expected column selector dict, got {type(param_value).__name__}"
            )
            return errors

        # Validate column selector structure
        selector_type = param_value.get("type")
        if not selector_type:
            errors.append(
                f"Step {step_num}: Parameter '{param_name}' column selector missing 'type' field"
            )
        else:
            # M-P3-4: accept both the library-canonical names (all_numeric_predictors,
            # all_nominal_predictors, all_outcomes) AND the backend shorthand
            # (all_numeric, all_nominal) so the dashboard can round-trip with
            # library-style selectors. Shorthand stays supported but is
            # considered deprecated.
            canonical_type = normalize_selector_type(selector_type)
            if canonical_type is None:
                errors.append(
                    f"Step {step_num}: Parameter '{param_name}' invalid selector type '{selector_type}'"
                )

        if selector_type == "specific":
            columns = param_value.get("columns")
            if not columns:
                errors.append(
                    f"Step {step_num}: Parameter '{param_name}' 'specific' selector requires 'columns' field"
                )
            elif not isinstance(columns, list):
                errors.append(f"Step {step_num}: Parameter '{param_name}' 'columns' must be a list")

    return errors


@router.post("/validate", response_model=ValidationResult)
async def validate_recipe(recipe: RecipeConfig) -> ValidationResult:
    """
    Validate recipe configuration including step parameter constraints.

    Request body (``RecipeConfig``):

    - ``name`` (str, optional — defaults to ``"unnamed"``): label used in
      logs and saved-recipe lists. Leave empty when validating an
      in-progress recipe (L-P4-2).
    - ``formula`` (str, required): e.g. ``"y ~ ."`` or
      ``"outcome ~ x1 + x2"``.
    - ``steps`` (list, required): each step is ``{type, columns, params}``.

    Validates:
    - Formula format
    - Step types exist
    - All step parameters meet schema requirements
    - Required parameters are provided
    - Parameter values meet min/max constraints and ``enum`` allow-lists
    - Unknown parameters surface as warnings; unknown params supplied with
      a non-default value surface as errors (M-P3-3)
    """
    errors = []
    warnings = []

    # Check formula
    if not recipe.formula or "~" not in recipe.formula:
        errors.append("Invalid formula format. Expected 'outcome ~ predictors'")

    # Validate each step
    for i, step in enumerate(recipe.steps):
        step_num = i + 1

        # Check if step type exists
        if step.type not in STEP_DEFINITIONS:
            errors.append(f"Step {step_num}: Unknown step type '{step.type}'")
            continue

        step_def = STEP_DEFINITIONS[step.type]

        # Validate 'columns' parameter (special handling as it's often in a separate field)
        if "columns" in step_def.params:
            columns_schema = step_def.params["columns"]
            if columns_schema.get("required", False):
                if not step.columns:
                    errors.append(f"Step {step_num} ({step.type}): 'columns' parameter is required")
                else:
                    # Validate columns structure
                    column_errors = _validate_step_param(i, "columns", step.columns, columns_schema)
                    errors.extend(column_errors)

        # Validate other parameters
        for param_name, param_schema in step_def.params.items():
            if param_name == "columns":
                # Already handled above
                continue

            # Get parameter value from step.params
            param_value = step.params.get(param_name)

            # Check if parameter is required
            if param_schema.get("required", False) and param_value is None:
                errors.append(
                    f"Step {step_num} ({step.type}): Parameter '{param_name}' is required but not provided"
                )
                continue

            # If parameter is provided or has a default, validate it
            if param_value is not None:
                param_errors = _validate_step_param(i, param_name, param_value, param_schema)
                errors.extend(param_errors)

        # Check for unknown parameters.
        # M-P3-3: escalate "unknown param supplied with a non-empty value" to
        # an ERROR so users can't silently lose their setting (the old
        # behaviour was valid:true + warning, which hid the fact that the
        # library call would just use the default). Empty / None / blank
        # values still go through as warnings because they can't silently
        # change behaviour.
        for param_name, param_value in step.params.items():
            if param_name in step_def.params:
                continue
            _is_trivial = (
                param_value is None
                or (isinstance(param_value, str) and param_value.strip() == "")
                or param_value == []
                or param_value == {}
            )
            if _is_trivial:
                warnings.append(
                    f"Step {step_num} ({step.type}): Parameter '{param_name}' "
                    f"is not defined and will be ignored"
                )
            else:
                errors.append(
                    f"Step {step_num} ({step.type}): Parameter "
                    f"'{param_name}' is not defined and cannot be set "
                    f"(got value {param_value!r}). Remove it or pick a "
                    f"supported parameter from the step schema."
                )

    return ValidationResult(
        valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
    )


@router.get("/templates", response_model=List[RecipeTemplate])
async def list_templates() -> List[RecipeTemplate]:
    """List recipe templates."""
    return [
        RecipeTemplate(
            id="basic_preprocessing",
            name="Basic Preprocessing",
            description="Impute missing values and normalize numeric columns",
            steps=[
                RecipeStep(
                    type="step_impute_median",
                    columns={"type": "all_numeric_predictors"},
                    params={},
                ),
                RecipeStep(
                    type="step_normalize",
                    columns={"type": "all_numeric_predictors"},
                    params={},
                ),
            ],
        ),
        RecipeTemplate(
            id="time_series_features",
            name="Time Series Features",
            description="Add lag features and date components",
            steps=[
                RecipeStep(
                    type="step_lag",
                    columns={"type": "all_outcomes"},
                    params={"lags": [1, 7, 14]},
                ),
                RecipeStep(
                    type="step_date",
                    columns={"type": "specific", "columns": ["date"]},
                    params={"features": ["year", "month", "dow"]},
                ),
            ],
        ),
        RecipeTemplate(
            id="pca_preprocessing",
            name="PCA Preprocessing",
            description="Normalize and apply PCA",
            steps=[
                RecipeStep(
                    type="step_impute_median",
                    columns={"type": "all_numeric_predictors"},
                    params={},
                ),
                RecipeStep(
                    type="step_normalize",
                    columns={"type": "all_numeric_predictors"},
                    params={},
                ),
                RecipeStep(
                    type="step_pca",
                    columns={"type": "all_numeric_predictors"},
                    params={"num_comp": 5},
                ),
            ],
        ),
    ]


@router.get("/categories")
async def list_categories() -> List[str]:
    """List all step categories."""
    categories = set()
    for step in STEP_DEFINITIONS.values():
        categories.add(step.category)
    return sorted(list(categories))


# ============================================================================
# Recipe Bake Preview
# ============================================================================


class BakeRequest(BaseModel):
    """Request to bake (preview) a recipe."""

    file_id: str
    formula: str
    steps: List[Dict[str, Any]]
    max_rows: int = 20
    as_of: Optional[Dict[str, Any]] = None
    date_column: Optional[str] = None
    group_column: Optional[str] = None


class BakeColumnInfo(BaseModel):
    """Column information in baked data."""

    name: str
    dtype: str
    is_new: bool


class DroppedColumnInfo(BaseModel):
    """A column present in the input but absent from the baked output.

    ``dropped_by`` names the step that removed it. This is the load-bearing
    output for feature-selection workflows: a selection step's whole purpose is
    to drop columns, and without attribution the user can see *that* features
    disappeared but not *which step decided so* — making it impossible to tune
    the selector or to iterate on the feature set deliberately.
    """

    name: str
    dropped_by: str


class BakeResponse(BaseModel):
    """Response from baking a recipe preview."""

    columns: Optional[List[BakeColumnInfo]] = None
    rows: Optional[List[Dict[str, Any]]] = None
    row_count_before: Optional[int] = None
    row_count_after: Optional[int] = None
    #: Step that removed ROWS (e.g. step_naomit after a lag). The frontend has
    #: rendered this since inception (RecipePreview.tsx) but the backend never
    #: populated it, so the attribution silently read as "N removed" forever.
    removed_by: Optional[str] = None
    #: Columns dropped by the recipe, each attributed to the step that did it.
    dropped_columns: Optional[List[DroppedColumnInfo]] = None
    #: Step types the preview could not apply and SILENTLY SKIPPED.
    #:
    #: ``_apply_step_to_recipe`` dispatches 45 step types; everything else falls
    #: through to a ``logger.warning`` + ``return recipe``. That warning goes to
    #: the server log, so the user was shown a baked preview that quietly
    #: omitted those steps. For feature selection this is actively misleading:
    #: exactly one selector (``step_vif``) is dispatched, so a recipe built
    #: around ``step_select_lasso`` (or ~50 others) previews as though no
    #: columns were selected at all — indistinguishable from a selector that
    #: legitimately kept everything. Surfacing the list turns a silent wrong
    #: answer into a stated limitation.
    unsupported_steps: Optional[List[str]] = None
    error: Optional[str] = None


@router.post("/bake", response_model=BakeResponse)
async def bake_recipe(request: BakeRequest) -> BakeResponse:
    """
    Preview the result of applying a recipe to data.

    Loads the uploaded CSV, creates a Recipe with the provided formula and steps,
    preps and bakes the data, and returns a preview of the baked result with
    new columns flagged.
    """
    import pandas as pd
    import numpy as np
    from pathlib import Path
    from config import settings

    # M3 (ultra review 2026-06-10, 04 B2): validate the user-supplied file_id
    # before any filesystem join — a crafted id like "../../etc/data" could
    # otherwise read .csv/.parquet files outside UPLOAD_DIR and return a baked
    # preview of them. Same validate_safe_id + validate_path_within_directory
    # pair every other RESULTS_DIR/UPLOAD_DIR route uses.
    file_id = validate_safe_id(request.file_id, "file_id")

    # Load data
    df = None
    for ext in [".csv", ".parquet", ".pq"]:
        file_path = validate_path_within_directory(
            settings.UPLOAD_DIR / f"{file_id}{ext}", settings.UPLOAD_DIR
        )
        if file_path.exists():
            if ext == ".csv":
                df = parse_date_like_columns(pd.read_csv(file_path, parse_dates=True))
            else:
                df = pd.read_parquet(file_path)
            break

    # Also check in-memory cache
    if df is None:
        try:
            from api.routes.data import _data_cache

            if file_id in _data_cache:
                df = _data_cache[file_id]
        except ImportError:
            pass

    if df is None:
        return BakeResponse(error=f"Data not found for file_id: {file_id}")

    try:
        df, _as_of_meta = apply_as_of(
            df,
            request.as_of,
            date_column=request.date_column,
            group_column=request.group_column,
        )
    except ValueError as exc:
        return BakeResponse(error=str(exc))

    try:
        from py_recipes import Recipe

        # Limit input rows for speed. As-of already ran, so the cap cannot
        # keep a vintage that is later than the requested date.
        data_subset = df.head(500).copy()
        original_columns = set(data_subset.columns)
        row_count_before = len(data_subset)

        # Create recipe
        recipe = Recipe(formula=request.formula, template=data_subset)

        # Steps the preview cannot apply. Collected so the response can SAY so:
        # silently skipping a selection step makes the preview look like the
        # selector kept every column.
        supported = _bake_supported_step_types()
        unsupported_steps = sorted(
            {
                str(s.get("type", ""))
                for s in request.steps
                if s.get("type") and supported and str(s.get("type")) not in supported
            }
        )

        # Add steps using the same pattern as the workflow executor
        for step in request.steps:
            step_type = step.get("type", "")
            step_params = step.get("params", {})
            columns_config = step.get("columns", {})

            # Parse columns from frontend format
            cols = _parse_bake_columns(columns_config)

            recipe = _apply_step_to_recipe(recipe, step_type, cols, step_params)

        # Prep and bake
        prepped = recipe.prep(data_subset)
        baked = prepped.bake(data_subset)

        row_count_after = len(baked)

        # Identify new columns
        baked_columns = []
        for col in baked.columns:
            is_new = col not in original_columns
            dtype_str = str(baked[col].dtype)
            baked_columns.append(BakeColumnInfo(name=col, dtype=dtype_str, is_new=is_new))

        # ---------------------------------------------------------------
        # Attribute what the recipe REMOVED, per step.
        #
        # Only replay when something actually disappeared: attribution costs
        # one prep/bake per step, so a recipe that drops nothing (the common
        # case) pays nothing. Replay is on the same `data_subset`, so the
        # attributed result is consistent with the preview above.
        #
        # Best-effort by construction: a step that raises mid-replay stops the
        # attribution loop rather than failing the whole preview — the user
        # still gets their baked columns and rows. Partial attribution is
        # strictly better than none, and never fabricated.
        # ---------------------------------------------------------------
        dropped_columns: List[DroppedColumnInfo] = []
        removed_by: Optional[str] = None
        final_columns = set(baked.columns)
        lost_columns = original_columns - final_columns
        lost_rows = row_count_before != row_count_after

        if lost_columns or lost_rows:
            try:
                partial = Recipe(formula=request.formula, template=data_subset)
                prev_cols = set(data_subset.columns)
                prev_rows = row_count_before
                attributed: set = set()

                for step in request.steps:
                    step_type = step.get("type", "")
                    partial = _apply_step_to_recipe(
                        partial,
                        step_type,
                        _parse_bake_columns(step.get("columns", {})),
                        step.get("params", {}),
                    )
                    stage = partial.prep(data_subset).bake(data_subset)
                    stage_cols = set(stage.columns)

                    # Columns this step removed (and no earlier step had).
                    for col in sorted((prev_cols - stage_cols) - attributed):
                        if col in original_columns:
                            dropped_columns.append(
                                DroppedColumnInfo(name=col, dropped_by=step_type)
                            )
                            attributed.add(col)

                    # First step that removed rows owns the row-count delta.
                    if removed_by is None and len(stage) != prev_rows:
                        removed_by = step_type

                    prev_cols = stage_cols
                    prev_rows = len(stage)
            except Exception as attribution_error:  # noqa: BLE001
                # Never let attribution break the preview it is annotating.
                logger.warning(
                    "Bake attribution failed (preview still returned): %s",
                    attribution_error,
                )

        # Convert preview rows, replacing NaN with None
        preview_df = baked.head(request.max_rows)
        rows = []
        for _, row in preview_df.iterrows():
            row_dict = {}
            for col in preview_df.columns:
                val = row[col]
                if pd.isna(val):
                    row_dict[col] = None
                elif isinstance(val, (np.integer,)):
                    row_dict[col] = int(val)
                elif isinstance(val, (np.floating,)):
                    row_dict[col] = float(val)
                elif isinstance(val, pd.Timestamp):
                    row_dict[col] = val.isoformat()
                else:
                    row_dict[col] = val
            rows.append(row_dict)

        return BakeResponse(
            columns=baked_columns,
            rows=rows,
            row_count_before=row_count_before,
            row_count_after=row_count_after,
            removed_by=removed_by,
            dropped_columns=dropped_columns or None,
            unsupported_steps=unsupported_steps or None,
            error=None,
        )

    except Exception as e:
        logger.warning(f"Recipe bake failed: {e}")
        return BakeResponse(error=str(e))


def _parse_bake_columns(columns_config: Any):
    """Parse the frontend's column selector format for the bake preview.

    Delegates to the real executor's parse_columns_config (workflow_executor.py)
    so the preview resolves named selectors (all_numeric_predictors, ...) and
    pattern_combo the SAME way the actual run does. The previous
    from-scratch reimplementation returned None for every named selector and
    pattern_combo -- which step_lag/step_lead/step_rolling then coerced to an
    explicit `[]` (`cols or []`), silently showing zero lag/rolling features
    in the preview while the real run created them.
    """
    return parse_columns_config(columns_config)


def _parse_str_list(value, default: Optional[List[str]] = None) -> Optional[List[str]]:
    """Coerce 'mean' / 'mean,std' / '[mean, std]' / ['mean','std'] to a list of
    strings. Mirrors the executor's inline stats-string parsing (step_rolling/
    step_ewm/step_expanding) so the preview doesn't iterate a raw CSV string
    character-by-character."""
    if value is None:
        return default
    if isinstance(value, str):
        stripped = value.strip().strip("[]")
        parsed = [s.strip().strip("'\"") for s in stripped.split(",") if s.strip()]
        return parsed or default
    return list(value)


@lru_cache(maxsize=1)
def _bake_supported_step_types() -> frozenset:
    """Step types ``_apply_step_to_recipe`` can actually apply.

    Derived by parsing the dispatch chain's own source rather than maintained by
    hand, so it cannot drift from the branches it describes — a hand-written
    list would be one more registry to fall out of sync, which is the exact
    class of bug this whole area suffers from.
    """
    import ast
    import inspect
    import textwrap

    found: set = set()
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(_apply_step_to_recipe)))
        for node in ast.walk(tree):
            if isinstance(node, ast.Compare) and isinstance(node.left, ast.Name):
                if node.left.id == "step_type":
                    for comparator in node.comparators:
                        if isinstance(comparator, ast.Constant) and isinstance(
                            comparator.value, str
                        ):
                            found.add(comparator.value)
    except Exception:  # noqa: BLE001 — a parse failure must not break bake
        return frozenset()
    return frozenset(found)


def _apply_step_to_recipe(
    recipe, step_type: str, cols: Optional[List[str]], params: Dict[str, Any]
):
    """Apply a single step to a recipe, returning the updated recipe.

    Covers the most commonly used steps. Steps without direct recipe method
    mappings are skipped with a log warning — callers should report them via
    ``BakeResponse.unsupported_steps`` so the omission is visible to the user
    rather than only to the server log.
    """
    # Imputation
    if step_type == "step_impute_mean":
        return recipe.step_impute_mean(columns=cols)
    elif step_type == "step_impute_median":
        return recipe.step_impute_median(columns=cols)
    elif step_type == "step_impute_mode":
        return recipe.step_impute_mode(columns=cols)
    elif step_type == "step_impute_knn":
        return recipe.step_impute_knn(columns=cols, neighbors=params.get("neighbors", 5))
    elif step_type == "step_impute_bag":
        return recipe.step_impute_bag(columns=cols, trees=params.get("trees", 25))
    elif step_type == "step_impute_linear":
        return recipe.step_impute_linear(
            columns=cols,
            limit=params.get("limit"),
            limit_direction=params.get("limit_direction", "both"),
        )
    elif step_type == "step_indicate_na":
        return recipe.step_indicate_na(columns=cols, prefix=params.get("prefix", "na_"))
    # Normalization
    elif step_type == "step_normalize":
        return recipe.step_normalize(columns=cols)
    elif step_type == "step_center":
        return recipe.step_center(columns=cols)
    elif step_type == "step_scale":
        return recipe.step_scale(columns=cols)
    elif step_type == "step_range":
        return recipe.step_range(
            columns=cols, min_val=params.get("min_val", 0), max_val=params.get("max_val", 1)
        )
    elif step_type == "step_log":
        return recipe.step_log(
            columns=cols, offset=params.get("offset", 0), inplace=bool(params.get("inplace", False))
        )
    elif step_type == "step_sqrt":
        return recipe.step_sqrt(columns=cols, inplace=bool(params.get("inplace", False)))
    elif step_type == "step_boxcox":
        return recipe.step_boxcox(columns=cols, inplace=bool(params.get("inplace", False)))
    elif step_type == "step_yeojohnson":
        return recipe.step_yeojohnson(columns=cols, inplace=bool(params.get("inplace", False)))
    elif step_type == "step_inverse":
        return recipe.step_inverse(
            columns=cols, offset=params.get("offset", 0), inplace=bool(params.get("inplace", False))
        )
    # Encoding
    elif step_type == "step_dummy":
        return recipe.step_dummy(columns=cols, one_hot=params.get("one_hot", False))
    elif step_type == "step_one_hot":
        return recipe.step_dummy(columns=cols, one_hot=True)
    elif step_type == "step_integer" or step_type == "step_ordinal":
        return recipe.step_integer(columns=cols)
    elif step_type == "step_other":
        return recipe.step_other(
            columns=cols,
            threshold=params.get("threshold", 0.05),
            other_label=params.get("other_label", params.get("other", "other")),
        )
    elif step_type == "step_novel":
        return recipe.step_novel(
            columns=cols, novel_label=params.get("novel_label", params.get("new_level", "new"))
        )
    elif step_type == "step_unknown":
        return recipe.step_unknown(
            columns=cols,
            unknown_label=params.get("unknown_label", params.get("new_level", "unknown")),
        )
    # Feature engineering
    elif step_type == "step_poly":
        return recipe.step_poly(columns=cols, degree=params.get("degree", 2))
    elif step_type == "step_pca":
        return recipe.step_pca(columns=cols, num_comp=params.get("num_comp", 5))
    elif step_type == "step_pca_sparse":
        num_comp = params.get("num_comp", 2)
        if num_comp is None:
            num_comp = 2
        return recipe.step_pca_sparse(
            columns=cols, num_comp=int(num_comp), alpha=float(params.get("alpha", 1.0))
        )
    elif step_type == "step_umap":
        return recipe.step_umap(
            columns=cols,
            n_neighbors=int(params.get("n_neighbors", 15)),
            n_components=int(params.get("n_components", 2)),
            min_dist=float(params.get("min_dist", 0.1)),
        )
    elif step_type == "step_lencode_bayes":
        outcome_col = params.get("outcome") or recipe._extract_outcome_from_formula()
        return recipe.step_lencode_bayes(
            columns=cols,
            outcome=outcome_col or "",
            prior_count=float(params.get("prior_count", 5.0)),
        )
    elif step_type == "step_lencode_glm":
        outcome_col = params.get("outcome") or recipe._extract_outcome_from_formula()
        return recipe.step_lencode_glm(
            columns=cols,
            outcome=outcome_col or "",
            alpha=float(params.get("alpha", 1.0)),
        )
    elif step_type == "step_lencode_mixed":
        outcome_col = params.get("outcome") or recipe._extract_outcome_from_formula()
        return recipe.step_lencode_mixed(columns=cols, outcome=outcome_col or "")
    elif step_type == "step_ica":
        return recipe.step_ica(columns=cols, num_comp=params.get("num_comp", 5))
    elif step_type == "step_pls":
        return recipe.step_pls(columns=cols, num_comp=params.get("num_comp", 5))
    # Time series
    elif step_type == "step_lag":
        # Accept both `lags` (library name, preferred) and `lag` (legacy
        # alias). The catalog sends a comma-joined STRING ("1,7,14"), not a
        # list -- CSV-parse it like the executor does, or `.shift('1,7,14')`
        # crashes when explicit columns are set.
        lags = _parse_int_list(params.get("lags", params.get("lag"))) or [1]
        # `cols` is None when no explicit selector was resolved -- pass it
        # through as-is so the step falls back to its own default selector
        # (resolve_step_columns) instead of forcing an explicit empty list
        # (which py_recipes treats as "select nothing", not "use default").
        return recipe.step_lag(columns=cols, lags=lags, group_by=params.get("group_by") or None)
    elif step_type == "step_lead":
        leads = _parse_int_list(params.get("leads", params.get("lead"))) or [1]
        return recipe.step_lead(columns=cols, leads=leads)
    elif step_type == "step_diff":
        return recipe.step_diff(columns=cols, lag=params.get("lag", 1))
    elif step_type == "step_pct_change":
        return recipe.step_pct_change(columns=cols, lag=params.get("lag", 1))
    elif step_type == "step_rolling":
        return recipe.step_rolling(
            columns=cols,
            window=params.get("window", 7),
            stats=_parse_str_list(params.get("stats")),
            closed=params.get("closed", "left"),
            group_by=params.get("group_by") or None,
        )
    elif step_type == "step_ewm":
        return recipe.step_ewm(
            columns=cols,
            span=params.get("span", 7),
            statistics=_parse_str_list(
                params.get("statistics", params.get("statistic")), default=["mean"]
            ),
        )
    elif step_type == "step_expanding":
        # `statistic=` (singular) is not a step_expanding kwarg at all --
        # the real param is `statistics=` (list) -- so this always raised
        # TypeError inside the bake try-block.
        return recipe.step_expanding(
            columns=cols,
            statistics=_parse_str_list(
                params.get("statistics", params.get("statistic")), default=["mean"]
            ),
            exclude_current=params.get("exclude_current", True),
            min_periods=params.get("min_periods", 1),
        )
    elif step_type == "step_date":
        # `columns=` is wrong here too -- step_date takes a single `column`,
        # not a selector list; mirror the executor's resolution order
        # (step_params['column'] first, then the explicit column pick). The
        # catalog's `features` default is a preset token ('all'/'basic'/...),
        # not a library-valid feature list, so translate it too.
        date_col = params.get("column") or (cols[0] if cols else None)
        features = resolve_step_date_features(
            params.get("features", ["year", "month", "day", "dayofweek"])
        )
        return recipe.step_date(column=date_col, features=features)
    elif step_type == "step_fourier":
        # `columns=` is not a step_fourier kwarg -- it takes a single
        # `date_column` (required positional) -- so this always raised
        # TypeError inside the bake try-block.
        date_col = params.get("date_column") or (cols[0] if cols else None)
        return recipe.step_fourier(
            date_column=date_col, period=params.get("period", 365), K=params.get("K", 3)
        )
    elif step_type == "step_holiday":
        # Same issue as step_fourier: step_holiday takes `date_column`, not
        # `columns`.
        date_col = params.get("date_column") or (cols[0] if cols else None)
        return recipe.step_holiday(date_column=date_col, country=params.get("country", "US"))
    elif step_type == "step_stationary":
        suffix = params.get("suffix", "_diff")
        if isinstance(suffix, str) and suffix.strip().lower() in ("none", ""):
            suffix = None
        return recipe.step_stationary(
            columns=cols,
            test=params.get("test", params.get("method", "adf")),
            max_diff=params.get("max_diff", 2),
            alpha=params.get("alpha", 0.05),
            group_by=params.get("group_by") or None,
            suffix=suffix,
            keep_original=bool(params.get("keep_original", True)),
        )
    elif step_type == "step_corr":
        # step_corr has no Recipe method of that name -- it maps to
        # step_select_corr (outcome-aware), matching the executor.
        outcome_col = recipe._extract_outcome_from_formula()
        return recipe.step_select_corr(outcome=outcome_col, threshold=params.get("threshold", 0.9))
    elif step_type in (
        "step_select_auto",
        "step_predictors_best",
        "step_predictor_best",
        "step_predictors_desirability",
        "step_predictor_desirability",
    ):
        outcome_col = params.get("outcome") or recipe._extract_outcome_from_formula()
        scores = params.get("scores")
        if isinstance(scores, str):
            scores = [part.strip() for part in scores.split(",") if part.strip()]
        kwargs: Dict[str, Any] = {
            "outcome": outcome_col,
            "columns": cols,
            "prop_terms": params.get("prop_terms"),
            "top_n": params.get("top_n"),
        }
        if scores:
            kwargs["scores"] = scores
        return getattr(recipe, step_type)(**kwargs)
    elif step_type == "step_predictor_retain":
        expression = params.get("expression")
        if not isinstance(expression, str) or not expression.strip():
            raise ValueError("step_predictor_retain requires a non-empty 'expression'")
        return recipe.step_predictor_retain(
            expression=expression,
            outcome=params.get("outcome") or recipe._extract_outcome_from_formula(),
            columns=cols,
            score_options=params.get("score_options") or None,
        )
    elif step_type == "step_vif":
        outcome_col = recipe._extract_outcome_from_formula()
        return recipe.step_vif(
            columns=cols,
            threshold=params.get("threshold", 10.0),
            outcome=outcome_col,
            method=params.get("method", "standard"),
        )
    # Filtering
    elif step_type == "step_naomit":
        return recipe.step_naomit(columns=cols)
    elif step_type == "step_rm":
        return recipe.step_rm(columns=cols)
    elif step_type == "step_zv":
        return recipe.step_zv(columns=cols)
    elif step_type == "step_nzv":
        return recipe.step_nzv(columns=cols)
    # Row operations
    elif step_type == "step_discretize":
        return recipe.step_discretize(columns=cols, num_breaks=params.get("num_breaks", 4))
    elif step_type == "step_eix":
        # Same construction as the executor: an UNFITTED booster fitted inside
        # prep() on the rows the preview preps on (never a pre-fitted model).
        from py_recipes.steps.interaction_detection import StepEIX
        from services.workflow_executor import _build_eix_booster

        top_n = params.get("top_n")
        return recipe.add_step(
            StepEIX(
                tree_model=_build_eix_booster(params),
                outcome=recipe._extract_outcome_from_formula(),
                option=params.get("option", "both"),
                top_n=int(top_n) if top_n not in (None, "") else None,
                min_gain=float(params.get("min_gain", 0.0)),
                create_interactions=bool(params.get("create_interactions", True)),
                keep_original_cols=bool(params.get("keep_original_cols", False)),
                fit_in_prep=True,
                columns=cols,
            )
        )
    else:
        logger.warning(f"Step type '{step_type}' not supported in bake preview, skipping")
        return recipe


# ============================================================================
# Data-driven recipe step recommendations
# ============================================================================


def _load_dataset_for_recommend(dataset_id: str):
    """Load an uploaded dataset by id as a DataFrame.

    Reuses the same UPLOAD_DIR-on-disk + in-memory cache lookup the bake
    endpoint uses, with the standard path-traversal guards. Returns the
    DataFrame, or None when no data file exists for the id.
    """
    import pandas as pd
    from config import settings

    file_id = validate_safe_id(dataset_id, "dataset_id")

    df = None
    for ext in [".csv", ".parquet", ".pq"]:
        file_path = validate_path_within_directory(
            settings.UPLOAD_DIR / f"{file_id}{ext}", settings.UPLOAD_DIR
        )
        if file_path.exists():
            if ext == ".csv":
                df = parse_date_like_columns(pd.read_csv(file_path, parse_dates=True))
            else:
                df = pd.read_parquet(file_path)
            break

    # Fall back to the in-memory cache populated by the upload endpoint.
    if df is None:
        try:
            from api.routes.data import _data_cache

            if file_id in _data_cache:
                df = _data_cache[file_id]
        except ImportError:
            pass

    return df


def _step_to_recommended(step_dict: Dict[str, Any], reason: str) -> RecommendedStep:
    """Map an engine ``(step_dict, reason)`` pair onto the response shape.

    The engine emits ``{"step", "columns", "params"}``. ``columns`` is a list
    (possibly empty) and ``params`` is a dict (possibly empty). We render
    ``columns`` as a comma-joined string (None when empty/missing) and pass
    ``params`` through untouched (None when empty).
    """
    raw_columns = step_dict.get("columns")
    if isinstance(raw_columns, (list, tuple)) and len(raw_columns) > 0:
        columns = ", ".join(str(c) for c in raw_columns)
    elif isinstance(raw_columns, str) and raw_columns:
        columns = raw_columns
    else:
        columns = None

    raw_params = step_dict.get("params")
    params = raw_params if raw_params else None

    return RecommendedStep(
        step=step_dict.get("step", ""),
        reason=reason,
        params=params,
        columns=columns,
    )


@router.post("/recommend", response_model=RecommendResponse)
async def recommend_steps(request: RecommendRequest) -> RecommendResponse:
    """Return data-driven, model-aware recipe step recommendations.

    Calls the ``recommend_recipe_steps`` rule engine (via its pure helpers
    ``_analyze_columns`` + ``_build_recommendations`` in
    ``py_mcp/tools/recipes.py``) as the single source of truth — no rules are
    re-implemented here. The engine's prioritized
    ``(priority, step_dict, reason)`` tuples are bucketed into the
    ``essential`` / ``recommended`` / ``optional`` tiers the frontend expects.

    Request body (``RecommendRequest``):
    - ``dataset_id`` (str, required): id of a previously uploaded dataset.
    - ``outcome`` (str, required): target/outcome column name.
    - ``model_type`` (str, optional): tailors suggestions to the model family.
    - ``intent`` (str, optional): "prediction" (default), "inference", or
      "feature_engineering".
    """
    # Lazy import so the route module loads even if py_mcp MCP extras are
    # unavailable. Prefer the dep-light recommend_engine (no fastmcp) so a
    # default dashboard install works (ultrareview DASH-RECOMMEND).
    from py_mcp.recommend_engine import (
        VALID_INTENTS as _VALID_INTENTS,
        analyze_columns as _analyze_columns,
        build_recommendations as _build_recommendations,
    )

    # Validate intent (mirror the engine's own validation; default to prediction)
    intent = request.intent or "prediction"
    if intent not in _VALID_INTENTS:
        raise HTTPException(
            status_code=400,
            detail=(f"Invalid intent '{intent}'. Valid intents: " f"{sorted(_VALID_INTENTS)}."),
        )

    # Load dataset
    df = _load_dataset_for_recommend(request.dataset_id)
    if df is not None and request.as_of:
        try:
            df, _as_of_meta = apply_as_of(
                df,
                request.as_of,
                date_column=request.date_column,
                group_column=request.group_column,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
    if df is None:
        raise HTTPException(
            status_code=404,
            detail=f"Dataset not found for id: {request.dataset_id}",
        )

    # Validate outcome column
    if request.outcome not in df.columns:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Outcome column '{request.outcome}' not found in dataset. "
                f"Available columns: {list(df.columns)}"
            ),
        )

    # Call the engine (single source of truth)
    analysis = _analyze_columns(df, request.outcome)
    recommendations = _build_recommendations(analysis, request.model_type, intent)

    # Bucket by priority tier
    tiers: Dict[str, List[RecommendedStep]] = {
        "essential": [],
        "recommended": [],
        "optional": [],
    }
    for priority, step_dict, reason in recommendations:
        bucket = tiers.get(priority)
        if bucket is None:
            # Defensive: an unexpected tier shouldn't be silently dropped.
            logger.warning("Unknown recommendation priority %r; treating as optional", priority)
            bucket = tiers["optional"]
        bucket.append(_step_to_recommended(step_dict, reason))

    return RecommendResponse(
        essential=tiers["essential"],
        recommended=tiers["recommended"],
        optional=tiers["optional"],
    )


class FeatureSelectionCatalogueRow(BaseModel):
    """One row of docs/reviews/feature-selection-catalogue.md."""

    group: str
    step: str
    role: str
    class_name: str
    implementation: str
    needs_outcome: bool
    allowlist: bool
    test: str
    studio: str
    mcp: str
    textbook: str
    status: str


@router.get("/feature-selection-catalogue", response_model=List[FeatureSelectionCatalogueRow])
async def feature_selection_catalogue() -> List[FeatureSelectionCatalogueRow]:
    """Return the review catalogue. The markdown file stays the source of truth.

    A missing file is a 503 with a clear detail. The Space still boots when
    the markdown was not copied into the image.
    """
    try:
        rows = load_feature_selection_catalogue()
    except FileNotFoundError as exc:
        logger.warning("feature-selection catalogue unavailable: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return [FeatureSelectionCatalogueRow(**row) for row in rows]
