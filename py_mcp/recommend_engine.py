"""Dep-light recipe recommendation engine.

Pure helpers used by both the MCP ``recommend_recipe_steps`` tool and the
React dashboard ``POST /api/recipes/recommend`` endpoint. Kept free of
``fastmcp`` / MCP server imports so a default dashboard install (core
``py-tidymodels`` only) can recommend steps without optional MCP extras
(ultrareview DASH-RECOMMEND).
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd


def _is_text_or_category(series: "pd.Series") -> bool:
    """True for string/object/categorical columns on pandas 2 and 3.

    pandas 3 gives text columns the dedicated ``str`` dtype, so ``dtype == "object"``
    alone misses them.
    """
    return (
        pd.api.types.is_string_dtype(series)
        or pd.api.types.is_object_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
    )


logger = logging.getLogger("py_mcp.recommend_engine")

MODEL_GROUPS = {
    "linear": {"linear_reg", "poisson_reg", "gen_additive_mod", "panel_reg", "pls"},
    "tree": {
        "decision_tree",
        "rand_forest",
        "bag_tree",
        "extra_trees",
        "boost_tree",
        "arima_boost",
        "prophet_boost",
        "hybrid_model",
    },
    "svm": {"svm_rbf", "svm_linear", "svm_poly"},
    "distance": {"nearest_neighbor"},
    "neural": {"mlp", "neural_prophet_reg"},
    "timeseries": {
        "arima_reg",
        "dynamic_reg",
        "prophet_reg",
        "exp_smoothing",
        "seasonal_reg",
        "varmax_reg",
        "tbats_reg",
        "theta_reg",
        "croston_reg",
        "stl_reg",
        "recursive_reg",
        "window_reg",
    },
}

VALID_INTENTS = {"prediction", "inference", "feature_engineering"}


# Alternatives per emitted step. Kept out of the (priority, step_dict, reason)
# tuples so existing callers that unpack 3-tuples are unaffected. Every
# alternative name must be a method on py_recipes.recipe.Recipe (tested).
STEP_ALTERNATIVES: dict[str, list[dict[str, str]]] = {
    "step_filter_missing": [
        {
            "step": "step_impute_knn",
            "when": "Better when the sparse columns are correlated with other predictors and you would rather keep them than drop them.",
        },
        {
            "step": "step_impute_mice",
            "when": "Better when missingness is substantial and you want imputations that preserve multivariate structure.",
        },
    ],
    "step_impute_median": [
        {
            "step": "step_impute_mean",
            "when": "Better when the column is roughly symmetric with no outliers, so the mean is the more efficient fill.",
        },
        {
            "step": "step_impute_knn",
            "when": "Better when values are predictable from neighbouring rows or correlated predictors.",
        },
        {
            "step": "step_impute_linear",
            "when": "Better when the column has a strong linear relationship with other predictors.",
        },
    ],
    "step_impute_mode": [
        {
            "step": "step_unknown",
            "when": "Better when missingness is itself informative and should become its own category.",
        },
    ],
    "step_integer": [
        {
            "step": "step_dummy",
            "when": "Better when the model is linear or distance-based and integer codes would imply a false ordering.",
        },
        {
            "step": "step_target_encode",
            "when": "Better when cardinality is high and one-hot columns would explode the feature count.",
        },
    ],
    "step_dummy": [
        {
            "step": "step_other",
            "when": "Better when some levels are rare; pool them into 'other' before step_dummy to avoid sparse columns.",
        },
        {
            "step": "step_target_encode",
            "when": "Better when cardinality is high and one-hot encoding would create too many columns.",
        },
        {
            "step": "step_integer",
            "when": "Better when the model is tree-based and does not need one-hot columns.",
        },
    ],
    "step_lag": [
        {
            "step": "step_lag_auto",
            "when": "Better when you do not know which lags matter and want them chosen from the data.",
        },
    ],
    "step_rolling": [
        {
            "step": "step_lag",
            "when": "Better when the raw previous values matter more than their smoothed statistics.",
        },
    ],
    "step_naomit": [
        {
            "step": "step_impute_locf",
            "when": "Better when you must keep every row and carrying the last observation forward is acceptable.",
        },
    ],
    "step_date": [
        {
            "step": "step_fourier",
            "when": "Better when the signal is smoothly periodic and calendar dummies would be too coarse.",
        },
    ],
    "step_normalize": [
        {
            "step": "step_range",
            "when": "Better when the model needs features bounded to a fixed interval such as [0, 1].",
        },
        {
            "step": "step_scale",
            "when": "Better when you want to rescale spread without shifting the mean (sparse or zero-anchored data).",
        },
        {
            "step": "step_center",
            "when": "Better when only the mean should be removed and scale already is comparable.",
        },
    ],
    "step_log": [
        {
            "step": "step_yeojohnson",
            "when": "Better when the column contains zeros or negative values, or you want the power fitted from the data.",
        },
        {
            "step": "step_boxcox",
            "when": "Better when the column is strictly positive and you want the power fitted from the data.",
        },
        {
            "step": "step_sqrt",
            "when": "Better when skew is moderate and a gentler transform is enough.",
        },
    ],
    "step_yeojohnson": [
        {
            "step": "step_boxcox",
            "when": "Better when the column is strictly positive; Box-Cox is simpler to interpret.",
        },
        {
            "step": "step_log",
            "when": "Better when the values are non-negative and a plain log is easier to explain.",
        },
    ],
    "step_nzv": [
        {
            "step": "step_zv",
            "when": "Better when you only want to drop strictly constant columns and keep low-variance ones.",
        },
        {
            "step": "step_select_variance_threshold",
            "when": "Better when you want to set an explicit variance cut-off.",
        },
    ],
    "step_corr": [
        {
            "step": "step_select_corr_cluster",
            "when": "Better when correlated features form groups and you want one representative per group.",
        },
        {
            "step": "step_select_smart_corr",
            "when": "Better when you want the correlation filter to keep the feature more related to the outcome.",
        },
        {
            "step": "step_pca",
            "when": "Better when you prefer to compress correlated features into components instead of dropping them.",
        },
    ],
    "step_fourier": [
        {
            "step": "step_date",
            "when": "Better when seasonality is calendar-driven (month, weekday) rather than smoothly periodic.",
        },
    ],
    "step_vif": [
        {
            "step": "step_select_corr_cluster",
            "when": "Better when you want a cheaper, pairwise-correlation based collinearity filter.",
        },
        {
            "step": "step_select_ridge",
            "when": "Better when you want regularisation to handle collinearity rather than removing predictors.",
        },
    ],
    "step_pvalue": [
        {
            "step": "step_select_lasso",
            "when": "Better when you want sparsity chosen by penalised fit rather than significance tests.",
        },
        {
            "step": "step_select_stepwise",
            "when": "Better when you want an explicit forward/backward selection path.",
        },
    ],
    "step_boruta": [
        {
            "step": "step_select_lasso",
            "when": "Better when the relationships are roughly linear and you want a faster selector.",
        },
        {
            "step": "step_select_permutation",
            "when": "Better when you want importance measured on a model you already trust.",
        },
    ],
    "step_poly": [
        {
            "step": "step_ns",
            "when": "Better when you need flexible non-linear terms that behave well at the edges of the data.",
        },
        {
            "step": "step_bs",
            "when": "Better when you want a spline basis with local flexibility instead of global polynomials.",
        },
    ],
}


def alternatives_for(step_name: str) -> list[dict[str, str]]:
    """Return alternative steps (``{"step", "when"}`` dicts) for ``step_name``.

    Empty list if the step has no documented alternatives.
    """
    return [dict(a) for a in STEP_ALTERNATIVES.get(step_name, [])]


def get_model_group(model_type: str | None) -> str | None:
    """Return the group name for a model type, or None if unknown."""
    if model_type is None:
        return None
    for group, members in MODEL_GROUPS.items():
        if model_type in members:
            return group
    return None


def analyze_columns(df: pd.DataFrame, target: str) -> dict:
    """Compute per-column stats and aggregate dataset characteristics.

    Returns a dict with keys: columns (per-col stats), numeric_predictors,
    categorical_predictors, date_cols, group_cols, nan_cols_numeric,
    nan_cols_categorical, high_skew_cols, wide_range_cols, many_predictors,
    seasonality_hint.
    """
    # Detect date columns (same logic as profile_for_modeling)
    date_cols = []
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            date_cols.append(col)
        elif any(hint in col.lower() for hint in ("date", "time", "timestamp")):
            try:
                pd.to_datetime(df[col].dropna().head(20))
                date_cols.append(col)
            except (ValueError, TypeError):
                pass

    # Detect group columns (low cardinality categoricals: 2-20 unique)
    # Only classify as group_cols when date columns are present (panel data pattern).
    # Otherwise they remain categorical predictors.
    group_cols = []
    if date_cols:
        for col in df.columns:
            if col in date_cols or col == target:
                continue
            if _is_text_or_category(df[col]):
                nunique = df[col].nunique()
                if 2 <= nunique <= 20:
                    group_cols.append(col)

    # Identify predictors (exclude target, date, group)
    exclude = set(date_cols + group_cols + [target])
    numeric_predictors = [
        c for c in df.select_dtypes(include=["number"]).columns if c not in exclude
    ]
    categorical_predictors = [
        c for c in df.columns if c not in exclude and _is_text_or_category(df[c])
    ]

    # Per-column statistics
    col_stats = {}
    for col in df.columns:
        if col == target or col in date_cols or col in group_cols:
            continue
        n = len(df)
        nan_ratio = float(df[col].isna().sum()) / n if n > 0 else 0.0
        stats = {"nan_ratio": nan_ratio}

        if pd.api.types.is_numeric_dtype(df[col]):
            valid = df[col].dropna()
            stats["unique_ratio"] = float(valid.nunique()) / n if n > 0 else 0.0
            stats["zero_ratio"] = float((valid == 0).sum()) / len(valid) if len(valid) > 0 else 0.0
            stats["min"] = float(valid.min()) if len(valid) > 0 else 0.0
            stats["max"] = float(valid.max()) if len(valid) > 0 else 0.0
            stats["std"] = float(valid.std()) if len(valid) > 1 else 0.0
            stats["mean"] = float(valid.mean()) if len(valid) > 0 else 0.0
            # Skewness
            try:
                from scipy.stats import skew as _skew

                stats["skewness"] = (
                    float(_skew(valid, nan_policy="omit")) if len(valid) > 2 else 0.0
                )
            except ImportError:
                stats["skewness"] = 0.0
        col_stats[col] = stats

    # Aggregated derived features
    nan_cols_numeric = [
        c for c in numeric_predictors if col_stats.get(c, {}).get("nan_ratio", 0) > 0
    ]
    nan_cols_categorical = [
        c for c in categorical_predictors if c in col_stats and col_stats[c].get("nan_ratio", 0) > 0
    ]
    high_skew_cols = [
        c for c in numeric_predictors if abs(col_stats.get(c, {}).get("skewness", 0)) > 2
    ]
    # A column is "wide range" when it has a large coefficient of variation,
    # meaning the spread is much bigger than the level.  We guard with
    # |mean| > 1 to avoid flagging zero-centred data like standardised
    # scores or residuals where CV is meaningless.
    wide_range_cols = [
        c
        for c in numeric_predictors
        if (
            abs(col_stats.get(c, {}).get("mean", 0)) > 1.0
            and col_stats.get(c, {}).get("std", 0) / abs(col_stats[c]["mean"]) > 3
        )
    ]
    many_predictors = (len(numeric_predictors) + len(categorical_predictors)) > 15

    # Seasonality hint from date column frequency
    seasonality_hint = None
    if date_cols:
        try:
            date_series = df[date_cols[0]]
            if not pd.api.types.is_datetime64_any_dtype(date_series):
                date_series = pd.to_datetime(date_series)
            freq = pd.infer_freq(date_series.dropna())
            if freq:
                seasonality_hint = freq
        except Exception:
            logger.debug("Error inferring frequency from date column", exc_info=True)

    return {
        "columns": col_stats,
        "target": target,
        "numeric_predictors": numeric_predictors,
        "categorical_predictors": categorical_predictors,
        "date_cols": date_cols,
        "group_cols": group_cols,
        "nan_cols_numeric": nan_cols_numeric,
        "nan_cols_categorical": nan_cols_categorical,
        "high_skew_cols": high_skew_cols,
        "wide_range_cols": wide_range_cols,
        "many_predictors": many_predictors,
        "seasonality_hint": seasonality_hint,
    }


def build_recommendations(
    analysis: dict,
    model_type: str | None,
    intent: str,
) -> list[tuple]:
    """Build prioritized recipe step recommendations.

    Returns list of (priority, step_dict, reason) tuples.
    Priority is "essential", "recommended", or "optional".
    """
    recs: list[tuple] = []
    group = get_model_group(model_type)
    col_stats = analysis["columns"]

    # 1-2. NaN numeric columns
    low_nan_cols = [
        c for c in analysis["nan_cols_numeric"] if col_stats.get(c, {}).get("nan_ratio", 0) < 0.2
    ]
    high_nan_cols = [
        c for c in analysis["nan_cols_numeric"] if col_stats.get(c, {}).get("nan_ratio", 0) >= 0.2
    ]
    if high_nan_cols:
        recs.append(
            (
                "essential",
                {
                    "step": "step_filter_missing",
                    "columns": high_nan_cols,
                    "params": {"threshold": 0.2},
                },
                f"Columns {high_nan_cols} have >=20% missing values; filter first then impute remaining",
            )
        )
    all_nan_numeric = analysis["nan_cols_numeric"]
    if all_nan_numeric:
        recs.append(
            (
                "essential",
                {"step": "step_impute_median", "columns": all_nan_numeric, "params": {}},
                f"Impute NaN in numeric columns: {all_nan_numeric}",
            )
        )

    # 3. NaN categorical columns
    if analysis["nan_cols_categorical"]:
        recs.append(
            (
                "essential",
                {
                    "step": "step_impute_mode",
                    "columns": analysis["nan_cols_categorical"],
                    "params": {},
                },
                f"Impute NaN in categorical columns: {analysis['nan_cols_categorical']}",
            )
        )

    # 4-5. Categorical encoding (model-dependent)
    if analysis["categorical_predictors"]:
        if group == "tree":
            recs.append(
                (
                    "essential",
                    {
                        "step": "step_integer",
                        "columns": analysis["categorical_predictors"],
                        "params": {},
                    },
                    "Tree-based models work well with integer-encoded categoricals",
                )
            )
        else:
            recs.append(
                (
                    "essential",
                    {
                        "step": "step_dummy",
                        "columns": analysis["categorical_predictors"],
                        "params": {},
                    },
                    "Non-tree models require one-hot (dummy) encoding for categoricals",
                )
            )

    # 6. Time series / panel data steps
    is_ts = bool(analysis["date_cols"])
    if is_ts:
        if analysis["numeric_predictors"]:
            ts_targets = analysis["numeric_predictors"][:3]
        else:
            # Univariate series: no numeric predictors besides the target
            # itself (analyze_columns excludes it). step_lag/step_rolling
            # auto-fall-back to the target column in exactly this case (see
            # CLAUDE.md "Univariate auto-detection" policy), so mirror that
            # fallback here -- otherwise the single most common TS dataset
            # shape (date + one numeric column) never gets AR features.
            target = analysis.get("target")
            ts_targets = [target] if target else []
        if ts_targets:
            recs.append(
                (
                    "essential",
                    {"step": "step_lag", "columns": ts_targets, "params": {"lags": [1, 7, 14]}},
                    "Time series data benefits from lagged features",
                )
            )
            recs.append(
                (
                    "essential",
                    {
                        "step": "step_rolling",
                        "columns": ts_targets,
                        "params": {"window": 7, "statistics": ["mean", "std"]},
                    },
                    "Rolling statistics capture recent trends",
                )
            )
            recs.append(
                (
                    "essential",
                    {"step": "step_naomit", "columns": [], "params": {}},
                    "Remove rows with NaN introduced by lag/rolling steps",
                )
            )

    # 7. Date columns
    if analysis["date_cols"]:
        recs.append(
            (
                "essential",
                {"step": "step_date", "columns": analysis["date_cols"], "params": {}},
                "Extract date components (year, month, day, day-of-week) from date columns",
            )
        )

    # 8. Normalization for SVM/KNN/MLP or wide-range columns
    needs_normalize = group in ("svm", "distance", "neural")
    if not needs_normalize and analysis["wide_range_cols"]:
        needs_normalize = True
    if needs_normalize and analysis["numeric_predictors"]:
        recs.append(
            (
                "recommended",
                {"step": "step_normalize", "columns": analysis["numeric_predictors"], "params": {}},
                "Scale features to zero mean and unit variance for distance/kernel-based models or wide-range data",
            )
        )

    # 9-10. Skewness transformations
    if analysis["high_skew_cols"]:
        pos_skew = [
            c for c in analysis["high_skew_cols"] if col_stats.get(c, {}).get("min", 0) >= 0
        ]
        neg_skew = [c for c in analysis["high_skew_cols"] if col_stats.get(c, {}).get("min", 0) < 0]
        if pos_skew:
            recs.append(
                (
                    "recommended",
                    {"step": "step_log", "columns": pos_skew, "params": {}},
                    f"Log-transform highly skewed non-negative columns: {pos_skew}",
                )
            )
        if neg_skew:
            recs.append(
                (
                    "recommended",
                    {"step": "step_yeojohnson", "columns": neg_skew, "params": {}},
                    f"Yeo-Johnson transform for skewed columns with negative values: {neg_skew}",
                )
            )

    # 11. Many predictors -> filtering
    if analysis["many_predictors"]:
        recs.append(
            (
                "recommended",
                {"step": "step_nzv", "columns": analysis["numeric_predictors"], "params": {}},
                "Remove near-zero-variance features to reduce noise",
            )
        )
        recs.append(
            (
                "recommended",
                # Recipe.step_corr is the unsupervised filter (no outcome).
                # step_select_corr(outcome) is the supervised filter.
                {
                    "step": "step_corr",
                    "columns": analysis["numeric_predictors"],
                    "params": {"threshold": 0.9},
                },
                "Remove highly correlated features (|r| > 0.9) to reduce multicollinearity",
            )
        )

    # 12. Seasonality hint
    if analysis["seasonality_hint"] and analysis["date_cols"]:
        recs.append(
            (
                "recommended",
                {"step": "step_fourier", "columns": analysis["date_cols"], "params": {}},
                f"Add Fourier terms to capture seasonality (detected frequency: {analysis['seasonality_hint']})",
            )
        )

    # 13. Inference + multicollinearity
    if intent == "inference" and len(analysis["numeric_predictors"]) > 2:
        recs.append(
            (
                "optional",
                {"step": "step_vif", "columns": analysis["numeric_predictors"], "params": {}},
                "Check and remove collinear predictors for cleaner inference (VIF-based)",
            )
        )

    # 14. Inference + many predictors
    if intent == "inference" and len(analysis["numeric_predictors"]) > 5:
        recs.append(
            (
                "optional",
                {
                    "step": "step_pvalue",
                    "columns": analysis["numeric_predictors"],
                    "params": {"threshold": 0.05},
                },
                "Keep only statistically significant predictors (p < 0.05)",
            )
        )

    # 15. Feature engineering intent
    if intent == "feature_engineering":
        all_preds = analysis["numeric_predictors"] + analysis["categorical_predictors"]
        if all_preds:
            recs.append(
                (
                    "optional",
                    {"step": "step_boruta", "columns": all_preds, "params": {}},
                    "Boruta all-relevant feature selection for discovering important predictors",
                )
            )

    # 16. Inference + few predictors -> polynomials
    n_preds = len(analysis["numeric_predictors"]) + len(analysis["categorical_predictors"])
    if intent == "inference" and 0 < n_preds <= 5 and analysis["numeric_predictors"]:
        recs.append(
            (
                "optional",
                {
                    "step": "step_poly",
                    "columns": analysis["numeric_predictors"],
                    "params": {"degree": 2},
                },
                "Add polynomial terms to capture non-linear relationships with few predictors",
            )
        )

    return recs


# Back-compat private aliases for in-tree callers
_MODEL_GROUPS = MODEL_GROUPS
_VALID_INTENTS = VALID_INTENTS
_get_model_group = get_model_group
_analyze_columns = analyze_columns
_build_recommendations = build_recommendations
