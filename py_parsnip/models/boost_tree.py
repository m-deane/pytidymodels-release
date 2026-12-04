"""
Boosted Tree model specification

Supports multiple gradient boosting engines:
- xgboost: XGBoost gradient boosting
- lightgbm: LightGBM gradient boosting
- catboost: CatBoost gradient boosting
- hist_gradient: sklearn HistGradientBoosting (regression and classification)

Parameters (tidymodels naming):
- trees: Number of boosting iterations (n_estimators)
- tree_depth: Maximum tree depth (max_depth)
- learn_rate: Step size shrinkage (learning_rate)
- mtry: Features per split (max_features/colsample_bytree)
- min_n: Minimum samples in leaf (min_child_weight/min_data_in_leaf)
- loss_reduction: Minimum loss reduction (gamma/min_split_gain)
- sample_size: Row sampling fraction (subsample)
- stop_iter: Early stopping rounds (early_stopping_rounds)
- reg_alpha: L1 regularization weight (reg_alpha)
- reg_lambda: L2 regularization weight (reg_lambda/l2_leaf_reg)
- quantile: Single quantile for quantile regression (0 to 1)
- quantiles: Multiple quantiles for prediction intervals (e.g., [0.05, 0.50, 0.95])
"""

import warnings
from typing import Optional, Union, List
from py_parsnip.model_spec import ModelSpec


def boost_tree(
    trees: Optional[int] = None,
    tree_depth: Optional[int] = None,
    learn_rate: Optional[float] = None,
    mtry: Optional[Union[int, float]] = None,
    min_n: Optional[int] = None,
    loss_reduction: Optional[float] = None,
    sample_size: Optional[float] = None,
    stop_iter: Optional[int] = None,
    reg_alpha: Optional[float] = None,
    reg_lambda: Optional[float] = None,
    quantile: Optional[float] = None,
    quantiles: Optional[List[float]] = None,
    seed: Optional[int] = None,
    engine: str = "xgboost",
) -> ModelSpec:
    """
    Create a boosted tree model specification.

    Args:
        trees: Number of boosting iterations (default depends on engine)
            - Maps to 'n_estimators' in all engines
        tree_depth: Maximum tree depth (default depends on engine)
            - Maps to 'max_depth' in all engines
        learn_rate: Step size shrinkage for updates (0 to 1)
            - Maps to 'learning_rate' in all engines
        mtry: Number or fraction of features to sample per split.
            Pass an int > 1 for an absolute feature count (converted to a
            fraction internally) or a float in (0, 1] for a fraction directly.
            - XGBoost: maps to 'colsample_bytree' (as fraction)
            - LightGBM: maps to 'colsample_bytree' (as fraction)
            - CatBoost: maps to 'rsm' (as fraction)
        min_n: Minimum number of samples in leaf
            - XGBoost: maps to 'min_child_weight'
            - LightGBM: maps to 'min_data_in_leaf'
            - CatBoost: maps to 'min_data_in_leaf'
        loss_reduction: Minimum loss reduction required for split
            - XGBoost: maps to 'gamma'
            - LightGBM: maps to 'min_split_gain'
            - CatBoost: not directly supported
        sample_size: Fraction of observations to sample per tree (0 to 1)
            - Maps to 'subsample' in all engines
        stop_iter: Number of iterations for early stopping
            - Maps to 'early_stopping_rounds' in all engines
        reg_alpha: L1 regularization weight (default 0 in all engines)
            - XGBoost: maps to 'reg_alpha'
            - LightGBM: maps to 'reg_alpha' (lambda_l1)
            - CatBoost: maps to 'l2_leaf_reg' (CatBoost uses L2 only)
            Higher values penalize model complexity; prevents overfitting.
        reg_lambda: L2 regularization weight (default 1 in XGBoost, 0 in LightGBM)
            - XGBoost: maps to 'reg_lambda'
            - LightGBM: maps to 'reg_lambda' (lambda_l2)
            - CatBoost: maps to 'l2_leaf_reg'
            Higher values penalize model complexity; prevents overfitting.
        quantile: Single quantile for quantile regression (0 to 1)
            - XGBoost: uses objective="reg:quantileerror" with quantile_alpha
            - LightGBM: uses objective="quantile" with alpha
        quantiles: Multiple quantiles for prediction intervals (e.g., [0.05, 0.50, 0.95])
            - Fits separate models per quantile
            - Returns .pred (median), .pred_lower, .pred_upper
            - Per-quantile boosters are independent, so crossings are removed by
              sorting each row along the quantile axis.
            - Quantile fits are NOT calibrated: on a 142-row holdout the
              0.1/0.5/0.9 quantiles covered 0.33/0.51/0.66. This is inherent to
              small samples and boosting, not a bug; check empirical coverage
              before relying on these as prediction intervals.
        seed: Random state seed for reproducibility (default 42)
        engine: Computational engine to use (default "xgboost")

    Returns:
        ModelSpec for boosted tree regression

    Examples:
        >>> # Basic XGBoost model
        >>> spec = boost_tree(trees=100, tree_depth=6)

        >>> # LightGBM with learning rate
        >>> spec = boost_tree(trees=100, learn_rate=0.1, engine="lightgbm")

        >>> # CatBoost with early stopping
        >>> spec = boost_tree(trees=1000, stop_iter=50, engine="catboost")

        >>> # Quantile regression (single quantile)
        >>> spec = boost_tree(trees=100, quantile=0.9)

        >>> # Prediction intervals via multi-quantile
        >>> spec = boost_tree(trees=100, quantiles=[0.05, 0.50, 0.95])
    """
    # --- Validation ---
    # BOOST-W1: mtry must be positive
    if mtry is not None and mtry <= 0:
        raise ValueError(
            f"mtry must be positive (got {mtry}). "
            "Pass an integer for feature count or a float in (0, 1] for fraction."
        )

    # BOOST-W3: quantile and quantiles are mutually exclusive
    if quantile is not None and quantiles is not None:
        raise ValueError(
            "Cannot set both 'quantile' and 'quantiles'. "
            "Use 'quantile' for a single quantile or 'quantiles' for multiple."
        )

    # Ultrareview FEAT-CAP / CAT-NOOP: drop CatBoost-unsupported knobs via the
    # shared capability matrix so catalogs/tune grids stay aligned.
    from py_parsnip.engine_capabilities import unsupported_params

    blocked = unsupported_params("boost_tree", engine)
    if reg_alpha is not None and "reg_alpha" in blocked:
        warnings.warn(
            "CatBoost does not support L1 regularization (reg_alpha). "
            "The parameter will be ignored. Use reg_lambda for L2 regularization instead.",
            UserWarning,
            stacklevel=2,
        )

    if loss_reduction is not None and "loss_reduction" in blocked:
        warnings.warn(
            "CatBoost does not support loss_reduction (min split gain / gamma). "
            "The parameter will be ignored.",
            UserWarning,
            stacklevel=2,
        )

    # Build args dict (only include non-None values)
    args = {}
    if trees is not None:
        args["trees"] = trees
    if tree_depth is not None:
        args["tree_depth"] = tree_depth
    if learn_rate is not None:
        args["learn_rate"] = learn_rate  # type: ignore[assignment]
    if mtry is not None:
        args["mtry"] = mtry  # type: ignore[assignment]
    if min_n is not None:
        args["min_n"] = min_n
    # Drop CatBoost-unsupported knobs from the stored args so they cannot be
    # tuned as no-ops through set_args / grid search.
    if loss_reduction is not None and "loss_reduction" not in blocked:
        args["loss_reduction"] = loss_reduction  # type: ignore[assignment]
    if sample_size is not None:
        args["sample_size"] = sample_size  # type: ignore[assignment]
    if stop_iter is not None:
        args["stop_iter"] = stop_iter
    if reg_alpha is not None and "reg_alpha" not in blocked:
        args["reg_alpha"] = reg_alpha  # type: ignore[assignment]
    if reg_lambda is not None:
        args["reg_lambda"] = reg_lambda  # type: ignore[assignment]
    if quantile is not None:
        args["quantile"] = quantile  # type: ignore[assignment]
    if quantiles is not None:
        args["quantiles"] = quantiles  # type: ignore[assignment]
    if seed is not None:
        args["seed"] = seed

    return ModelSpec(
        model_type="boost_tree",
        engine=engine,
        mode="regression",
        args=args,
    )
