"""
Linear Regression + Gradient Boosting hybrid model specification

This is a hybrid model that combines:
1. Linear Regression: Captures linear relationships (OLS, Ridge, Lasso, ElasticNet)
2. Gradient Boosting: Captures non-linear patterns in the residuals

Strategy:
- Fit linear regression model to capture linear patterns
- Fit gradient boosting on linear regression residuals to capture non-linear patterns
- Final prediction = linear prediction + boosting prediction

Linear regression parameters:
- penalty: Regularization strength (None = OLS, >0 = regularized)
- mixture: L1/L2 mix (0 = Ridge, 1 = Lasso, between = ElasticNet)
- intercept: Whether to fit an intercept term

Gradient boosting parameters:
- trees: Number of boosting iterations (n_estimators)
- tree_depth: Maximum tree depth (max_depth)
- learn_rate: Learning rate (eta/learning_rate)
- min_n: Minimum samples in leaf (min_child_weight/min_data_in_leaf)
- loss_reduction: Minimum loss reduction (gamma/min_split_gain)
- sample_size: Subsample ratio (subsample)
- mtry: Feature sampling ratio (colsample_bytree/rsm)
- stop_iter: Early stopping rounds
"""

from typing import Optional
from py_parsnip.model_spec import ModelSpec


def lm_boost(
    # Linear regression parameters
    penalty: Optional[float] = None,
    mixture: Optional[float] = None,
    intercept: bool = True,
    # Gradient boosting parameters
    # NOTE (overfit-safe defaults, hybrid_ts_boost family): the stage-2 booster knobs below
    # default to ``None`` = the auto sentinel, filled at FIT TIME by the central resolver
    # with conservative frequency/length-aware values; explicit user values are OVERRIDES
    # returned verbatim. ``stop_iter`` (early stopping) is also auto-resolved ON so the
    # booster cannot train past validation improvement — the safe recipe pairs a low
    # learn_rate + more trees + early stopping. ``penalty``/``mixture`` (the base-LM ridge
    # regularisation, already None-sentinel) are likewise resolved so an unregularised OLS
    # base does not hand volatile residuals to the booster on short/wide series.
    trees: Optional[int] = None,
    tree_depth: Optional[int] = None,
    learn_rate: Optional[float] = None,
    min_n: Optional[int] = None,
    loss_reduction: Optional[float] = None,
    sample_size: Optional[float] = None,
    mtry: Optional[float] = None,
    stop_iter: Optional[int] = None,
    engine: str = "hybrid_lm_xgboost",
) -> ModelSpec:
    """
    Create a Linear Regression + Gradient Boosting hybrid model specification.

    This hybrid model combines the strengths of both methods:
    - Linear regression captures linear relationships
    - Gradient boosting captures non-linear patterns in the residuals

    The model works in two stages:
    1. Fit linear regression to the data
    2. Fit gradient boosting on the linear regression residuals
    3. Final prediction = linear pred + boosting pred

    The linear model type is determined by penalty and mixture:
    - No penalty (default): OLS (LinearRegression)
    - penalty > 0, mixture = 0: Ridge (pure L2)
    - penalty > 0, mixture = 1: Lasso (pure L1)
    - penalty > 0, 0 < mixture < 1: ElasticNet (L1 + L2 mix)

    Args:
        penalty: Regularization penalty (None or 0 = no penalty)
        mixture: Mix between L1 and L2 penalty (0 to 1)
            - 0 = pure L2 (Ridge)
            - 1 = pure L1 (Lasso)
            - 0.5 = equal mix (ElasticNet)
        intercept: Whether to fit an intercept term (default True)
        trees: Number of boosting trees (default None = auto-resolved at fit time)
        tree_depth: Maximum tree depth (default None = auto-resolved at fit time)
        learn_rate: Boosting learning rate (default None = auto-resolved at fit time)
        min_n: Minimum samples in leaf (default None = auto-resolved at fit time)
        loss_reduction: Minimum loss reduction for split (default None = auto-resolved)
        sample_size: Row subsample ratio (default None = auto-resolved at fit time)
        mtry: Feature subsample ratio (default None = auto-resolved at fit time)
        stop_iter: Early stopping rounds (default None = auto-resolved ON at fit time)
        engine: Computational engine (default "hybrid_lm_xgboost")
            - "hybrid_lm_xgboost": XGBoost gradient boosting
            - "hybrid_lm_lightgbm": LightGBM gradient boosting
            - "hybrid_lm_catboost": CatBoost gradient boosting

    Returns:
        ModelSpec for Linear Regression + Gradient Boosting hybrid

    Examples:
        >>> # OLS + XGBoost (default)
        >>> spec = lm_boost(trees=100, tree_depth=3)

        >>> # Ridge + XGBoost
        >>> spec = lm_boost(penalty=1.0, mixture=0.0, trees=200)

        >>> # Lasso + LightGBM
        >>> spec = lm_boost(
        ...     penalty=0.1, mixture=1.0,
        ...     trees=150, learn_rate=0.05,
        ...     engine="hybrid_lm_lightgbm"
        ... )

        >>> # ElasticNet + CatBoost with early stopping
        >>> spec = lm_boost(
        ...     penalty=0.5, mixture=0.5,
        ...     trees=500, stop_iter=50,
        ...     engine="hybrid_lm_catboost"
        ... )

    Note:
        The hybrid approach is particularly effective when:
        - Data has both linear and non-linear patterns
        - Linear regression alone leaves structured residuals
        - You want interpretable linear coefficients plus non-linear correction
    """
    args = {
        # Linear regression parameters
        "penalty": penalty,
        "mixture": mixture,
        "intercept": intercept,
        # Gradient boosting parameters
        "trees": trees,
        "tree_depth": tree_depth,
        "learn_rate": learn_rate,
        "min_n": min_n,
        "loss_reduction": loss_reduction,
        "sample_size": sample_size,
        "mtry": mtry,
        "stop_iter": stop_iter,
    }

    return ModelSpec(
        model_type="lm_boost",
        engine=engine,
        mode="regression",
        args=args,
    )
