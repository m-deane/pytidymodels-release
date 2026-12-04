"""ETS + XGBoost hybrid model specification."""

from typing import Optional
from py_parsnip.model_spec import ModelSpec


def ets_boost(
    error: str = "add",
    # NOTE (overfit-safe defaults, hybrid_ts_boost family): ``trend`` and ``seasonal`` (the
    # ETS base-model components) plus the stage-2 XGBoost knobs default to ``None`` = the
    # auto sentinel, filled at FIT TIME by the central resolver with conservative
    # frequency/length-aware values; explicit user values are OVERRIDES returned verbatim.
    # An ETS seasonal/trend component needs multiple complete cycles to estimate, so forcing
    # it on a short series over-parameterises the base model and corrupts the residual
    # stream — the resolver returns None (no component) on short series and "additive" only
    # when enough cycles exist. ``learn_rate`` was an aggressive 0.3 before; it is now
    # auto-resolved to a lower, length-scaled rate. ``trend``/``seasonal`` are always
    # None / "additive" / "multiplicative" — never the forbidden string "none".
    trend: Optional[str] = None,
    seasonal: Optional[str] = None,
    seasonal_period: Optional[int] = None,
    trees: Optional[int] = None,
    tree_depth: Optional[int] = None,
    learn_rate: Optional[float] = None,
    min_n: Optional[int] = None,
    loss_reduction: Optional[float] = None,
    sample_size: Optional[float] = None,
    mtry: Optional[float] = None,
    stop_iter: Optional[int] = None,
    engine: str = "hybrid_ets_xgboost",
) -> ModelSpec:
    """
    Create an ETS + XGBoost hybrid model specification.

    Fits an ETS model first, then boosts the residuals with XGBoost.

    Parameters
    ----------
    error : str, default="add"
        Error type ("add" or "mul").
    trend : str or None, default=None
        Trend type ("additive"/"add", "multiplicative"/"mul", or None). None = auto-resolved
        at fit time (no trend on very short series, additive once enough obs support one).
    seasonal : str or None, default=None
        Seasonal type ("additive"/"add", "multiplicative"/"mul", or None). None = auto-resolved
        at fit time (no seasonal on short series, additive only when enough cycles exist).
    seasonal_period : int, optional
        Period of the seasonal component.
    trees : int or None, default=None
        Number of boosting rounds. None = auto-resolved at fit time.
    tree_depth : int or None, default=None
        Maximum tree depth. None = auto-resolved at fit time.
    learn_rate : float or None, default=None
        Learning rate (shrinkage). None = auto-resolved at fit time (was an aggressive 0.3).
    min_n : int or None, default=None
        Minimum samples in leaf (min_child_weight). None = auto-resolved at fit time.
    loss_reduction : float or None, default=None
        Minimum loss reduction to make a split (gamma). None = auto-resolved at fit time.
    sample_size : float or None, default=None
        Subsample ratio per tree. None = auto-resolved at fit time.
    mtry : float or None, default=None
        Column subsample ratio per tree. None = auto-resolved at fit time.
    stop_iter : int or None, default=None
        Early stopping rounds; None = auto-resolved ON at fit time.
    engine : str, default="hybrid_ets_xgboost"
        Engine to use for fitting.

    Returns
    -------
    ModelSpec
        A model specification for ETS + XGBoost hybrid.
    """
    args = {
        "error": error,
        "trend": trend,
        "seasonal": seasonal,
        "seasonal_period": seasonal_period,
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
        model_type="ets_boost",
        engine=engine,
        mode="regression",
        args=args,
    )
