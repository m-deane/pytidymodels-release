"""STL + XGBoost hybrid model specification."""

from typing import Optional
from py_parsnip.model_spec import ModelSpec


def stl_boost(
    season_period: int = 12,
    trend_deg: int = 1,
    seasonal_deg: int = 1,
    # NOTE (overfit-safe defaults, hybrid_ts_boost family): ``robust`` and the stage-2
    # XGBoost knobs below default to ``None`` = the auto sentinel, filled at FIT TIME by the
    # central resolver with conservative frequency/length-aware values; explicit user values
    # are OVERRIDES returned verbatim. Robust STL down-weights outliers so the decomposition
    # does not bend trend/seasonal to fit anomalies (which would otherwise push outlier
    # energy into the remainder XGBoost then memorises) — resolved ON for short/volatile
    # series. ``stop_iter`` (early stopping) is auto-resolved ON.
    robust: Optional[bool] = None,
    trees: Optional[int] = None,
    tree_depth: Optional[int] = None,
    learn_rate: Optional[float] = None,
    min_n: Optional[int] = None,
    loss_reduction: Optional[float] = None,
    sample_size: Optional[float] = None,
    mtry: Optional[float] = None,
    stop_iter: Optional[int] = None,
    engine: str = "hybrid_stl_xgboost",
) -> ModelSpec:
    """
    Create an STL + XGBoost hybrid model specification.

    Decomposes the time series using STL, then fits XGBoost on the remainder.

    Parameters
    ----------
    season_period : int, default=12
        Period of the seasonal component (must be >= 2).
    trend_deg : int, default=1
        Degree of the locally-fitted trend polynomial (0 or 1).
    seasonal_deg : int, default=1
        Degree of the locally-fitted seasonal polynomial (0 or 1).
    robust : bool or None, default=None
        Use robust STL fitting (down-weights outliers). None = auto-resolved at fit time.
    trees : int or None, default=None
        Number of boosting rounds. None = auto-resolved at fit time.
    tree_depth : int or None, default=None
        Maximum tree depth. None = auto-resolved at fit time.
    learn_rate : float or None, default=None
        Learning rate (shrinkage). None = auto-resolved at fit time.
    min_n : int or None, default=None
        Minimum number of observations in a leaf (min_child_weight). None = auto-resolved.
    loss_reduction : float or None, default=None
        Minimum loss reduction to make a split (gamma). None = auto-resolved at fit time.
    sample_size : float or None, default=None
        Subsample ratio of the training data per tree. None = auto-resolved at fit time.
    mtry : float or None, default=None
        Column subsample ratio per tree (colsample_bytree). None = auto-resolved.
    stop_iter : int or None, default=None
        Early stopping rounds; None = auto-resolved ON at fit time.
    engine : str, default="hybrid_stl_xgboost"
        Engine to use for fitting.

    Returns
    -------
    ModelSpec
        A model specification for STL + XGBoost hybrid.
    """
    if season_period < 2:
        raise ValueError("season_period must be >= 2")
    if trend_deg not in (0, 1):
        raise ValueError("trend_deg must be 0 or 1")
    if seasonal_deg not in (0, 1):
        raise ValueError("seasonal_deg must be 0 or 1")

    args = {
        "season_period": season_period,
        "trend_deg": trend_deg,
        "seasonal_deg": seasonal_deg,
        "robust": robust,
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
        model_type="stl_boost",
        engine=engine,
        mode="regression",
        args=args,
    )
