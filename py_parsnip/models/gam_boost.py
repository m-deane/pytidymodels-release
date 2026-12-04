"""GAM + XGBoost hybrid model specification."""

from typing import Optional
from py_parsnip.model_spec import ModelSpec


def gam_boost(
    # NOTE (overfit-safe defaults, hybrid_ts_boost family): ``n_splines`` (the GAM base-model
    # flexibility knob), ``select_features`` (GAM gridsearch lambda selection) and the stage-2
    # XGBoost knobs default to ``None`` = the auto sentinel, filled at FIT TIME by the central
    # resolver with conservative frequency/length-aware values; explicit user values are
    # OVERRIDES returned verbatim. 25 basis functions per term on a short series is a
    # near-interpolating smoother that leaves over-fit residuals, so n_splines is scaled to
    # length (kept >=4 to retain genuine non-linearity); ``select_features`` (gridsearch) is
    # resolved ON for short/low-frequency buckets. ``learn_rate`` was an aggressive 0.3 and is
    # now auto-resolved to a lower, length-scaled rate. ``stop_iter`` is auto-resolved ON.
    select_features: Optional[bool] = None,
    n_splines: Optional[int] = None,
    trees: Optional[int] = None,
    tree_depth: Optional[int] = None,
    learn_rate: Optional[float] = None,
    min_n: Optional[int] = None,
    loss_reduction: Optional[float] = None,
    sample_size: Optional[float] = None,
    mtry: Optional[float] = None,
    stop_iter: Optional[int] = None,
    engine: str = "hybrid_gam_xgboost",
) -> ModelSpec:
    """
    Create a GAM + XGBoost hybrid model specification.

    Fits a GAM model first, then boosts the residuals with XGBoost.

    Fitting requires the optional ``gam`` extra
    (``pip install "py-tidymodels[gam]"``). Importing this function and
    constructing the spec does not. Fitting without pygam raises ImportError.

    Parameters
    ----------
    select_features : bool or None, default=None
        Whether to use feature selection (gridsearch lambda) in GAM. None = auto-resolved
        at fit time (ON for short/low-frequency buckets).
    n_splines : int or None, default=None
        Number of splines per feature in GAM. None = auto-resolved at fit time (scaled to
        length, kept >=4).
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
    engine : str, default="hybrid_gam_xgboost"
        Engine to use for fitting.

    Returns
    -------
    ModelSpec
        A model specification for GAM + XGBoost hybrid.
    """
    args = {
        "select_features": select_features,
        "n_splines": n_splines,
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
        model_type="gam_boost",
        engine=engine,
        mode="regression",
        args=args,
    )
