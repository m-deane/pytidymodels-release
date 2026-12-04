"""
Time-series utilities for py_sensitivity.

Centralizes detection of time-series fits and required history-buffer math.
This is the canonical implementation; the legacy helper at
``react-dashboard/backend/api/routes/whatif.py:_is_time_series_model`` will be
folded into this module in a later phase.
"""

from typing import Any, Optional

from py_recipes.history_registry import history_need

# Known time-series model_type values. Mirrors the list maintained in the
# react-dashboard whatif route (whatif.py:521-528). Kept here so backend and
# library share one definition.
TIME_SERIES_MODEL_TYPES = frozenset(
    {
        "arima_reg",
        "prophet_reg",
        "exp_smoothing",
        "arima_boost",
        "prophet_boost",
        "lm_boost",
        "stl_boost",
        "ets_boost",
        "gam_boost",
        "hybrid_model",
        "tbats_reg",
        "theta_reg",
        "croston_reg",
        "stl_reg",
        "neural_prophet_reg",
        "varmax_reg",
        "seasonal_reg",
        "sarimax_reg",
        "naive_reg",
        "recursive_reg",
        "window_reg",
        "adam_reg",
        "arfima_reg",
        "auto_ces",
        "auto_theta",
        "chronos_reg",
        "dynamic_factor_reg",
        "dynamic_reg",
        "garch_multivariate_reg",
        "garch_reg",
        "markov_switch_reg",
        "neural_forecast_reg",
        "nnetar_reg",
        "stoch_vol_reg",
        "temporal_hierarchy",
        "unobs_comp_reg",
        "vecm_reg",
    }
)

# Model types whose engine has a ``fit_raw`` path but which are not time-series
# models: ``survival_reg`` (lifelines) fits on a time-to-event frame. They are
# checked before the ``fit_raw`` test so they are never treated as TS fits.
NON_TS_RAW_MODEL_TYPES = frozenset({"survival_reg"})


def is_time_series_fit(fit: Any) -> bool:
    """
    Return True if ``fit`` represents a time-series model fit.

    Detection precedence:
    0. The spec.model_type is in :data:`NON_TS_RAW_MODEL_TYPES` (raw-path
       but not time series, e.g. ``survival_reg``): returns False.
    1. The engine class exposes ``fit_raw`` (canonical raw-path indicator).
    2. The spec.model_type matches a known TS type from
       :data:`TIME_SERIES_MODEL_TYPES`.

    Accepts ``ModelFit``, ``WorkflowFit``, or any object that exposes a
    ``.spec`` attribute. Returns False for unknown inputs.
    """
    if fit is None:
        return False

    # WorkflowFit -> unwrap to underlying ModelFit
    model_fit = getattr(fit, "fit", fit)

    spec = getattr(model_fit, "spec", None)
    if getattr(spec, "model_type", "") in NON_TS_RAW_MODEL_TYPES:
        return False

    # Try to pull engine and check fit_raw
    engine = _get_engine(model_fit)
    if engine is not None and hasattr(engine, "fit_raw"):
        return True

    # Fall back to model_type check
    spec = getattr(model_fit, "spec", None)
    if spec is not None:
        model_type = getattr(spec, "model_type", "")
        if model_type in TIME_SERIES_MODEL_TYPES:
            return True

    return False


def is_raw_path_fit(fit: Any) -> bool:
    """
    Return True if ``fit`` predicts through the raw ``fit_raw``/``predict_raw``
    path, whether or not the model is a time-series model.

    This is the predicate for "the baked model matrix cannot be scored"
    (default ``perturb='raw'``, no fall back to baked, no 2-D grids). It is
    True for every time-series fit and also for non-TS raw-path engines such
    as ``survival_reg``, which :func:`is_time_series_fit` reports as False.
    """
    if fit is None:
        return False
    if is_time_series_fit(fit):
        return True
    model_fit = getattr(fit, "fit", fit)
    spec = getattr(model_fit, "spec", None)
    if getattr(spec, "model_type", "") in NON_TS_RAW_MODEL_TYPES:
        return True
    engine = _get_engine(model_fit)
    return engine is not None and hasattr(engine, "fit_raw")


def _get_engine(model_fit: Any) -> Optional[Any]:
    """
    Best-effort engine lookup for a ModelFit-like object.

    The engine is not stored directly on ModelFit; it lives in the engine
    registry keyed on (model_type, engine). Returns None if lookup fails.
    """
    spec = getattr(model_fit, "spec", None)
    if spec is None:
        return None
    try:
        from py_parsnip.engine_registry import get_engine

        return get_engine(spec.model_type, spec.engine)
    except Exception:
        return None


def required_history_buffer(prepared_steps: list) -> int:
    """
    Compute the minimum number of history rows required to bake a prepared
    recipe correctly under raw-input perturbation.

    Consults :mod:`py_recipes.history_registry`, the single list of
    history-dependent steps shared with ``py_workflows.history_bake`` and
    the preprocess bridge (lag, lead, rolling, ewm, expanding, diff,
    pct_change, stationary, cumcount_sign, hampel, impute_locf, ...). Returns
    0 if no history-dependent steps are present.

    Unknown step classes are ignored. This is intentional: forward-compatible
    with new recipe steps that do not require history.
    """
    return history_need(prepared_steps).rows


def has_unbounded_history(prepared_steps: list) -> bool:
    """True when a step's value depends on every earlier row (run lengths,
    expanding statistics, unlimited forward fill), so a ``tail(n)`` slice of
    the history buffer would change the baked values."""
    return history_need(prepared_steps).unbounded
