"""Score a horizon by calling the stored model's ``forecast``.

``make_forecast_score_fn`` returns a path-aware callable::

    score_fn(path_frame) -> tuple[float, float]

``path_frame`` has one row per horizon step. The callable writes that
candidate onto ``new_data`` and calls ``forecast`` once for the whole
horizon, not once per step. It does not call ``fit``, ``last_fit``,
``refit``, or ``update``, and it does not replace the stored fit.

``WorkflowFit.forecast`` is called as
``forecast(horizon=len(frame), new_data=frame, conf_level=conf_level)``.
A ``ForecastTable`` (or any object whose ``forecast`` takes ``conf_interval``
and not ``conf_level``) is called as
``forecast(new_data=frame, conf_interval=conf_level)``. ``.value`` on a
table is the point column and is renamed to ``.pred`` before
:func:`py_optimize.predict.prediction_path` so the point path can be
reduced. Interval columns already present are kept. None are invented.

When ``conf_level`` is omitted and the engine returns no interval columns,
the point path is scored. When ``conf_level`` is set and no interval
columns come back, ``ValueError`` is raised.

The returned :class:`py_optimize.predict.PathScore` unpacks to
``(score, reported_prediction)``. Both values are the point path reduced
by :func:`py_optimize.predict.score_horizon` (default ``reduce="sum"``).
``PathScore.frame`` is that path. Minimize, target, quantile, and CVaR
wrapping stay with the caller, which reads ``frame``.

W2-A imports this function when ``scorer="forecast"``. The dispatcher calls
``make_forecast_score_fn(fit, new_data, reduce=reduce)`` and may also pass
``conf_level``. This module is not exported from ``py_optimize.__all__``.
"""

from __future__ import annotations

import inspect
from typing import Any, Callable, Optional, Tuple

import pandas as pd  # type: ignore[import-untyped]

from py_optimize.predict import (
    _INTERVAL_COLUMNS,
    PathScore,
    prediction_path,
    score_horizon,
)


def make_forecast_score_fn(
    fit: Any,
    new_data: pd.DataFrame,
    reduce: str = "sum",
    conf_level: Optional[float] = None,
) -> Callable[[pd.DataFrame], Tuple[float, float]]:
    """Score a horizon with one ``forecast`` call per candidate path.

    ``reduce`` is ``"sum"``, ``"mean"``, or ``"last"``. ``conf_level`` is
    forwarded to the engine. ``None`` leaves a point-only engine on the
    point path.
    """
    if not isinstance(new_data, pd.DataFrame):
        raise TypeError("new_data must be a DataFrame with one row per horizon step")
    if len(new_data) < 1:
        raise ValueError("new_data must contain at least one horizon step")
    template = new_data.reset_index(drop=True)

    def score_fn(path_frame: pd.DataFrame) -> Tuple[float, float]:
        frame = _overlay_path(template, path_frame)
        raw = _call_forecast(fit, frame, conf_level)
        scored = _scored_frame(raw)
        if conf_level is not None and not _has_interval_columns(scored):
            raise ValueError(
                "conf_level is set but forecast() did not supply interval columns "
                "(.pred_lower, .pred_upper, .conf_lo, or .conf_hi). "
                "py_optimize does not invent bounds."
            )
        reduced = float(score_horizon(scored, reduce=reduce))
        return PathScore(reduced, scored)

    return score_fn


def _overlay_path(template: pd.DataFrame, path_frame: pd.DataFrame) -> pd.DataFrame:
    """Copy ``path_frame`` onto the future exogenous rows, one step at a time."""
    if not isinstance(path_frame, pd.DataFrame):
        raise TypeError("path_frame must be a DataFrame with one row per horizon step")
    path = path_frame.reset_index(drop=True)
    horizon = len(template)
    if len(path) != horizon:
        raise ValueError(
            f"path_frame has {len(path)} rows but new_data has {horizon} horizon steps"
        )
    frame = template.copy()
    for column in path.columns:
        frame[column] = path[column].to_numpy()
    return frame


def _call_forecast(fit: Any, frame: pd.DataFrame, conf_level: Optional[float]) -> Any:
    """One forecast for the whole frame. Tables use ``conf_interval``."""
    forecast = getattr(fit, "forecast", None)
    if not callable(forecast):
        raise ValueError(
            "scorer='forecast' needs fit.forecast(...) or a ForecastTable.forecast(...). "
            "This fit has neither."
        )
    if _is_forecast_table(forecast):
        if conf_level is None:
            return forecast(new_data=frame)
        return forecast(new_data=frame, conf_interval=conf_level)
    return forecast(horizon=len(frame), new_data=frame, conf_level=conf_level)


def _is_forecast_table(forecast: Callable[..., Any]) -> bool:
    """True for ``ForecastTable.forecast``, which has no ``conf_level`` parameter.

    ``WorkflowFit.forecast`` accepts both ``conf_level`` and ``conf_interval``.
    That method keeps the ``horizon=`` / ``conf_level=`` call.
    """
    try:
        parameters = inspect.signature(forecast).parameters
    except (TypeError, ValueError):
        return False
    return "conf_interval" in parameters and "conf_level" not in parameters


def _scored_frame(result: Any) -> pd.DataFrame:
    """Point path plus interval columns the engine actually returned."""
    if not isinstance(result, pd.DataFrame):
        raise TypeError("forecast() must return a DataFrame")
    frame = result
    if ".pred" not in frame.columns and ".value" in frame.columns:
        frame = frame.rename(columns={".value": ".pred"})
    return prediction_path(frame)


def _has_interval_columns(frame: pd.DataFrame) -> bool:
    return any(name in frame.columns for name in _INTERVAL_COLUMNS)
