"""Turn a candidate row into one prediction, and reject outcome-derived levers.

``prediction_path`` and ``score_horizon`` read a multi-row prediction frame.
They never refit the stored model.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# Raw-path forecast specs. Scoring an isolated feature row is not a forecast.
# chronos is not in _TIME_SERIES_MODEL_TYPES. A future Chronos fit is refused
# only when its engine exposes fit_raw, not by membership in this set.
_TIME_SERIES_MODEL_TYPES = frozenset(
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
        "dynamic_reg",
        "garch_reg",
        "markov_switch_reg",
        "unobs_comp_reg",
        "neural_forecast_reg",
        "nnetar_reg",
        "vecm_reg",
        "garch_multivariate_reg",
        "stoch_vol_reg",
        "arfima_reg",
        "dynamic_factor_reg",
        "temporal_hierarchy",
    }
)

_LAG_NAME = re.compile(r"^(?P<root>.+)_lag_?(?P<n>\d+)$")

NO_SIGNS_WARNING = "No expected signs were provided; optimisation used bounds and constraints only."


def baseline_row(baseline: Any) -> Dict[str, Any]:
    """Coerce a one-row frame or a mapping into a plain dict."""
    if isinstance(baseline, pd.DataFrame):
        if len(baseline) != 1:
            raise ValueError(f"baseline DataFrame must have exactly one row, got {len(baseline)}")
        return baseline.iloc[0].to_dict()
    if isinstance(baseline, pd.Series):
        return baseline.to_dict()
    if isinstance(baseline, dict):
        return dict(baseline)
    raise TypeError("baseline must be a dict or a one-row DataFrame")


def is_nested(fit: Any) -> bool:
    """True for a ``NestedWorkflowFit`` (or anything else with ``group_fits``)."""
    group_fits = getattr(fit, "group_fits", None)
    return isinstance(group_fits, dict) and len(group_fits) > 0


def outcome_name(fit: Any) -> Optional[str]:
    """Left-hand side of the formula stored on the fit, when there is one."""
    formula = getattr(fit, "formula", None)
    if not isinstance(formula, str) or "~" not in formula:
        workflow = getattr(fit, "workflow", None)
        preprocessor = getattr(workflow, "preprocessor", None) if workflow is not None else None
        formula = getattr(preprocessor, "formula", None)
    if not isinstance(formula, str) or "~" not in formula:
        return None
    lhs = formula.split("~", 1)[0].strip().strip("`")
    if not lhs or lhs == ".":
        return None
    return lhs.split("+")[0].strip()


def _iter_steps(fit: Any) -> Iterable[Any]:
    pre = getattr(fit, "pre", None)
    if pre is None or isinstance(pre, str):
        return []
    steps: List[Any] = []
    prepared = getattr(pre, "prepared_steps", None)
    if prepared:
        steps.extend(list(prepared))
    recipe = getattr(pre, "recipe", None)
    raw_steps = getattr(recipe, "steps", None) if recipe is not None else None
    if raw_steps:
        steps.extend(list(raw_steps))
    return steps


def _lags_outcome(fit: Any, outcome: str) -> bool:
    for step in _iter_steps(fit):
        if "lag" not in type(step).__name__.lower():
            continue
        columns = getattr(step, "columns", None) or []
        if isinstance(columns, str):
            columns = [columns]
        if isinstance(columns, (list, tuple)) and outcome in columns:
            return True
    return False


def assert_decision_allowed(fit: Any, names: Sequence[str]) -> None:
    """Reject the outcome and lags of the outcome as decision variables."""
    outcome = outcome_name(fit)
    if outcome is None:
        return
    lags_outcome = _lags_outcome(fit, outcome)
    for name in names:
        if name == outcome:
            raise ValueError(f"{name!r} is the outcome and cannot be a decision variable")
        match = _LAG_NAME.match(name)
        if match and match.group("root") == outcome and lags_outcome:
            raise ValueError(
                f"{name!r} is derived from the outcome and cannot be a decision variable"
            )


def assert_not_time_series(fit: Any, *, allow_horizon: bool = False) -> None:
    """Raw-path forecast engines cannot be scored from one feature row.

    ``allow_horizon=True`` does not raise, so a horizon search can keep the
    stored fit. The default (omitted or False) is unchanged.
    """
    if allow_horizon:
        return
    model_fit = getattr(fit, "fit", None)
    if model_fit is None:
        return
    spec = getattr(model_fit, "spec", None)
    model_type = getattr(spec, "model_type", "") if spec is not None else ""
    engine = getattr(model_fit, "engine", None)
    raw_path = engine is not None and not isinstance(engine, str) and hasattr(engine, "fit_raw")
    if raw_path or model_type in _TIME_SERIES_MODEL_TYPES:
        label = model_type or type(engine).__name__
        raise ValueError(
            f"optimize_inputs does not support raw-path time-series model {label!r}. "
            "Those fits forecast a horizon from history; they do not score an isolated "
            "feature row. Use a regression workflow, or forecast() for the horizon."
        )


def prediction_value(result: Any) -> float:
    """Read the point prediction from a one-row ``predict()`` result.

    Raises ``ValueError`` when the result has any other row count, so a
    multi-row frame is never silently reduced to its first row.
    """
    if isinstance(result, (pd.DataFrame, pd.Series)):
        rows = len(result)
    else:
        rows = int(np.asarray(result).size)
    if rows != 1:
        raise ValueError(
            f"predict() must return exactly one row to read a point prediction; got {rows} rows"
        )
    return _first_prediction(result)


def _first_prediction(result: Any) -> float:
    """Read the first row's point prediction (callers fix the row order)."""
    if isinstance(result, pd.DataFrame):
        if ".pred" in result.columns:
            value = result[".pred"].iloc[0]
        else:
            chosen = None
            for column in result.columns:
                text = str(column)
                if not text.startswith(".pred"):
                    continue
                if any(token in text for token in ("lower", "upper", "class")):
                    continue
                chosen = column
                break
            if chosen is None:
                numeric = result.select_dtypes(include="number")
                if numeric.shape[1] == 0:
                    raise ValueError(
                        "predict() returned no point-prediction column "
                        f"(columns: {list(result.columns)})"
                    )
                value = numeric.iloc[0, 0]
            else:
                value = result[chosen].iloc[0]
    elif isinstance(result, pd.Series):
        value = result.iloc[0]
    else:
        value = np.asarray(result).ravel()[0]
    if pd.isna(value):
        raise ValueError("predict() returned a missing value")
    return float(value)


def predict_row(
    fit: Any, row: Dict[str, Any], drop_columns: Optional[Sequence[str]] = None
) -> float:
    """Score one raw row through ``fit.predict()``."""
    payload = dict(row)
    for column in drop_columns or ():
        payload.pop(column, None)
    frame = pd.DataFrame([payload])
    return prediction_value(fit.predict(frame))


def predict_last(fit: Any, frame: pd.DataFrame) -> float:
    """Score a multi-row frame through ``fit.predict()`` and return the LAST row's prediction.

    Recipe lag steps need earlier rows to build a lag, so a horizon step is scored as the
    final row of ``history + horizon rows``. Rows a recipe drops (``step_naomit`` on the
    first lag rows) come off the front, so the last prediction is still the last input row.
    """
    result = fit.predict(frame)
    if isinstance(result, pd.DataFrame):
        if len(result) == 0:
            raise ValueError("predict() returned no rows for the scored frame")
        return _first_prediction(result.iloc[::-1])
    if isinstance(result, pd.Series):
        if len(result) == 0:
            raise ValueError("predict() returned no rows for the scored frame")
        return _first_prediction(result.iloc[::-1])
    values = np.asarray(result).ravel()
    if values.size == 0:
        raise ValueError("predict() returned no rows for the scored frame")
    return _first_prediction(values[::-1])


# Interval names already produced by WorkflowFit.forecast and ForecastTable.
# Quantile names follow ``.pred_quantile_*`` and ``.pred_q<level>``.
_INTERVAL_COLUMNS = (".pred_lower", ".pred_upper", ".conf_lo", ".conf_hi")
_QUANTILE_LEVEL = re.compile(r"^\.pred_q\d")
_HORIZON_REDUCERS = ("sum", "mean", "last")


def _is_quantile_column(name: Any) -> bool:
    text = str(name)
    if text.startswith(".pred_quantile"):
        return True
    return _QUANTILE_LEVEL.match(text) is not None


def _point_column(frame: pd.DataFrame) -> str:
    """Column ``prediction_value`` would read from the first row."""
    if ".pred" in frame.columns:
        return ".pred"
    for column in frame.columns:
        text = str(column)
        if not text.startswith(".pred"):
            continue
        if any(token in text for token in ("lower", "upper", "class")):
            continue
        return text
    numeric = frame.select_dtypes(include="number")
    if numeric.shape[1] == 0:
        seen = list(frame.columns)
        text = "predict() returned no point-prediction column"
        raise ValueError(f"{text} (columns: {seen})")
    return str(numeric.columns[0])


def prediction_path(result: Any) -> pd.DataFrame:
    """Point path plus interval and quantile columns already present.

    Missing ``.pred_lower``, ``.pred_upper``, ``.conf_lo``, ``.conf_hi``, and
    quantile columns are left absent. This does not invent bounds.
    """
    if not isinstance(result, pd.DataFrame):
        raise TypeError("prediction_path expects a predict() DataFrame")
    point = _point_column(result)
    columns: List[str] = [point]
    for name in _INTERVAL_COLUMNS:
        if name in result.columns and name not in columns:
            columns.append(name)
    for name in result.columns:
        if _is_quantile_column(name) and str(name) not in columns:
            columns.append(str(name))
    return result.loc[:, columns].copy()


def point_frame(prediction: pd.DataFrame) -> pd.DataFrame:
    """One ``.pred`` column holding the point path of a prediction frame.

    The column is the one :func:`score_horizon` reduces, so a table built from it
    sums or averages to the reported prediction. Interval and quantile columns are
    dropped.
    """
    values = prediction[_point_column(prediction)].to_numpy(dtype=float)
    return pd.DataFrame({".pred": values})


class PathScore(tuple):
    """Point reduction ``(reduced, reduced)`` plus the prediction frame.

    ``score, reported = score_fn(path)`` still yields the ``score_horizon``
    total. ``frame`` is that path, including interval or quantile columns
    the engine actually returned. Callers wrap minimize, target, quantile,
    and CVaR from ``frame``. The reduction itself is not a higher-is-better
    score.
    """

    frame: pd.DataFrame

    def __new__(cls, reduced: float, frame: pd.DataFrame) -> "PathScore":
        value = float(reduced)
        scored = tuple.__new__(cls, (value, value))
        scored.frame = frame
        return scored


def score_horizon(
    frame: Any,
    reduce: str = "sum",
    column: Optional[str] = None,
) -> float:
    """Reduce the point column with ``sum``, ``mean``, or ``last``."""
    if reduce not in _HORIZON_REDUCERS:
        allowed = ", ".join(_HORIZON_REDUCERS)
        raise ValueError(f"reduce must be one of {allowed}, got {reduce!r}")
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("score_horizon expects a prediction DataFrame")
    chosen = column if column is not None else _point_column(frame)
    if chosen not in frame.columns:
        raise ValueError(
            f"score_horizon column {chosen!r} is not in the frame "
            f"(columns: {list(frame.columns)})"
        )
    values = frame[chosen].to_numpy(dtype=float)
    if values.size == 0:
        raise ValueError("score_horizon needs at least one prediction")
    if reduce == "sum":
        return float(np.sum(values))
    if reduce == "mean":
        return float(np.mean(values))
    return float(values[-1])


# A bound may sit this fraction of the observed range beyond the data before it
# counts as extrapolation. Round-number bounds just past the sample edge are normal.
RANGE_TOLERANCE = 0.05


def bounds_range_warnings(
    fit: Any, variables: Sequence[Any], label: Optional[str] = None
) -> List[str]:
    """Warn when a numeric decision bound lies outside the column's training range.

    A bound counts as outside when it passes the observed minimum or maximum by
    more than ``RANGE_TOLERANCE`` of the observed range. The search can still
    pick such a point, and the model extrapolates there. Silent when the workflow kept no raw training data. Path steps share one
    warning per column.
    """
    data = getattr(fit, "training_data", None)
    if not isinstance(data, pd.DataFrame):
        return []
    spans: Dict[str, Tuple[float, float]] = {}
    for var in variables:
        if var.kind not in ("continuous", "integer") or var.low is None or var.high is None:
            continue
        if var.name not in data.columns:
            continue
        low, high = spans.get(var.name, (float(var.low), float(var.high)))
        spans[var.name] = (min(low, float(var.low)), max(high, float(var.high)))
    out: List[str] = []
    for name, (low, high) in spans.items():
        column = pd.to_numeric(data[name], errors="coerce").dropna()
        if column.empty:
            continue
        seen_low, seen_high = float(column.min()), float(column.max())
        slack = RANGE_TOLERANCE * (seen_high - seen_low)
        if low < seen_low - slack or high > seen_high + slack:
            prefix = "" if label is None else f"[{label}] "
            out.append(
                f"{prefix}The decision bounds for {name!r} ({low:g} to {high:g}) reach outside "
                f"the training range ({seen_low:g} to {seen_high:g}), so predictions there "
                "extrapolate beyond the data the model saw."
            )
    return out
