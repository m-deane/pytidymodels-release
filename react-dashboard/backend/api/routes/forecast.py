"""
Forecast routes for generating h-step ahead predictions.
"""

from fastapi import APIRouter, HTTPException
from typing import Any, Dict, List, Optional, Tuple, Union
from pydantic import BaseModel, Field
import json
import logging
import numbers
import re
import warnings

import joblib

import pandas as pd

from config import settings
from api.validation import validate_safe_id, validate_path_within_directory
from py_workflows.forecast_args import (
    ForecastHistoryGapError,
    infer_forecast_frequency,
    resolve_conf_level,
    resolve_horizon,
)
from services.as_of import as_of_date_from_results, cap_history_at_as_of

router = APIRouter()
logger = logging.getLogger(__name__)


# ============================================================================
# Pydantic Models
# ============================================================================


class ForecastRequest(BaseModel):
    """Request for generating forecasts.

    ``horizon`` is the primary name. ``h`` is the modeltime alias and must
    agree when both are set. ``conf_level`` and ``conf_interval`` are coverages
    in (0, 1). ``alpha`` is the two-sided tail (coverage is ``1 - alpha``).
    """

    workflow_id: str = Field(..., description="Workflow/job ID containing the fitted results")
    horizon: Optional[Union[int, str]] = Field(
        None,
        description=(
            "Steps ahead, or a phrase such as '1 year'. Integers must be 1 to 365. "
            "A phrase is counted from the training dates and may be 366 when it "
            "includes 29 February. Defaults to 12 when h is also omitted."
        ),
    )
    h: Optional[Union[int, str]] = Field(
        None,
        description=(
            "Alias of horizon (modeltime). An integer from 1 to 365, or a phrase "
            "such as '1 year'. Must agree with horizon when both are set."
        ),
    )
    frequency: str = Field("auto", description="Forecast frequency (D, W, M, Q, Y, auto, etc.)")
    model_id: Optional[str] = Field(None, description="Specific model ID to forecast with")
    group: Optional[str] = Field(None, description="Specific group to forecast for")
    new_data: Optional[List[Dict[str, Any]]] = Field(
        None,
        description=(
            "Optional future predictor rows (records) required by exogenous / "
            "multivariate models such as dynamic_reg. Passed through to "
            "WorkflowFit.forecast(new_data=...). Omit for autoregressive models."
        ),
    )
    conf_level: Optional[float] = Field(
        None,
        description="Interval coverage in (0, 1), for example 0.95.",
    )
    conf_interval: Optional[float] = Field(
        None,
        description="Alias of conf_level (modeltime). Coverage in (0, 1).",
    )
    alpha: Optional[float] = Field(
        None,
        description="Two-sided tail. Coverage is 1 - alpha. Must agree with conf_level.",
    )
    actual_data: Optional[List[Dict[str, Any]]] = Field(
        None,
        description=(
            "Optional reference rows stacked ahead of the forecast. The fitted "
            "workflow labels them .key=actual and the forecast rows .key=prediction."
        ),
    )
    conf_method: Optional[str] = Field(
        None,
        description=(
            "Interval method. Omit or null to keep conformal-then-native. "
            "'conformal_split' uses split conformal only. 'conformal_default' "
            "uses predict(type='conf_int') only."
        ),
    )
    keep_data: bool = Field(
        False,
        description="Copy source columns onto the forecast rows. Default false.",
    )
    arrange_index: bool = Field(
        False,
        description="Sort actual rows ahead of predictions. Default false.",
    )


class ForecastResult(BaseModel):
    """Forecast result with predictions and optional intervals."""

    dates: List[str] = Field(..., description="Forecast date strings")
    predictions: List[float] = Field(..., description="Point forecasts")
    lower: Optional[List[float]] = Field(None, description="Lower prediction interval bounds")
    upper: Optional[List[float]] = Field(None, description="Upper prediction interval bounds")
    model_id: str = Field(..., description="Model that generated the forecast")
    horizon: int = Field(..., description="Forecast horizon used")
    frequency: str = Field(
        ...,
        description=(
            "Frequency of the forecast dates. A request for 'auto' is answered with the "
            "frequency found in the fitted dates (for example 'MS'), or 'auto' when "
            "none could be found."
        ),
    )
    historical_dates: Optional[List[str]] = Field(
        None, description="Historical date strings for context"
    )
    historical_values: Optional[List[float]] = Field(
        None, description="Historical actual values for context"
    )
    method: str = Field(
        "model_forecast",
        description="How the forecast was produced: 'model_forecast' (real model "
        ".forecast()/stored forecast rows) or 'naive_persistence_fallback'.",
    )
    is_real: bool = Field(
        True,
        description="True when the forecast is a genuine model forecast; False for "
        "any fabricated/naive fallback.",
    )
    coverage: Optional[float] = Field(
        None,
        description="Interval coverage in (0, 1) when conf_level, conf_interval, or alpha was set.",
    )
    reference_dates: Optional[List[str]] = Field(
        None,
        description="Dates from actual_data rows labeled .key=actual.",
    )
    reference_values: Optional[List[float]] = Field(
        None,
        description="Reference values stacked ahead of the forecast.",
    )
    origin: Optional[str] = Field(
        None,
        description="As-of date used as the forecast origin, when the run recorded one.",
    )
    outcome: Optional[str] = Field(
        None,
        description="Name of the column the model forecasts, when the fitted workflow knows it.",
    )
    fitted_end: Optional[str] = Field(
        None,
        description=(
            "Last date of the data the model was fitted on. The forecast starts after it, "
            "so a run that held rows back for testing forecasts dates it has observed."
        ),
    )
    observed_end: Optional[str] = Field(
        None,
        description=(
            "Last date with an observed outcome in the run's results for this model and "
            "group (train and test rows, capped at the as-of date)."
        ),
    )


class ForecastFrequency(BaseModel):
    """Metadata for a supported forecast frequency."""

    id: str
    name: str
    description: str


# ============================================================================
# Constants
# ============================================================================


FORECAST_FREQUENCIES = [
    ForecastFrequency(
        id="auto", name="Auto", description="Automatically detect frequency from data"
    ),
    ForecastFrequency(id="D", name="Daily", description="Daily frequency"),
    ForecastFrequency(id="B", name="Business Daily", description="Business days (Mon-Fri)"),
    ForecastFrequency(id="W", name="Weekly", description="Weekly frequency"),
    ForecastFrequency(
        id="MS", name="Month Start", description="Monthly frequency (start of month)"
    ),
    ForecastFrequency(id="M", name="Month End", description="Monthly frequency (end of month)"),
    ForecastFrequency(
        id="QS", name="Quarter Start", description="Quarterly frequency (start of quarter)"
    ),
    ForecastFrequency(
        id="Q", name="Quarter End", description="Quarterly frequency (end of quarter)"
    ),
    ForecastFrequency(id="YS", name="Year Start", description="Yearly frequency (start of year)"),
    ForecastFrequency(id="Y", name="Year End", description="Yearly frequency (end of year)"),
    ForecastFrequency(id="H", name="Hourly", description="Hourly frequency"),
    ForecastFrequency(id="T", name="Minutely", description="Minute frequency"),
    ForecastFrequency(id="S", name="Secondly", description="Second frequency"),
]


# ============================================================================
# Helper Functions
# ============================================================================


def check_exog_forecast_feasibility(
    predictors,
    date_col: Optional[str],
    new_data,
    group_col: Optional[str] = None,
) -> Optional[str]:
    """Return an actionable diagnostic message if a horizon-only forecast is
    impossible because the model depends on exogenous predictors and the
    caller did not supply future predictor values.

    Args:
        predictors: Iterable of predictor column names the fitted model uses.
        date_col: Name of the date column (usually not considered exogenous).
        new_data: Optional DataFrame of future predictor values. Pass None
            or an empty DataFrame to signal "caller gave us no future rows".
        group_col: The group column of a global fit that reads it. It is not
            an exogenous predictor, but the future rows need it too, and the
            message says so.

    Returns:
        A remediation string when the forecast would fail, else None.
    """
    predictor_list = list(predictors or [])
    non_date = [p for p in predictor_list if p != date_col]
    if not non_date:
        return None
    # Treat empty DataFrame / None as "no new_data supplied".
    if new_data is None:
        empty = True
    else:
        try:
            empty = bool(getattr(new_data, "empty", False)) or len(new_data) == 0
        except Exception:
            empty = False
    if not empty:
        return None
    # Name every column: the caller has to supply each one in the future rows.
    named = ", ".join(non_date)
    group_clause = ""
    if group_col:
        group_clause = (
            f", plus the {group_col} of each row (the model was fit globally "
            f"across {group_col} groups)"
        )
    return (
        "This model uses exogenous predictors "
        f"({named}), so it needs a future value of each one for every date it "
        f"forecasts{group_clause}. Supply future rows with the date and a column for "
        "each predictor, or switch to an autoregressive model (recursive_reg, "
        "arima_reg, prophet_reg)."
    )


def _load_results(job_id: str) -> dict:
    """Load results from disk."""
    validate_safe_id(job_id, "workflow_id")
    result_path = settings.RESULTS_DIR / f"{job_id}.json"
    validate_path_within_directory(result_path, settings.RESULTS_DIR)

    if not result_path.exists():
        logger.error(f"Results not found for job {job_id}")
        raise HTTPException(
            status_code=404,
            detail=f"Results not found for job {job_id}. The workflow may still be running or may have failed.",
        )

    try:
        with open(result_path, "r") as f:
            results = json.load(f)
        return results
    except Exception as e:
        logger.error(f"Failed to load results for {job_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to load results: {e}")


def _first_present(record: dict, keys: Tuple[str, ...]):
    """The first of ``keys`` whose value is not null. A zero is a value."""
    for key in keys:
        value = record.get(key)
        if value is not None:
            return value
    return None


_DATE_KEYS = ("date", ".date", "ds")
# ``extract_outputs()`` rows carry ``actuals``; the others are older shapes.
_ACTUAL_KEYS = ("actuals", "actual", ".outcome", "y")


def _history_from_outputs(
    outputs, model_id: Optional[str] = None, group: Optional[str] = None
) -> Tuple[List[str], List[float]]:
    """Observed outcome values of one series, oldest first, one per date.

    A run stores the same actuals once per model, so the rows are narrowed to
    ``model_id`` (the first model present when none is named) and to ``group``
    when one is named. Rows with no date, no actual or a non-numeric actual
    are left out.
    """
    if not isinstance(outputs, list):
        return [], []
    rows = [row for row in outputs if isinstance(row, dict)]
    if group:
        rows = [row for row in rows if str(row.get("group")) == str(group)]
    if model_id:
        named = [
            row
            for row in rows
            if row.get("model_id") == model_id or row.get("wflow_id") == model_id
        ]
    else:
        first = next(
            (
                row.get("wflow_id") or row.get("model_id")
                for row in rows
                if row.get("wflow_id") or row.get("model_id")
            ),
            None,
        )
        named = [
            row
            for row in rows
            if first is None or first in (row.get("wflow_id"), row.get("model_id"))
        ]
    seen: Dict[str, float] = {}
    for row in named:
        date_val = _first_present(row, _DATE_KEYS)
        actual = _first_present(row, _ACTUAL_KEYS)
        if date_val is None or actual is None or str(date_val) in seen:
            continue
        try:
            value = float(actual)
        except (TypeError, ValueError):
            continue
        if value != value:
            continue
        seen[str(date_val)] = value
    stamps = pd.to_datetime(pd.Series(list(seen), dtype="object"), errors="coerce")
    if len(stamps) and not stamps.isna().any():
        order = list(stamps.sort_values(kind="stable").index)
    else:
        order = list(range(len(seen)))
    dates = list(seen)
    return [dates[i] for i in order], [seen[dates[i]] for i in order]


def _resolved_frequency(requested: str, dates) -> str:
    """``requested``, or for 'auto' the frequency code found in ``dates``."""
    if requested != "auto" or dates is None:
        return requested
    found = infer_forecast_frequency(dates)
    return str(getattr(found, "freqstr", found)) if found else requested


def _extract_forecast_data(
    results: dict,
    model_id: Optional[str] = None,
    group: Optional[str] = None,
) -> dict:
    """Extract fitted workflow data from results for forecasting."""
    # Check for outputs in results
    outputs = results.get("outputs", [])
    if not outputs and not results.get("predictions"):
        raise HTTPException(
            status_code=404,
            detail="No model outputs found. The workflow must be fitted before forecasting.",
        )

    # If outputs is a list of dicts, filter by model_id and group
    if isinstance(outputs, list) and outputs:
        filtered = outputs
        if model_id:
            filtered = [
                o
                for o in filtered
                if o.get("model_id") == model_id or o.get("wflow_id") == model_id
            ]
        if group:
            filtered = [o for o in filtered if o.get("group") == group]
        if not filtered:
            raise HTTPException(
                status_code=404,
                detail=f"No outputs found for model_id='{model_id}', group='{group}'",
            )
        return {"outputs": filtered, "full_results": results}

    return {"outputs": outputs, "full_results": results}


def _generate_forecast_dates(
    last_date_str: Optional[str],
    horizon: int,
    frequency: str,
) -> List[str]:
    """Generate forecast date strings based on frequency."""
    import pandas as pd

    if not last_date_str:
        # Return integer indices if no date available
        return [str(i + 1) for i in range(horizon)]

    try:
        last_date = pd.Timestamp(last_date_str)
    except (ValueError, TypeError):
        return [str(i + 1) for i in range(horizon)]

    # Map auto to a reasonable default
    freq = frequency if frequency != "auto" else "MS"

    try:
        future_dates = pd.date_range(start=last_date, periods=horizon + 1, freq=freq)[1:]
        return [d.isoformat() for d in future_dates]
    except ValueError:
        # Fallback: generate simple offset dates
        future_dates = pd.date_range(start=last_date, periods=horizon + 1, freq="D")[1:]
        return [d.isoformat() for d in future_dates]


def _build_forecast_from_results(
    results: dict,
    horizon: int,
    frequency: str,
    model_id: Optional[str] = None,
    group: Optional[str] = None,
) -> ForecastResult:
    """
    Build a forecast result from stored workflow results.

    This uses the stored outputs/predictions to generate the forecast response.
    In a full deployment, this would call workflow_fit.forecast(h=horizon) on
    the live fitted model. Here we work with the serialized results.
    """
    data = _extract_forecast_data(results, model_id=model_id, group=group)
    full_results = data["full_results"]
    outputs = data["outputs"]

    # Extract historical data for context
    historical_dates, historical_values = _history_from_outputs(outputs, model_id, group)
    forecast_dates = []
    forecast_preds = []
    forecast_lower = []
    forecast_upper = []
    resolved_model_id = model_id or "unknown"

    if isinstance(outputs, list) and outputs:
        # Extract from list of output records
        for record in outputs:
            date_val = _first_present(record, _DATE_KEYS)
            pred = record.get(".pred") or record.get("prediction") or record.get("fitted")
            lower = record.get(".pred_lower") or record.get("lower")
            upper = record.get(".pred_upper") or record.get("upper")
            split = record.get("split") or record.get(".split")

            if record.get("model_id") or record.get("wflow_id"):
                resolved_model_id = record.get("model_id") or record.get("wflow_id")

            # Collect forecast rows (split == "forecast" or from predictions section)
            if split == "forecast" and pred is not None:
                if date_val is not None:
                    forecast_dates.append(str(date_val))
                forecast_preds.append(float(pred))
                if lower is not None:
                    forecast_lower.append(float(lower))
                if upper is not None:
                    forecast_upper.append(float(upper))

    # Also check for a dedicated forecasts section
    forecasts = full_results.get("forecasts", [])
    if forecasts and not forecast_preds:
        if isinstance(forecasts, list):
            filtered_fc = forecasts
            if model_id:
                filtered_fc = [
                    f
                    for f in filtered_fc
                    if f.get("model_id") == model_id or f.get("wflow_id") == model_id
                ]
            if group:
                filtered_fc = [f for f in filtered_fc if f.get("group") == group]

            for fc in filtered_fc:
                date_val = fc.get("date") or fc.get(".date") or fc.get("ds")
                pred = fc.get(".pred") or fc.get("prediction")
                lower = fc.get(".pred_lower") or fc.get("lower")
                upper = fc.get(".pred_upper") or fc.get("upper")

                if pred is not None:
                    forecast_preds.append(float(pred))
                    if date_val is not None:
                        forecast_dates.append(str(date_val))
                    if lower is not None:
                        forecast_lower.append(float(lower))
                    if upper is not None:
                        forecast_upper.append(float(upper))

                if fc.get("model_id") or fc.get("wflow_id"):
                    resolved_model_id = fc.get("model_id") or fc.get("wflow_id")

    # No real forecast available.  We must NOT fabricate a flat-line naive
    # forecast and present it as the model's forecast.  The only legitimate
    # source of forecasts in the JSON path is split=="forecast" rows or a
    # dedicated "forecasts" section (handled above).  When neither exists the
    # caller should request a job that has a persisted .pkl (handled by
    # _try_forecast_from_pkl in generate_forecast) or re-run the workflow with
    # forecasting enabled.
    if not forecast_preds:
        from services.fit_store import fit_save_failure

        wf_id = str(model_id).split(" | ")[0].strip() if model_id else ""
        save_failure = fit_save_failure(full_results, wf_id, group) if wf_id else None
        if save_failure:
            raise HTTPException(
                status_code=404,
                detail=(
                    f"No real forecast available for this model. {save_failure} "
                    "The stored results contain no forecast rows for it either."
                ),
            )
        raise HTTPException(
            status_code=404,
            detail=(
                "No real forecast available for this workflow. The stored results "
                "contain no forecast rows (split=='forecast') and no fitted-model "
                "pickle was found to call .forecast() on. Run the workflow again to "
                "keep the fitted model, or use a time-series model that produces "
                "forecast rows."
            ),
        )

    # Trim forecasts to match requested horizon.  We never *extend* by
    # repeating the last value: that would be fabricating points beyond what
    # the model actually produced.
    if len(forecast_preds) > horizon:
        forecast_preds = forecast_preds[:horizon]
        if forecast_lower:
            forecast_lower = forecast_lower[:horizon]
        if forecast_upper:
            forecast_upper = forecast_upper[:horizon]
        if forecast_dates:
            forecast_dates = forecast_dates[:horizon]

    origin = as_of_date_from_results(full_results)
    if origin:
        historical_dates, historical_values, origin = cap_history_at_as_of(
            historical_dates, historical_values, origin
        )

    # Generate dates if not enough. The as-of date is the origin when the
    # run recorded one, so a later vintage cannot move the forecast start.
    if len(forecast_dates) < len(forecast_preds):
        last_hist_date = historical_dates[-1] if historical_dates else None
        last_fc_date = forecast_dates[-1] if forecast_dates else (origin or last_hist_date)
        needed = len(forecast_preds) - len(forecast_dates)
        extra_dates = _generate_forecast_dates(last_fc_date, needed, frequency)
        forecast_dates.extend(extra_dates)

    # If still no forecast dates, generate all from the as-of origin or the
    # last historical date.
    if not forecast_dates:
        last_date = origin or (historical_dates[-1] if historical_dates else None)
        forecast_dates = _generate_forecast_dates(last_date, len(forecast_preds), frequency)

    return ForecastResult(
        dates=forecast_dates[: len(forecast_preds)],
        predictions=forecast_preds,
        lower=forecast_lower if len(forecast_lower) == len(forecast_preds) else None,
        upper=forecast_upper if len(forecast_upper) == len(forecast_preds) else None,
        model_id=resolved_model_id,
        horizon=len(forecast_preds),
        frequency=_resolved_frequency(frequency, forecast_dates[: len(forecast_preds)]),
        historical_dates=historical_dates[-60:] if historical_dates else None,
        historical_values=historical_values[-60:] if historical_values else None,
        method="model_forecast",
        is_real=True,
        origin=origin,
    )


class _ForecastCall(object):
    """Arguments forwarded to ``WorkflowFit.forecast``.

    An integer horizon is capped at 365. A phrase such as ``"1 year"`` is
    forwarded unchanged so the library can count 366 steps when 29 February
    falls inside the window.
    """

    def __init__(self, horizon, h, coverage, conf_method, keep_data, arrange_index):
        self.horizon = horizon
        self.h = h
        self.coverage = coverage
        self.conf_method = conf_method
        self.keep_data = keep_data
        self.arrange_index = arrange_index

    def integer_horizon(self):
        if isinstance(self.horizon, int):
            return self.horizon
        if isinstance(self.h, int):
            return self.h
        return None

    def phrase(self):
        if isinstance(self.horizon, str):
            return self.horizon
        if isinstance(self.h, str):
            return self.h
        return None


def _coerce_horizon_token(value):
    """Return an int, a phrase, or None.

    Digit strings are integers. Other strings stay phrases for the library.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(
            "horizon must be a positive integer or a phrase such as '1 year', got {0!r}".format(
                value
            )
        )
    if isinstance(value, str):
        text = value.strip()
        if text.isdigit():
            return int(text)
        if not text:
            raise ValueError("horizon must be > 0, got ''")
        return text
    if isinstance(value, numbers.Integral):
        return int(value)
    raise ValueError(
        "horizon must be a positive integer or a phrase such as '1 year', got {0!r}".format(value)
    )


def _cap_integer_horizon(value):
    """Apply the 1–365 bound to raw integers. Phrases are unchanged."""
    if not isinstance(value, int):
        return value
    if value < 1:
        raise ValueError("horizon must be > 0, got {0}".format(value))
    if value > 365:
        raise ValueError("horizon must be <= 365, got {0}".format(value))
    return value


def resolve_forecast_arguments(request: ForecastRequest) -> _ForecastCall:
    """Map modeltime aliases onto forecast kwargs.

    Omitting both ``horizon`` and ``h`` keeps the dashboard default of 12.
    Disagreeing integer aliases raise HTTP 400. A phrase is not counted here:
    the fitted workflow counts it from the training dates, so a leap-year
    phrase of 366 steps is allowed.
    """
    try:
        horizon = _cap_integer_horizon(_coerce_horizon_token(request.horizon))
        alias = _cap_integer_horizon(_coerce_horizon_token(request.h))
        if horizon is None and alias is None:
            if request.new_data:
                horizon = _cap_integer_horizon(
                    resolve_horizon(
                        None,
                        None,
                        pd.DataFrame(request.new_data),
                        infer_from_new_data=True,
                    )
                )
            else:
                horizon = 12
        elif isinstance(horizon, int) and isinstance(alias, int):
            horizon = resolve_horizon(horizon, alias, None, infer_from_new_data=False)
            alias = None
        elif isinstance(alias, int) and horizon is None:
            horizon = alias
            alias = None
        coverage = resolve_conf_level(request.conf_level, request.conf_interval, request.alpha)
        conf_method = request.conf_method
        if isinstance(conf_method, str) and not conf_method.strip():
            conf_method = None
        if conf_method is not None and conf_method not in (
            "conformal_default",
            "conformal_split",
        ):
            raise ValueError(
                "conf_method must be 'conformal_default' or 'conformal_split', "
                "got {0!r}".format(conf_method)
            )
        if conf_method is not None and coverage is None:
            raise ValueError(
                "an interval method needs a coverage; pass conf_level, conf_interval, or alpha"
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _ForecastCall(
        horizon,
        alias,
        coverage,
        conf_method,
        bool(request.keep_data),
        bool(request.arrange_index),
    )


def _records_frame(rows: Optional[List[Dict[str, Any]]], label: str) -> Optional[pd.DataFrame]:
    if not rows:
        return None
    try:
        return pd.DataFrame(rows)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail="Invalid {0} payload; expected a list of row objects: {1}".format(label, exc),
        ) from exc


def _coerce_date_columns(frame: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """Parse date-named columns so WorkflowFit.forecast sees datetime64.

    CSV and JSON payloads carry dates as strings. ``forecast()`` only treats a
    column as a date when it is already datetime64, and otherwise inserts a
    generated ``date`` column — which raises if a string ``date`` column is
    already present.
    """
    if frame is None:
        return None
    out = frame.copy()
    for column in out.columns:
        name = str(column).lower()
        if name not in {"date", ".date", "ds"} and "date" not in name:
            continue
        if pd.api.types.is_datetime64_any_dtype(out[column]):
            continue
        parsed = pd.to_datetime(out[column], errors="coerce")
        if parsed.notna().all():
            out[column] = parsed
    return out


def _call_forecast(fitted, call: _ForecastCall, new_data_df, actual_df):
    """Call WorkflowFit.forecast with modeltime arguments.

    Older objects that reject the extra keywords are retried with horizon
    alone only when no extra argument was requested. A phrase is never
    rewritten to an integer before the call.
    """
    kwargs = {}
    if call.horizon is not None:
        kwargs["horizon"] = call.horizon
    if call.h is not None:
        kwargs["h"] = call.h
    if "horizon" not in kwargs and "h" not in kwargs:
        kwargs["horizon"] = 12
    if new_data_df is not None:
        kwargs["new_data"] = new_data_df
    if call.coverage is not None:
        kwargs["conf_interval"] = call.coverage
    if actual_df is not None:
        kwargs["actual_data"] = actual_df
    if call.conf_method is not None:
        kwargs["conf_method"] = call.conf_method
    if call.keep_data:
        kwargs["keep_data"] = True
    if call.arrange_index:
        kwargs["arrange_index"] = True
    try:
        return fitted.forecast(**kwargs)
    except TypeError:
        bare_integer = (
            new_data_df is None
            and actual_df is None
            and call.coverage is None
            and call.conf_method is None
            and not call.keep_data
            and not call.arrange_index
            and call.h is None
            and isinstance(call.horizon, int)
        )
        if bare_integer:
            return fitted.forecast(horizon=call.horizon)
        raise
    except ForecastHistoryGapError as exc:
        raise HTTPException(status_code=422, detail=_history_gap_message(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


_PERIOD_WORDS = {
    "D": "day",
    "B": "business day",
    "W": "week",
    "M": "month",
    "MS": "month",
    "ME": "month",
    "BM": "month",
    "BMS": "month",
    "BME": "month",
    "Q": "quarter",
    "QS": "quarter",
    "QE": "quarter",
    "BQ": "quarter",
    "BQS": "quarter",
    "BQE": "quarter",
    "A": "year",
    "AS": "year",
    "Y": "year",
    "YS": "year",
    "YE": "year",
    "BA": "year",
    "BY": "year",
    "BYS": "year",
    "BYE": "year",
    "H": "hour",
    "h": "hour",
    "T": "minute",
    "min": "minute",
    "S": "second",
    "s": "second",
}


def _period_word(freq) -> str:
    """'month' for 'MS', 'week' for 'W-SUN'; the code itself when not a single unit."""
    code = str(getattr(freq, "freqstr", freq) or "")
    word = _PERIOD_WORDS.get(code.split("-", 1)[0])
    return word if word else "period ({0})".format(code)


def _day(value) -> str:
    stamp = pd.Timestamp(value)
    if pd.isna(stamp):
        return "a missing date"
    if stamp == stamp.normalize():
        return stamp.date().isoformat()
    return stamp.isoformat()


def _last_day(dates) -> Optional[str]:
    """The latest of ``dates`` as a day string, or None when there is none."""
    if dates is None or len(dates) == 0:
        return None
    try:
        latest = pd.to_datetime(pd.Series(list(dates)), errors="coerce").max()
    except (TypeError, ValueError):
        return None
    return None if pd.isna(latest) else _day(latest)


def _observed_end(job_id: str, model_id: Optional[str], group: Optional[str]) -> Optional[str]:
    """Last date with an observed outcome in the run's results, capped at the as-of date."""
    try:
        results = _load_results(job_id)
    except HTTPException:
        return None
    dates, values = _history_from_outputs(results.get("outputs") or [], model_id, group)
    if not dates:
        return None
    dates, _, _ = cap_history_at_as_of(dates, values, as_of_date_from_results(results))
    return _last_day(dates)


def _recorded_values(
    job_id: str,
    date_column: str,
    group_column: Optional[str],
    group: Optional[str],
    predictors: List[str],
    future_dates: List[str],
) -> Dict[str, Dict[str, Any]]:
    """Predictor values the run's held-back test rows record on ``future_dates``.

    Read from ``{job}_testdata.parquet``, narrowed to ``group`` when the rows
    carry ``group_column``. Left empty when the run kept no test rows, when
    the rows lack the date column, or when a date has more than one row (a
    panel whose group is unknown), because no single value could be named.
    """
    if not predictors or not future_dates:
        return {}
    path = settings.RESULTS_DIR / "{0}_testdata.parquet".format(job_id)
    validate_path_within_directory(path, settings.RESULTS_DIR)
    if not path.exists():
        return {}
    try:
        rows = pd.read_parquet(path)
    except Exception as exc:
        logger.debug("Could not read test rows for %s: %s", job_id, exc)
        return {}
    if date_column not in rows.columns:
        return {}
    if group is not None and group_column and group_column in rows.columns:
        rows = rows[rows[group_column].astype(str) == str(group)]
    days = pd.to_datetime(rows[date_column], errors="coerce").map(
        lambda stamp: None if pd.isna(stamp) else _day(stamp)
    )
    wanted = set(future_dates)
    rows = rows.assign(_day=days.values)
    rows = rows[rows["_day"].isin(wanted)]
    if rows["_day"].duplicated().any():
        return {}
    recorded: Dict[str, Dict[str, Any]] = {}
    for _, row in rows.iterrows():
        values = {
            column: _json_scalar(row[column])
            for column in predictors
            if column in rows.columns and _json_scalar(row[column]) is not None
        }
        if values:
            recorded[row["_day"]] = values
    return recorded


def _history_gap_message(exc: ForecastHistoryGapError) -> str:
    """Remediation for future rows that do not continue the fitted history."""
    start = _day(exc.expected_start)
    if exc.row == 0:
        found = "The rows supplied start at {0}.".format(_day(exc.supplied_start))
    else:
        found = "Row {0} of the rows supplied is {1}, where {2} was expected.".format(
            exc.row + 1, _day(exc.supplied), _day(exc.expected)
        )
    return (
        "The future rows do not continue the data this model was fit on. Its recipe "
        "builds lag or window features from earlier rows, and the fitted data ends at "
        "{0}, so the first future row must be {1}, with one row per {2} after that. "
        "{3} The fitted data can end before the last row of the uploaded file when the "
        "run held rows back for testing. Supply rows from {1} onwards and set the "
        "horizon to the number of rows."
    ).format(_day(exc.history_end), start, _period_word(exc.freq), found)


def _column(frame: pd.DataFrame, names: Tuple[str, ...]) -> Optional[str]:
    return next((name for name in names if name in frame.columns), None)


def _split_keyed_forecast(forecast_df: pd.DataFrame):
    """Separate ``.key=actual`` reference rows from prediction rows."""
    if ".key" not in forecast_df.columns:
        return forecast_df, None
    keys = forecast_df[".key"].astype(str)
    predictions = forecast_df.loc[keys == "prediction"]
    actuals = forecast_df.loc[keys == "actual"]
    frame = predictions if len(predictions) else forecast_df
    reference = actuals if len(actuals) else None
    return frame, reference


def _numeric_series(frame: pd.DataFrame, column: Optional[str]) -> List[float]:
    if column is None or column not in frame.columns:
        return []
    values = []
    for value in frame[column].tolist():
        try:
            missing = value is None or bool(pd.isna(value))
        except (TypeError, ValueError):
            missing = False
        if missing:
            values.append(float("nan"))
        else:
            values.append(float(value))
    return values


def _date_series(frame: pd.DataFrame, date_col: Optional[str]) -> List[str]:
    if date_col:
        return [str(value) for value in frame[date_col].tolist()]
    if isinstance(frame.index, pd.DatetimeIndex):
        return [value.isoformat() for value in frame.index]
    return [str(index + 1) for index in range(len(frame))]


def _training_dates(fitted):
    """Dates ``WorkflowFit.forecast`` uses to count a horizon phrase."""
    fit = getattr(fitted, "fit", None)
    if fit is not None and isinstance(getattr(fit, "fit_data", None), dict):
        dates = fit.fit_data.get("dates")
        if dates is not None and len(dates) > 0:
            return pd.to_datetime(pd.Series(dates))
    raw = getattr(fitted, "_raw_training_data", None)
    if raw is not None:
        for column in raw.columns:
            if pd.api.types.is_datetime64_any_dtype(raw[column]):
                return pd.to_datetime(raw[column])
    return None


def _persisted_model_id(fitted_obj: dict, model_id: Optional[str]) -> Optional[str]:
    """Map the id a nested run's results carry onto the key its fits are saved under.

    A nested run labels its rows ``"<wflow_id> | <model type>"`` while its fits
    are saved under ``"<wflow_id>"`` / ``"<wflow_id>__<group>"``.
    """
    if not model_id or model_id in fitted_obj or " | " not in model_id:
        return model_id
    wflow_id = model_id.split(" | ")[0].strip()
    prefix = "{0}__".format(wflow_id)
    if wflow_id in fitted_obj or any(str(key).startswith(prefix) for key in fitted_obj):
        return wflow_id
    return model_id


def _select_fitted_key(fitted_obj: dict, model_id: Optional[str], group: Optional[str]):
    """The key of the fit ``_select_fitted`` returns from a saved dict, or None."""
    model_id = _persisted_model_id(fitted_obj, model_id)
    target_id = None
    if model_id and group:
        composite = "{0}__{1}".format(model_id, group)
        if composite in fitted_obj:
            target_id = composite
    if target_id is None and model_id and model_id in fitted_obj:
        target_id = model_id
    if target_id is None and group:
        suffix = "__{0}".format(group)
        for key in fitted_obj:
            if str(key).endswith(suffix):
                target_id = key
                break
    if target_id is None:
        target_id = model_id or next(iter(fitted_obj), None)
    return target_id if target_id and target_id in fitted_obj else None


def _select_fitted(fitted_obj, model_id: Optional[str], group: Optional[str]):
    """Pick one fitted workflow from a single object or a saved dict."""
    if not isinstance(fitted_obj, dict):
        return fitted_obj
    key = _select_fitted_key(fitted_obj, model_id, group)
    return fitted_obj[key] if key is not None else None


def _fitted_training_dates(job_id: str, model_id: Optional[str], group: Optional[str]):
    validate_safe_id(job_id, "workflow_id")
    pkl_path = settings.RESULTS_DIR / "{0}_fitted.pkl".format(job_id)
    validate_path_within_directory(pkl_path, settings.RESULTS_DIR)
    if not pkl_path.exists():
        return None
    fitted_obj = joblib.load(pkl_path)
    fitted = _select_fitted(fitted_obj, model_id, group)
    if fitted is None:
        return None
    return _training_dates(fitted)


class HorizonPreviewRequest(BaseModel):
    """Count a horizon against a fitted workflow's training dates."""

    workflow_id: str
    horizon: Optional[Union[int, str]] = None
    h: Optional[Union[int, str]] = None
    model_id: Optional[str] = None
    group: Optional[str] = None


class HorizonPreview(BaseModel):
    """Resolved step count. A leap-year phrase may be 366."""

    steps: int


# ============================================================================
# Route Handlers
# ============================================================================


@router.get("/frequencies", response_model=List[ForecastFrequency])
async def get_frequencies() -> List[ForecastFrequency]:
    """
    List available forecast frequencies.

    Returns metadata for each supported frequency including ID, name, and description.
    """
    return FORECAST_FREQUENCIES


@router.post("/preview", response_model=HorizonPreview)
def preview_horizon(request: HorizonPreviewRequest) -> HorizonPreview:
    """Return the step count for an integer or a horizon phrase.

    Integers stay inside 1–365. A phrase is counted with
    ``resolve_horizon`` on the fitted workflow's training dates, so a daily
    series that includes 29 February can resolve to 366.
    """
    try:
        horizon = _cap_integer_horizon(_coerce_horizon_token(request.horizon))
        alias = _cap_integer_horizon(_coerce_horizon_token(request.h))
        dates = None
        if isinstance(horizon, str) or isinstance(alias, str):
            dates = _fitted_training_dates(request.workflow_id, request.model_id, request.group)
        if horizon is None and alias is None:
            steps = 12
        else:
            steps = resolve_horizon(
                horizon,
                alias,
                None,
                infer_from_new_data=False,
                dates=dates,
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return HorizonPreview(steps=steps)


class ForecastInputsRequest(BaseModel):
    """Ask what the future rows of one fitted model must carry."""

    workflow_id: str
    horizon: Optional[Union[int, str]] = None
    h: Optional[Union[int, str]] = None
    model_id: Optional[str] = None
    group: Optional[str] = None


class ForecastInputs(BaseModel):
    """What a forecast from one fitted model needs beyond a horizon.

    ``predictors`` are the columns the model (or its recipe) cannot predict
    without, in training order: the model's own predictors, not every column
    of the uploaded file. Empty means a horizon is enough.
    """

    predictors: List[str] = Field(..., description="Columns the future rows must carry")
    date_column: str = Field(..., description="Name of the date column of the future rows")
    group_column: Optional[str] = Field(
        None, description="Group column the future rows carry, for a grouped fit"
    )
    group: Optional[str] = Field(None, description="Group the rows are for")
    steps: int = Field(..., description="Number of future rows for the horizon asked for")
    future_dates: List[str] = Field(
        ..., description="The dates after the fitted data, one per step (empty when unknown)"
    )
    last_date: Optional[str] = Field(None, description="Last date of the fitted data")
    last_values: Dict[str, Any] = Field(
        ..., description="Each predictor's last observed value in the fitted data"
    )
    observed_end: Optional[str] = Field(
        None,
        description=(
            "Last date with an observed outcome in the run's results for this model and "
            "group. Later than last_date when the run held rows back for testing."
        ),
    )
    recorded_values: Dict[str, Dict[str, Any]] = Field(
        default_factory=dict,
        description=(
            "Predictor values the run's held-back test rows record for future dates, "
            "keyed by date: the forecast starts at the end of the fitted data, so its "
            "first dates can be ones the file already has."
        ),
    )


def _json_scalar(value):
    """A numpy or pandas scalar as a JSON value; a missing value as None."""
    try:
        if value is None or bool(pd.isna(value)):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, pd.Timestamp):
        return _day(value)
    if isinstance(value, numbers.Integral) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        return float(value)
    return value if isinstance(value, (bool, str)) else str(value)


def _fitted_date_column(wf_fit, training) -> str:
    named = getattr(wf_fit, "date_column", None) or getattr(wf_fit, "date_col", None)
    if isinstance(named, str) and named:
        return named
    if isinstance(training, pd.DataFrame):
        for column in training.columns:
            if pd.api.types.is_datetime64_any_dtype(training[column]):
                return str(column)
    return "date"


# The most future dates the inputs route lists; a longer horizon is refused.
MAX_INPUT_TEMPLATE_STEPS = 5000


def _future_dates(dates, steps: int) -> List[str]:
    """The ``steps`` dates after the last of ``dates``, at their own frequency."""
    if dates is None:
        return []
    stamps = pd.DatetimeIndex(pd.to_datetime(pd.Series(dates))).dropna().unique().sort_values()
    freq = infer_forecast_frequency(stamps)
    if not freq:
        return []
    future = pd.date_range(start=stamps[-1], periods=steps + 1, freq=freq)[1:]
    return [_day(stamp) for stamp in future]


@router.post("/inputs", response_model=ForecastInputs)
def forecast_inputs(request: ForecastInputsRequest) -> ForecastInputs:
    """List the future values one fitted model needs, with the dates to fill.

    The predictors come from the same check a forecast runs before it refuses
    rows that lack a column, so the list here is the list that check enforces.
    """
    validate_safe_id(request.workflow_id, "workflow_id")
    pkl_path = settings.RESULTS_DIR / "{0}_fitted.pkl".format(request.workflow_id)
    validate_path_within_directory(pkl_path, settings.RESULTS_DIR)
    if not pkl_path.exists():
        raise HTTPException(status_code=404, detail="This run has no stored fitted model.")
    fitted_obj = joblib.load(pkl_path)
    fitted_key = (
        _select_fitted_key(fitted_obj, request.model_id, request.group)
        if isinstance(fitted_obj, dict)
        else None
    )
    wf_fit = _select_fitted(fitted_obj, request.model_id, request.group)
    if wf_fit is None or not hasattr(wf_fit, "forecast"):
        raise HTTPException(status_code=404, detail="This run has no fitted model by that name.")

    inputs = _forecast_inputs(wf_fit)
    group_column = inputs.group_col
    needed = inputs.needed(list(inputs.candidates) + ([group_column] if group_column else []))
    predictors = [column for column in needed if column != group_column]
    if group_column not in needed:
        group_column = None
    training = inputs.template
    if not isinstance(training, pd.DataFrame):
        training = getattr(wf_fit, "training_data", None)
    date_column = _fitted_date_column(wf_fit, training)

    # A per-group (nested) fit is stored under "<wflow_id>__<group>": its rows
    # are one group's, and the run's group column names them. The model id the
    # results carry ("<wflow_id> | <model type>") is mapped onto that key.
    per_group = bool(
        fitted_key is not None
        and request.group
        and str(fitted_key).endswith("__{0}".format(request.group))
    )
    if per_group and group_column is None:
        try:
            metadata = _load_results(request.workflow_id).get("metadata") or {}
        except HTTPException:
            metadata = {}
        named = metadata.get("group_column")
        group_column = named if isinstance(named, str) and named else None

    try:
        horizon = _cap_integer_horizon(_coerce_horizon_token(request.horizon))
        alias = _cap_integer_horizon(_coerce_horizon_token(request.h))
        training_dates = _training_dates(wf_fit)
        if horizon is None and alias is None:
            steps = 12
        else:
            steps = resolve_horizon(
                horizon, alias, None, infer_from_new_data=False, dates=training_dates
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if steps > MAX_INPUT_TEMPLATE_STEPS:
        raise HTTPException(
            status_code=422,
            detail=(
                f"This horizon is {steps:,} steps at the data's frequency. A template lists at "
                f"most {MAX_INPUT_TEMPLATE_STEPS:,} future dates; choose a shorter horizon."
            ),
        )

    rows = training if isinstance(training, pd.DataFrame) else None
    if rows is not None and inputs.group_col in rows.columns and request.group:
        rows = rows[rows[inputs.group_col].astype(str) == str(request.group)]
    dates = training_dates
    if rows is not None and date_column in rows.columns:
        rows = rows.sort_values(date_column, kind="stable")
        if inputs.group_col in rows.columns:
            dates = rows[date_column]
    last_values: Dict[str, Any] = {}
    if rows is not None:
        for column in predictors:
            if column in rows.columns:
                observed = rows[column][_observed(rows[column])]
                if len(observed):
                    last_values[column] = _json_scalar(observed.iloc[-1])
    last_date = None
    if dates is not None and len(dates):
        last_date = _day(pd.to_datetime(pd.Series(dates)).max())
    future_dates = _future_dates(dates, steps)
    observed_end = _observed_end(request.workflow_id, request.model_id, request.group)
    recorded: Dict[str, Dict[str, Any]] = {}
    if observed_end is not None:
        # Only dates the run observed: never values past the as-of date.
        known = [day for day in future_dates if day <= observed_end]
        recorded = _recorded_values(
            request.workflow_id,
            date_column,
            group_column or inputs.group_col,
            request.group,
            predictors,
            known,
        )

    return ForecastInputs(
        predictors=predictors,
        date_column=date_column,
        group_column=group_column,
        group=request.group if group_column else None,
        steps=steps,
        future_dates=future_dates,
        last_date=last_date,
        last_values=last_values,
        observed_end=observed_end,
        recorded_values=recorded,
    )


@router.post("/generate", response_model=ForecastResult)
def generate_forecast(request: ForecastRequest) -> ForecastResult:
    """
    Generate h-step ahead forecasts from a fitted workflow.

    First attempts to load a joblib-persisted fitted workflow object and call
    .forecast() for true model-based forecasting. Falls back to the JSON-based
    approach using stored outputs if no pkl file is available.
    """
    # Validate workflow id (prevents path traversal into pickle/JSON loads)
    validate_safe_id(request.workflow_id, "workflow_id")
    call = resolve_forecast_arguments(request)

    # Validate frequency
    valid_freq_ids = {f.id for f in FORECAST_FREQUENCIES}
    if request.frequency not in valid_freq_ids:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid frequency '{request.frequency}'. Valid frequencies: {sorted(valid_freq_ids)}",
        )

    # Try joblib-persisted fitted object for true model-based forecasting
    pkl_result = _try_forecast_from_pkl(
        job_id=request.workflow_id,
        call=call,
        frequency=request.frequency,
        model_id=request.model_id,
        group=request.group,
        new_data=request.new_data,
        actual_data=request.actual_data,
    )
    if pkl_result is not None:
        logger.info(
            f"Generated forecast from fitted model: {pkl_result.horizon} steps ahead "
            f"(model={pkl_result.model_id}, freq={pkl_result.frequency})"
        )
        return pkl_result

    phrase = call.phrase()
    if phrase is not None:
        raise HTTPException(
            status_code=400,
            detail="horizon phrase {0!r} requires a date column".format(phrase),
        )

    if call.coverage is not None or request.actual_data or call.conf_method is not None:
        raise HTTPException(
            status_code=422,
            detail=(
                "conf_level, conf_interval, alpha, and actual_data are applied by "
                "the fitted workflow. This job has no fitted pickle, so those "
                "arguments cannot be honoured from stored JSON rows."
            ),
        )

    # Fallback: use JSON-based stored results
    results = _load_results(request.workflow_id)

    result = _build_forecast_from_results(
        results,
        horizon=call.integer_horizon() or 12,
        frequency=request.frequency,
        model_id=request.model_id,
        group=request.group,
    )

    logger.info(
        f"Generated forecast from stored results: {result.horizon} steps ahead "
        f"(model={result.model_id}, freq={result.frequency})"
    )

    return result


# Library wording for a column the future rows lack: recipe bake (step_lag,
# step_poly, step_ns), hardhat forge, raw-path engines, sklearn and pandas.
_MISSING_COLUMN_MARKERS = (
    "not found in data",
    "not found in new data",
    "not found in new_data",
    "required base columns missing",
    "missing predictor columns",
    "exogenous variable",
    "exogenous columns",
    "seen at fit time, yet now missing",
    "not in index",
    "are in the [columns]",
)

_NESTED_FIT_MODE = "Nested (per-group models)"

# Rows of the training template baked when checking which raw columns a
# prepared recipe needs. Enough for the lag and rolling windows a monthly or
# weekly series uses, small enough that one bake per column stays quick.
_BAKE_PROBE_ROWS = 200


def _as_names(value) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    try:
        return [str(item) for item in value]
    except TypeError:
        return [str(value)]


def _no_rows(new_data) -> bool:
    if new_data is None:
        return True
    try:
        return bool(getattr(new_data, "empty", False)) or len(new_data) == 0
    except TypeError:
        return False


def _quiet_bake(prepared, frame: pd.DataFrame) -> Optional[pd.DataFrame]:
    """``prepared.bake(frame)``, or None when the bake raises."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            baked = prepared.bake(frame)
    except Exception:
        return None
    return baked if isinstance(baked, pd.DataFrame) else None


class _ForecastInputs(object):
    """Raw columns the future rows of a fitted workflow may have to carry.

    ``candidates`` are the training columns, in training order, that
    ``forecast(horizon=N)`` does not build: the outcome, the date and other
    datetime columns, and a global fit's group column are left out.
    ``group_col`` is a global fit's group column (else None). ``model_reads``
    names the columns the fitted model itself reads: formulaic's
    ``required_variables`` on a hardhat Blueprint, or ``exog_vars`` kept on a
    raw-path engine's blueprint or fit data. ``recipe`` is the prepared recipe
    when the workflow has one, with its training ``template``.
    """

    def __init__(self, candidates, group_col, model_reads, outcomes, recipe, template):
        self.candidates = candidates
        self.group_col = group_col
        self.model_reads = model_reads
        self.outcomes = outcomes
        self.recipe = recipe
        self.template = template

    def needed(self, absent: List[str]) -> List[str]:
        """The columns of ``absent`` the fitted workflow cannot predict without.

        A formula fit needs the ones its model reads. A recipe fit is checked
        by baking the tail of its training template without them: a column is
        needed when the bake raises without it, or loses a column the model
        reads, or leaves such a column empty. That covers steps that rename or
        combine their inputs (``step_poly``, ``step_ns``, ``step_pca``,
        ``step_ica``, ``step_lag`` then ``step_rm``) and leaves out columns a
        step only removes (``step_rm``, a selection step). When the columns
        found one at a time do not bake together, every absent column is
        returned. When the template itself does not bake, only the columns the
        model reads as-is are returned.
        """
        direct = [column for column in absent if column in self.model_reads]
        if self.recipe is None or not absent:
            return direct
        probe = self.template.tail(_BAKE_PROBE_ROWS)
        absent = [column for column in absent if column in probe.columns]
        if not absent:
            return []
        reference = _quiet_bake(self.recipe, probe)
        if reference is None:
            return direct
        reads = [column for column in reference.columns if column in self.model_reads]
        filled = {column for column in reads if reference[column].notna().to_numpy().any()}

        def bakes_without(columns: List[str]) -> bool:
            baked = _quiet_bake(self.recipe, probe.drop(columns=columns))
            if baked is None or any(column not in baked.columns for column in reads):
                return False
            if len(reference) and not len(baked):
                return False
            return not any(
                column in filled and not baked[column].notna().to_numpy().any() for column in reads
            )

        if bakes_without(absent):
            return []
        needed = [column for column in absent if column in reads or not bakes_without([column])]
        spare = [column for column in absent if column not in needed]
        if spare and not bakes_without(spare):
            return absent
        return needed

    def lags_outcome(self) -> bool:
        """True when a history step of the recipe reads the outcome."""
        if self.recipe is None:
            return False
        from py_workflows.workflow_fit import WorkflowFit

        return any(
            WorkflowFit._recipe_lags_column(self.recipe, outcome) for outcome in self.outcomes
        )


def _forecast_inputs(wf_fit) -> _ForecastInputs:
    """Collect what ``_ForecastInputs`` needs from a fitted workflow.

    The training frame is the prepared recipe's template, or the raw
    training data of a formula fit. Without one, nothing is listed.
    """
    fit = getattr(wf_fit, "fit", None)
    blueprint = getattr(fit, "blueprint", None)
    pre = getattr(wf_fit, "pre", None)
    template = getattr(pre, "template", None)
    recipe = pre if isinstance(template, pd.DataFrame) and hasattr(pre, "bake") else None
    training = template if recipe is not None else getattr(wf_fit, "_raw_training_data", None)

    reads: set = set()
    outcomes: set = set()
    dates = {"date", getattr(wf_fit, "date_column", None), getattr(wf_fit, "date_col", None)}
    if isinstance(blueprint, dict):
        reads.update(_as_names(blueprint.get("exog_vars")))
        outcomes.update(_as_names(blueprint.get("outcome_name")))
        dates.add(blueprint.get("date_col"))
    else:
        spec = getattr(blueprint, "model_spec", None)
        reads.update(_as_names(getattr(spec, "required_variables", None)))
        roles = getattr(blueprint, "roles", None) or {}
        outcomes.update(_as_names(roles.get("outcome")))
    fit_data = getattr(fit, "fit_data", None)
    if isinstance(fit_data, dict):
        reads.update(_as_names(fit_data.get("exog_vars")))
    outcome_column = getattr(wf_fit, "_forecast_outcome_column", None)
    if callable(outcome_column):
        try:
            outcome = outcome_column()
        except Exception:
            outcome = None
        # A multivariate outcome reads "y1 + y2".
        outcomes.update(part.strip() for part in str(outcome or "").split("+") if part.strip())
    reads -= outcomes

    group_col = (
        getattr(wf_fit, "group_col", None) if getattr(wf_fit, "is_global_fit", False) else None
    )
    if not isinstance(training, pd.DataFrame):
        return _ForecastInputs([], None, reads, outcomes, None, None)
    candidates = [
        column
        for column in training.columns
        if column not in outcomes
        and column not in dates
        and column != group_col
        and not pd.api.types.is_datetime64_any_dtype(training[column])
    ]
    if group_col not in training.columns:
        group_col = None
    return _ForecastInputs(candidates, group_col, reads, outcomes, recipe, training)


def _observed(values: pd.Series) -> pd.Series:
    """Values that are neither null nor a blank string (a CSV's empty cell)."""
    observed = values.notna()
    if not pd.api.types.is_numeric_dtype(values):
        observed &= ~values.astype(str).str.strip().eq("")
    return observed


def _outcome_supplied(new_data, outcomes) -> bool:
    """True when the future rows carry observed values of every outcome."""
    if _no_rows(new_data) or not outcomes:
        return False
    return all(
        outcome in new_data.columns and _observed(new_data[outcome]).to_numpy().any()
        for outcome in outcomes
    )


def _nested_fit_message(inputs: _ForecastInputs, predictors: List[str]) -> str:
    """Remediation for a global fit whose recipe lags the outcome."""
    group = inputs.group_col
    outcome = ", ".join(sorted(inputs.outcomes))
    then = " from a horizon"
    if predictors:
        then = (
            ", then supply each series' future rows with the date and future values of "
            + ", ".join(predictors)
        )
    return (
        f"This model was fit globally across {group} groups and its recipe builds "
        f"lag features from {outcome}. Future rows carry no {outcome} values for "
        "those lags, and a global fit cannot fill them in series by series. Refit "
        f"with the {_NESTED_FIT_MODE} fit mode to forecast each series{then}."
    )


def _missing_inputs_message(
    inputs: _ForecastInputs,
    predictors: List[str],
    group_missing: bool,
    horizon_only: bool,
    date_col: Optional[str],
) -> Optional[str]:
    """Remediation text for future rows that lack raw columns the fit needs."""
    group = inputs.group_col
    if horizon_only and predictors:
        return check_exog_forecast_feasibility(
            predictors, date_col, None, group_col=group if group_missing else None
        )
    if horizon_only and group_missing:
        return (
            f"This model was fit globally across {group} groups and reads the {group} "
            "column, but a forecast from a horizon alone builds its future rows from "
            f"dates, so they carry no {group} value. Supply future rows with the date and "
            f"{group} of each row, or refit with the {_NESTED_FIT_MODE} fit mode "
            "to forecast each series from a horizon."
        )
    if predictors:
        group_clause = f", and the {group} column it was fit across" if group_missing else ""
        return (
            "The future rows lack exogenous predictors this model reads: "
            f"{', '.join(predictors)}{group_clause}. Add a column for each, with a value "
            "in every future row, and generate again."
        )
    if group_missing:
        return (
            f"The future rows have no {group} column. This model was fit "
            f"globally across {group} groups and reads {group}, so each future row needs "
            f"its {group} value."
        )
    return None


def _future_rows_message(wf_fit, new_data, named: Optional[List[str]] = None) -> Optional[str]:
    """Remediation when the future rows lack raw columns ``wf_fit`` needs.

    Without ``named``, the columns come from ``_ForecastInputs.needed`` over
    the candidates the future rows do not carry. With ``named`` (columns a
    library error reported missing), those are used instead. None means
    nothing is missing. A global fit whose recipe lags the outcome gets the
    Nested fit mode guidance unless the rows carry observed outcomes.
    """
    inputs = _forecast_inputs(wf_fit)
    group = inputs.group_col
    # A global fit's history stacks every group, so the lags of its outcome
    # cannot be carried forward from one series' future rows. Whatever columns
    # the rows carry, only observed outcomes would let it forecast.
    if (
        group is not None
        and not _outcome_supplied(new_data, inputs.outcomes)
        and inputs.lags_outcome()
    ):
        reads = [column for column in inputs.needed(list(inputs.candidates)) if column != group]
        return _nested_fit_message(inputs, reads)
    supplied = set() if _no_rows(new_data) else set(new_data.columns)
    group_absent = group is not None and group not in supplied
    if named is None:
        absent = [column for column in inputs.candidates if column not in supplied]
        needed = inputs.needed(absent + ([group] if group_absent else []))
    else:
        needed = [
            column
            for column in inputs.candidates + ([group] if group else [])
            if column in named and column not in supplied
        ]
    predictors = [column for column in needed if column != group]
    group_missing = group_absent and group in needed
    date_col = getattr(wf_fit, "date_column", None) or getattr(wf_fit, "date_col", None)
    return _missing_inputs_message(inputs, predictors, group_missing, _no_rows(new_data), date_col)


def _raise_if_exog_missing(wf_fit, new_data=None, call: Optional[_ForecastCall] = None) -> None:
    """Raise a 422 HTTPException with remediation instructions when the
    future rows lack raw columns the fitted workflow needs.

    With no new_data every needed column is missing; with new_data only the
    absent ones are, and the message names those. The columns are the
    exogenous predictors the model or its recipe reads, and a global fit's
    group column (``_future_rows_message``). Silently returns when nothing is
    missing (autoregressive or date-feature models, or complete new_data).

    When ``call`` carries a horizon phrase, the phrase is resolved against the
    training dates first, so an unsupported phrase is still reported as a 400
    before the 422, in the same order ``WorkflowFit.forecast`` checks them.
    """
    msg = _future_rows_message(wf_fit, new_data)
    if not msg:
        return
    if call is not None and call.phrase() is not None:
        try:
            resolve_horizon(
                call.horizon,
                call.h,
                None,
                infer_from_new_data=False,
                dates=_training_dates(wf_fit),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    raise HTTPException(status_code=422, detail=msg)


def _columns_named_in(text: str, columns: List[str]) -> List[str]:
    """Columns that appear as whole names in ``text``."""
    return [
        column
        for column in columns
        if re.search(r"(?<![\w.])" + re.escape(str(column)) + r"(?![\w.])", text)
    ]


def _forecast_with_input_guidance(wf_fit, call: _ForecastCall, new_data_df, actual_df):
    """Forecast, answering a missing raw column with the 422 guidance.

    ``_raise_if_exog_missing`` runs first. If the library still fails on a
    column the future rows lack (a step or engine the preflight cannot see
    through), the training columns its message names become the same 422.
    Any other failure is re-raised unchanged.
    """
    _raise_if_exog_missing(wf_fit, new_data=new_data_df, call=call)
    try:
        return _call_forecast(wf_fit, call, new_data_df, actual_df)
    except Exception as exc:
        if isinstance(exc, HTTPException) and exc.status_code != 400:
            raise
        detail = str(exc.detail if isinstance(exc, HTTPException) else exc)
        if not any(marker in detail.lower() for marker in _MISSING_COLUMN_MARKERS):
            raise
        inputs = _forecast_inputs(wf_fit)
        named = _columns_named_in(
            detail, inputs.candidates + ([inputs.group_col] if inputs.group_col else [])
        )
        msg = _future_rows_message(wf_fit, new_data_df, named=named) if named else None
        if not msg:
            raise
        raise HTTPException(status_code=422, detail=msg) from exc


def _try_forecast_from_pkl(
    job_id: str,
    call: _ForecastCall,
    frequency: str,
    model_id: Optional[str] = None,
    group: Optional[str] = None,
    new_data: Optional[List[Dict[str, Any]]] = None,
    actual_data: Optional[List[Dict[str, Any]]] = None,
) -> Optional[ForecastResult]:
    """
    Attempt to load a joblib-persisted fitted workflow and call .forecast().

    Returns ForecastResult if successful, None if pkl doesn't exist or forecast fails.
    """
    validate_safe_id(job_id, "workflow_id")
    pkl_path = settings.RESULTS_DIR / f"{job_id}_fitted.pkl"
    validate_path_within_directory(pkl_path, settings.RESULTS_DIR)
    if not pkl_path.exists():
        return None

    requested_model_id = model_id
    try:
        fitted_obj = joblib.load(pkl_path)

        new_data_df = _coerce_date_columns(_records_frame(new_data, "new_data"))
        actual_df = _coerce_date_columns(_records_frame(actual_data, "actual_data"))

        # Call forecast on the fitted object. WorkflowFit.forecast infers
        # the date frequency from the training index; `frequency` is returned
        # on the response for the dashboard date axis.
        forecast_df = None
        if hasattr(fitted_obj, "forecast"):
            forecast_df = _forecast_with_input_guidance(fitted_obj, call, new_data_df, actual_df)
        elif isinstance(fitted_obj, dict):
            # May be a dict of wflow_id -> fitted workflow. Nested fits are
            # stored as "{wf_id}__{group}" composite keys (ultrareview FEAT-RECON).
            target_id = _select_fitted_key(fitted_obj, model_id, group)
            if target_id is not None:
                wf_fit = fitted_obj[target_id]
                if hasattr(wf_fit, "forecast"):
                    forecast_new = new_data_df
                    # Filter new_data to the selected group when a group column is present
                    if forecast_new is not None and group is not None and len(forecast_new) > 0:
                        group_cols = [
                            c
                            for c in forecast_new.columns
                            if c.lower() in ("group", "id", "series", "store", "sku")
                            or "group" in c.lower()
                        ]
                        for gc in group_cols:
                            if group in set(forecast_new[gc].astype(str)):
                                forecast_new = forecast_new[
                                    forecast_new[gc].astype(str) == str(group)
                                ].copy()
                                break
                    forecast_df = _forecast_with_input_guidance(
                        wf_fit, call, forecast_new, actual_df
                    )
                    model_id = target_id
            elif model_id and group:
                # Composite key missing — surface available groups for this model.
                base_id = _persisted_model_id(fitted_obj, model_id)
                available = [
                    k.split("__", 1)[1] for k in fitted_obj if k.startswith(f"{base_id}__")
                ]
                if available:
                    raise HTTPException(
                        status_code=404,
                        detail=(
                            f"No fitted workflow for model '{model_id}' group '{group}'. "
                            f"Available groups: {available}"
                        ),
                    )

        if forecast_df is None or len(forecast_df) == 0:
            return None

        forecast_df, reference_df = _split_keyed_forecast(forecast_df)

        # Extract forecast columns
        date_col = _column(forecast_df, ("date", ".date", "ds"))
        pred_col = _column(forecast_df, (".pred", "prediction", "forecast", "yhat"))
        lower_col = _column(forecast_df, (".pred_lower", "lower", "yhat_lower"))
        upper_col = _column(forecast_df, (".pred_upper", "upper", "yhat_upper"))

        if pred_col is None:
            for col in forecast_df.columns:
                if pd.api.types.is_numeric_dtype(forecast_df[col]):
                    pred_col = col
                    break

        if pred_col is None:
            return None

        predictions = _numeric_series(forecast_df, pred_col)
        dates = _date_series(forecast_df, date_col)
        lower = _numeric_series(forecast_df, lower_col)
        upper = _numeric_series(forecast_df, upper_col)

        reference_dates = None
        reference_values = None
        if reference_df is not None:
            ref_date_col = _column(reference_df, ("date", ".date", "ds"))
            ref_value_col = _column(reference_df, (".pred", "prediction", "y", "actual"))
            if ref_value_col is None:
                for col in reference_df.columns:
                    if col != ".key" and pd.api.types.is_numeric_dtype(reference_df[col]):
                        ref_value_col = col
                        break
            reference_dates = _date_series(reference_df, ref_date_col)
            reference_values = _numeric_series(reference_df, ref_value_col) or None

        # Also load historical data for context
        historical_dates = None
        historical_values = None
        origin = None
        observed_end = None
        try:
            json_results = _load_results(job_id)
            origin = as_of_date_from_results(json_results)
            outputs = json_results.get("outputs", [])
            if outputs:
                hist_dates, hist_values = _history_from_outputs(outputs, requested_model_id, group)
                if hist_dates:
                    historical_dates, historical_values, origin = cap_history_at_as_of(
                        hist_dates, hist_values, origin
                    )
                    observed_end = _last_day(historical_dates)
                    historical_dates = historical_dates[-60:] or None
                    historical_values = historical_values[-60:] or None
        except Exception:
            origin = None

        used_fit = _select_fitted(fitted_obj, requested_model_id, group)
        outcome = ", ".join(sorted(_forecast_inputs(used_fit).outcomes)) or None

        return ForecastResult(
            dates=dates,
            predictions=[float(p) for p in predictions],
            lower=[float(x) for x in lower] if len(lower) == len(predictions) else None,
            upper=[float(x) for x in upper] if len(upper) == len(predictions) else None,
            model_id=model_id or "fitted_model",
            horizon=len(predictions),
            frequency=_resolved_frequency(
                frequency, dates if len(dates) >= 3 else _training_dates(used_fit)
            ),
            historical_dates=historical_dates,
            historical_values=historical_values,
            method="model_forecast",
            is_real=True,
            coverage=call.coverage,
            reference_dates=reference_dates,
            reference_values=reference_values,
            origin=origin,
            outcome=outcome,
            fitted_end=_last_day(_training_dates(used_fit)),
            observed_end=observed_end,
        )

    except HTTPException:
        # Actionable diagnostics (e.g. exog-missing) must reach the caller.
        raise
    except Exception as e:
        logger.debug(f"Could not forecast from pkl for {job_id}: {e}")
        return None
