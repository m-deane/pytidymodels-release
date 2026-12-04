"""modeltime-style calibrate, forecast, and accuracy table.

A fitted workflow is calibrated on a holdout. That calibration stores the
out-of-sample actuals, predictions, and residuals. Those residuals set the
forecast intervals, and the same actuals and predictions fill the accuracy
table.

This is the timeseries-01 table. It does not replace ``WorkflowFit.forecast``.

Interval and metric definitions follow modeltime's calls into yardstick and
``stats::qnorm`` / ``stats::sd``:

* ``conformal_default`` concatenates the residuals with their negation, takes
  the sample standard deviation (divisor ``n - 1``), and centers a normal
  interval on each prediction.
* ``conformal_split`` adds and subtracts the ``ceiling(conf_interval * n)``
  order statistic of the absolute residuals (1-based, as in R).
* Accuracy columns are mae, mape, mase, smape, rmse, and rsq. mape and smape
  are on the percentage scale. rsq is the squared correlation. mase divides
  by the seasonal-naive MAE of the holdout actuals (``m=1`` unless changed).
  modeltime does not pass an in-sample training MAE into yardstick, so the
  holdout series is the scaler.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.stats import norm

MetricFn = Callable[..., float]
MetricSpec = Union[str, MetricFn]

_DEFAULT_METRICS: Tuple[str, ...] = ("mae", "mape", "mase", "smape", "rmse", "rsq")
_CONF_METHODS = ("conformal_default", "conformal_split")


@dataclass(frozen=True)
class _Entry:
    model_id: int
    model_desc: str
    model: Any
    sample_type: Optional[str] = None
    calibration_data: Optional[pd.DataFrame] = None
    calibration_source: Optional[pd.DataFrame] = None
    id_column: Optional[str] = None


@dataclass(frozen=True)
class ForecastTable:
    """One row per fitted model, plus calibration once ``calibrate`` has run.

    ``forecast`` and ``accuracy`` read that calibration. Both return a new
    frame. ``calibrate`` returns a new table.
    """

    entries: Tuple[_Entry, ...]

    def __post_init__(self) -> None:
        if len(self.entries) == 0:
            raise ValueError("forecast_table requires at least one fitted model")

    @property
    def is_calibrated(self) -> bool:
        """True when every model has out-of-sample calibration rows."""
        return all(entry.calibration_data is not None for entry in self.entries)

    def calibration_data(self, model_id: int = 1) -> pd.DataFrame:
        """Copy of one model's calibration frame.

        Columns are the date, ``.actual``, ``.prediction``, ``.residuals``,
        and the id column when ``calibrate(id=)`` was set.
        """
        entry = self._entry(model_id)
        if entry.calibration_data is None:
            raise ValueError(
                "model {0} is not calibrated. Call calibrate(new_data=) first.".format(model_id)
            )
        return entry.calibration_data.copy()

    def calibrate(
        self,
        new_data: pd.DataFrame,
        id: Optional[str] = None,
        quiet: bool = True,
    ) -> "ForecastTable":
        """Predict ``new_data`` and store actuals, predictions, and residuals.

        Residuals are actual minus prediction. A previous calibration on this
        table is replaced. ``id`` is the panel identifier column and is stored
        on the calibration frame for ``accuracy(acc_by_id=True)`` and
        ``forecast(conf_by_id=True)``.
        """
        if new_data is None or not isinstance(new_data, pd.DataFrame):
            raise ValueError("new_data must be a DataFrame of holdout rows")
        if len(new_data) == 0:
            raise ValueError("new_data must contain at least one holdout row")
        if id is not None and (not isinstance(id, str) or id not in new_data.columns):
            raise ValueError("id must be the name of a column in new_data")

        source = new_data.copy()
        updated = []
        failures = 0
        last_error: Optional[BaseException] = None
        for entry in self.entries:
            try:
                updated.append(_calibrate_entry(entry, source, id))
            except Exception as exc:
                failures += 1
                last_error = exc
                if not quiet:
                    raise
                warnings.warn(
                    "model {0} ({1}) failed during calibration: {2}".format(
                        entry.model_id, entry.model_desc, exc
                    ),
                    UserWarning,
                    stacklevel=2,
                )
                updated.append(
                    _Entry(
                        model_id=entry.model_id,
                        model_desc=entry.model_desc,
                        model=entry.model,
                    )
                )
        if failures == len(self.entries):
            raise ValueError(
                "every model failed during calibration. {0}".format(last_error)
            ) from last_error
        return ForecastTable(entries=tuple(updated))

    def forecast(
        self,
        new_data: Optional[pd.DataFrame] = None,
        h: Optional[int] = None,
        actual_data: Optional[pd.DataFrame] = None,
        conf_interval: float = 0.95,
        conf_by_id: bool = False,
        conf_method: str = "conformal_default",
        keep_data: bool = False,
        arrange_index: bool = False,
    ) -> pd.DataFrame:
        """Point forecasts, optional actual rows, and calibration intervals.

        ``new_data`` is the future frame. When it is omitted and the table is
        calibrated, the holdout used for calibration is forecast. ``h`` extends
        that holdout (or ``actual_data`` when the table is not calibrated) by
        ``h`` dates. Pass ``new_data`` when the model needs future regressors.

        Interval columns are present only after calibration. Actual rows carry
        missing intervals. With more than one model the actual block is bound
        once.
        """
        if h is not None and new_data is not None:
            raise ValueError("pass new_data or h, not both")
        if conf_method not in _CONF_METHODS:
            raise ValueError(
                "conf_method must be one of {0}, got {1!r}".format(_CONF_METHODS, conf_method)
            )
        if self.is_calibrated:
            _require_coverage(conf_interval)

        target = _resolve_target(self, new_data, h, actual_data)
        pieces = []
        actual_block = None
        id_column = _shared_id(self.entries)
        if conf_by_id and id_column is None:
            warnings.warn(
                "conf_by_id is set but calibrate(id=) was not used. "
                "A single interval per model is being returned.",
                UserWarning,
                stacklevel=2,
            )
            conf_by_id = False
        for index, entry in enumerate(self.entries):
            block = _prediction_block(entry, target, self.is_calibrated, conf_by_id, id_column)
            if self.is_calibrated and entry.calibration_data is not None:
                block = _attach_intervals(
                    block,
                    entry,
                    conf_interval,
                    conf_method,
                    conf_by_id and id_column is not None,
                    id_column,
                )
            elif self.is_calibrated:
                block[".conf_lo"] = np.nan
                block[".conf_hi"] = np.nan
            if actual_data is not None and index == 0:
                actual_block = _actual_block(
                    entry,
                    actual_data,
                    with_intervals=self.is_calibrated,
                    id_column=id_column if conf_by_id else None,
                )
            pieces.append(block)

        frames = pieces if actual_block is None else [actual_block, *pieces]
        out = pd.concat(frames, ignore_index=True)
        if keep_data:
            out = _keep_source_columns(out, target, actual_data)
        elif conf_by_id and id_column is not None and id_column not in out.columns:
            out = _keep_source_columns(out, target, actual_data, columns=[id_column])
        if self.is_calibrated:
            out = _column_order(
                out, with_intervals=True, id_column=id_column if conf_by_id else None
            )
        else:
            out = _column_order(out, with_intervals=False, id_column=None)
        if arrange_index:
            out = _arrange(out)
        out.attrs["conf_interval"] = conf_interval if self.is_calibrated else None
        out.attrs["conf_method"] = conf_method
        out.attrs["conf_by_id"] = bool(conf_by_id)
        return out

    def accuracy(
        self,
        new_data: Optional[pd.DataFrame] = None,
        metric_set: Optional[Sequence[MetricSpec]] = None,
        acc_by_id: bool = False,
        quiet: bool = True,
        m: int = 1,
        id: Optional[str] = None,
    ) -> pd.DataFrame:
        """Accuracy of the calibration predictions against the holdout actuals.

        ``new_data`` recalibrates a copy of the table for this call. The
        receiver is unchanged. ``acc_by_id`` returns one row per model per id.
        ``m`` is the seasonal lag inside mase.
        """
        table = self
        if new_data is not None:
            table = self.calibrate(
                new_data, id=id if id is not None else _shared_id(self.entries), quiet=quiet
            )
        elif not any(entry.calibration_data is not None for entry in self.entries):
            raise ValueError(
                "Forecast table must be calibrated (see calibrate()) or include new_data."
            )
        metrics = _resolve_metrics(metric_set)
        rows = []
        for entry in table.entries:
            rows.extend(_accuracy_rows(entry, metrics, acc_by_id, m))
        if not rows:
            raise ValueError("accuracy produced no rows")
        return pd.DataFrame(rows)

    def _entry(self, model_id: int) -> _Entry:
        for entry in self.entries:
            if entry.model_id == model_id:
                return entry
        raise ValueError("model_id {0} is not in this forecast table".format(model_id))


def forecast_table(*models: Any, descriptions: Optional[Sequence[str]] = None) -> ForecastTable:
    """Build a forecast table from fitted models.

    Each model is a fitted workflow or another object whose ``predict`` returns
    a ``.pred`` column. ``descriptions`` replaces the default label, which is
    the uppercase model type (for example ``LINEAR_REG``).
    """
    if len(models) == 0:
        raise ValueError("forecast_table requires at least one fitted model")
    if descriptions is not None and len(descriptions) != len(models):
        raise ValueError(
            "descriptions has length {0}; expected {1}".format(len(descriptions), len(models))
        )
    entries = []
    for index, model in enumerate(models, start=1):
        if isinstance(model, ForecastTable):
            raise TypeError("pass fitted models to forecast_table(), not a ForecastTable")
        label = descriptions[index - 1] if descriptions is not None else _describe(model)
        entries.append(_Entry(model_id=index, model_desc=str(label), model=model))
    return ForecastTable(entries=tuple(entries))


def _describe(model: Any) -> str:
    spec = getattr(getattr(model, "fit", None), "spec", None)
    if spec is None:
        spec = getattr(model, "spec", None)
    model_type = getattr(spec, "model_type", None)
    if not model_type:
        return type(model).__name__.upper()
    return str(model_type).upper()


def _outcome_name(model: Any, data: pd.DataFrame) -> str:
    formula = getattr(model, "formula", None)
    if not isinstance(formula, str):
        workflow = getattr(model, "workflow", None)
        candidate = getattr(workflow, "preprocessor", None) if workflow is not None else None
        formula = candidate if isinstance(candidate, str) else None
    if isinstance(formula, str) and "~" in formula:
        lhs = formula.split("~", 1)[0].strip()
        if lhs and lhs not in {".", "1"} and lhs in data.columns:
            return lhs
    for name in ("y", "target", "outcome", "value"):
        if name in data.columns and pd.api.types.is_numeric_dtype(data[name]):
            return name
    raise ValueError(
        "could not find the outcome column on the holdout. Fit with a formula such as 'y ~ x'."
    )


def _index_column(data: pd.DataFrame) -> str:
    for column in data.columns:
        name = str(column)
        if pd.api.types.is_datetime64_any_dtype(data[name]):
            return name
    for name in ("date", ".index", "index"):
        if name in data.columns:
            return name
    raise ValueError("forecast table requires a date column on new_data")


def _predict_values(model: Any, data: pd.DataFrame) -> np.ndarray:
    try:
        predicted = model.predict(data)
    except TypeError:
        predicted = model.predict(new_data=data)
    if isinstance(predicted, pd.DataFrame):
        if ".pred" not in predicted.columns:
            raise ValueError("predict() must return a DataFrame with a .pred column")
        values = predicted[".pred"].to_numpy(dtype=float)
    elif isinstance(predicted, pd.Series):
        values = predicted.to_numpy(dtype=float)
    else:
        values = np.asarray(predicted, dtype=float).reshape(-1)
    if len(values) != len(data):
        raise ValueError(
            "predict() returned {0} rows for {1} input rows".format(len(values), len(data))
        )
    return np.asarray(values, dtype=float)


def _calibrate_entry(entry: _Entry, new_data: pd.DataFrame, id_column: Optional[str]) -> _Entry:
    outcome = _outcome_name(entry.model, new_data)
    index_column = _index_column(new_data)
    actual = new_data[outcome].to_numpy(dtype=float)
    predicted = _predict_values(entry.model, new_data)
    frame = pd.DataFrame(
        {
            index_column: new_data[index_column].to_numpy(),
            ".actual": actual,
            ".prediction": predicted,
            ".residuals": actual - predicted,
        }
    )
    if id_column is not None:
        frame[id_column] = new_data[id_column].to_numpy()
    return _Entry(
        model_id=entry.model_id,
        model_desc=entry.model_desc,
        model=entry.model,
        sample_type="Test",
        calibration_data=frame,
        calibration_source=new_data.copy(),
        id_column=id_column,
    )


def _shared_id(entries: Sequence[_Entry]) -> Optional[str]:
    ids = {entry.id_column for entry in entries if entry.id_column}
    if len(ids) == 1:
        return next(iter(ids))
    return None


def _require_coverage(conf_interval: float) -> None:
    if isinstance(conf_interval, bool) or not isinstance(conf_interval, (int, float)):
        raise ValueError("conf_interval must be a coverage between 0 and 1")
    if not 0.0 < float(conf_interval) < 1.0:
        raise ValueError("conf_interval must be between 0 and 1, got {0}".format(conf_interval))


def _resolve_target(
    table: ForecastTable,
    new_data: Optional[pd.DataFrame],
    h: Optional[int],
    actual_data: Optional[pd.DataFrame],
) -> pd.DataFrame:
    if h is not None:
        if isinstance(h, bool) or not isinstance(h, (int, np.integer)) or int(h) <= 0:
            raise ValueError("h must be a positive integer, got {0!r}".format(h))
        source = _extension_source(table, actual_data)
        return _future_frame(source, int(h))
    if new_data is not None:
        if len(new_data) == 0:
            raise ValueError("new_data must contain at least one row")
        return new_data.copy()
    calibrated = next(
        (
            entry.calibration_source
            for entry in table.entries
            if entry.calibration_source is not None
        ),
        None,
    )
    if calibrated is not None:
        return calibrated.copy()
    if actual_data is not None:
        return actual_data.copy()
    raise ValueError("Forecast requires new_data, calibration data, or actual_data.")


def _extension_source(table: ForecastTable, actual_data: Optional[pd.DataFrame]) -> pd.DataFrame:
    for entry in table.entries:
        if entry.calibration_source is not None:
            return entry.calibration_source
    if actual_data is not None:
        return actual_data
    raise ValueError("h requires calibration data or actual_data to extend")


def _future_frame(source: pd.DataFrame, h: int) -> pd.DataFrame:
    index_column = _index_column(source)
    index = pd.to_datetime(source[index_column])
    if index.isna().any():
        raise ValueError("h requires a complete date column")
    freq = None
    try:
        freq = pd.infer_freq(index)
    except (ValueError, TypeError):
        freq = None
    last = index.iloc[-1]
    if freq is None:
        if len(index) < 2:
            raise ValueError("h requires a date frequency")
        step = index.diff().dropna().iloc[-1]
        future_index = pd.to_datetime([last + step * step_index for step_index in range(1, h + 1)])
    else:
        future_index = pd.date_range(last, periods=h + 1, freq=freq)[1:]
    frame = pd.DataFrame({index_column: future_index})
    for column in source.columns:
        if column == index_column:
            continue
        frame[column] = np.nan
    return frame


def _prediction_block(
    entry: _Entry,
    target: pd.DataFrame,
    with_intervals: bool,
    conf_by_id: bool,
    id_column: Optional[str],
) -> pd.DataFrame:
    index_column = _index_column(target)
    try:
        values = _predict_values(entry.model, target)
    except Exception as exc:
        raise ValueError(
            "Problem occurred during prediction. Most likely cause is missing external "
            "regressors. Pass new_data with every column the model needs. {0}".format(exc)
        ) from exc
    block = pd.DataFrame(
        {
            ".model_id": pd.array([entry.model_id] * len(target), dtype="Int64"),
            ".model_desc": entry.model_desc,
            ".key": "prediction",
            ".index": target[index_column].to_numpy(),
            ".value": values,
        }
    )
    if conf_by_id and id_column is not None and id_column in target.columns:
        block[id_column] = target[id_column].to_numpy()
    if with_intervals:
        block[".conf_lo"] = np.nan
        block[".conf_hi"] = np.nan
    return block


def _actual_block(
    entry: _Entry,
    actual_data: pd.DataFrame,
    with_intervals: bool,
    id_column: Optional[str],
) -> pd.DataFrame:
    outcome = _outcome_name(entry.model, actual_data)
    index_column = _index_column(actual_data)
    block = pd.DataFrame(
        {
            ".model_id": pd.array([pd.NA] * len(actual_data), dtype="Int64"),
            ".model_desc": "ACTUAL",
            ".key": "actual",
            ".index": actual_data[index_column].to_numpy(),
            ".value": actual_data[outcome].to_numpy(dtype=float),
        }
    )
    if id_column is not None and id_column in actual_data.columns:
        block[id_column] = actual_data[id_column].to_numpy()
    if with_intervals:
        block[".conf_lo"] = np.nan
        block[".conf_hi"] = np.nan
    return block


def _attach_intervals(
    block: pd.DataFrame,
    entry: _Entry,
    conf_interval: float,
    conf_method: str,
    conf_by_id: bool,
    id_column: Optional[str],
) -> pd.DataFrame:
    calibration = entry.calibration_data
    if calibration is None:
        return block
    values = block[".value"].to_numpy(dtype=float)
    if conf_by_id and id_column is not None and id_column in block.columns:
        lower = np.full(len(block), np.nan)
        upper = np.full(len(block), np.nan)
        grouped = calibration.groupby(id_column, sort=False)
        offsets: Dict[Any, Optional[Tuple[float, float]]] = {}
        for key, group in grouped:
            offsets[key] = _interval_offsets(
                group[".residuals"].to_numpy(dtype=float), conf_method, conf_interval
            )
        for row_index, key in enumerate(block[id_column].to_numpy()):
            pair = offsets.get(key)
            if pair is None:
                continue
            lower[row_index] = values[row_index] + pair[0]
            upper[row_index] = values[row_index] + pair[1]
        block = block.copy()
        block[".conf_lo"] = lower
        block[".conf_hi"] = upper
        return block
    lower, upper = _interval_bounds(
        values, calibration[".residuals"].to_numpy(dtype=float), conf_method, conf_interval
    )
    block = block.copy()
    block[".conf_lo"] = lower
    block[".conf_hi"] = upper
    return block


def _interval_offsets(
    residuals: np.ndarray,
    conf_method: str,
    conf_interval: float,
) -> Optional[Tuple[float, float]]:
    """Offsets added to a point forecast. None when the residual set is empty."""
    clean = residuals[np.isfinite(residuals)]
    if len(clean) == 0:
        return None
    if conf_method == "conformal_default":
        doubled = np.concatenate([clean, -clean])
        scale = float(np.std(doubled, ddof=1))
        z = float(norm.ppf(0.5 + conf_interval / 2.0))
        return -z * scale, z * scale
    ordered = np.sort(np.abs(clean))
    quantile_index = int(math.ceil(conf_interval * len(ordered)))
    if quantile_index < 1 or quantile_index > len(ordered):
        return None
    half_width = float(ordered[quantile_index - 1])
    return -half_width, half_width


def _interval_bounds(
    values: np.ndarray,
    residuals: np.ndarray,
    conf_method: str,
    conf_interval: float,
) -> Tuple[np.ndarray, np.ndarray]:
    offsets = _interval_offsets(residuals, conf_method, conf_interval)
    if offsets is None:
        missing = np.full(len(values), np.nan)
        return missing, missing.copy()
    return values + offsets[0], values + offsets[1]


def _keep_source_columns(
    frame: pd.DataFrame,
    target: pd.DataFrame,
    actual_data: Optional[pd.DataFrame],
    columns: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    pieces = []
    actual_rows = frame[".key"].eq("actual")
    if actual_data is not None and bool(actual_rows.any()):
        pieces.append(_bind_extra(frame.loc[actual_rows], actual_data, columns))
    prediction_rows = frame[".key"].eq("prediction")
    if bool(prediction_rows.any()):
        pieces.append(_bind_extra(frame.loc[prediction_rows], target, columns))
    if not pieces:
        return frame
    return pd.concat(pieces, ignore_index=True)


def _bind_extra(
    block: pd.DataFrame,
    source: pd.DataFrame,
    columns: Optional[Sequence[str]],
) -> pd.DataFrame:
    chosen = (
        list(source.columns)
        if columns is None
        else [column for column in columns if column in source.columns]
    )
    extra_names = [column for column in chosen if column not in block.columns]
    if not extra_names:
        return block.reset_index(drop=True)
    n_models = len(block) // len(source) if len(source) and len(block) % len(source) == 0 else None
    if n_models is None:
        raise ValueError(
            "keep_data could not align {0} forecast rows with {1} source rows".format(
                len(block), len(source)
            )
        )
    repeated = pd.concat([source.loc[:, extra_names]] * n_models, ignore_index=True)
    return pd.concat([block.reset_index(drop=True), repeated], axis=1)


def _column_order(
    frame: pd.DataFrame,
    with_intervals: bool,
    id_column: Optional[str],
) -> pd.DataFrame:
    leading = [".model_id", ".model_desc", ".key", ".index", ".value"]
    if with_intervals:
        leading.extend([".conf_lo", ".conf_hi"])
    if id_column is not None and id_column in frame.columns:
        leading.append(id_column)
    remainder = [column for column in frame.columns if column not in leading]
    return frame.loc[:, leading + remainder].reset_index(drop=True)


def _arrange(frame: pd.DataFrame) -> pd.DataFrame:
    key_order = frame[".key"].map({"actual": 0, "prediction": 1})
    model_order = frame[".model_id"].astype("float")
    ordered = frame.assign(_key=key_order, _id=model_order)
    ordered = ordered.sort_values(["_key", "_id", ".index"], kind="mergesort")
    return ordered.drop(columns=["_key", "_id"]).reset_index(drop=True)


def _mae(actual: np.ndarray, predicted: np.ndarray, m: int = 1) -> float:
    del m
    return float(np.mean(np.abs(actual - predicted)))


def _rmse(actual: np.ndarray, predicted: np.ndarray, m: int = 1) -> float:
    del m
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def _mape(actual: np.ndarray, predicted: np.ndarray, m: int = 1) -> float:
    del m
    return float(np.mean(np.abs((actual - predicted) / actual)) * 100.0)


def _smape(actual: np.ndarray, predicted: np.ndarray, m: int = 1) -> float:
    del m
    denom = (np.abs(actual) + np.abs(predicted)) / 2.0
    return float(np.mean(np.abs(predicted - actual) / denom) * 100.0)


def _mase(actual: np.ndarray, predicted: np.ndarray, m: int = 1) -> float:
    if m < 1 or len(actual) <= m:
        return float("nan")
    lagged = np.empty(len(actual), dtype=float)
    lagged[:m] = np.nan
    lagged[m:] = actual[:-m]
    scale = float(np.nanmean(np.abs(actual - lagged)))
    if not np.isfinite(scale) or scale == 0.0:
        return float("nan")
    return float(np.mean(np.abs(actual - predicted) / scale))


def _rsq(actual: np.ndarray, predicted: np.ndarray, m: int = 1) -> float:
    del m
    if len(actual) < 2 or np.std(actual) == 0.0 or np.std(predicted) == 0.0:
        return float("nan")
    correlation = float(np.corrcoef(actual, predicted)[0, 1])
    return correlation**2


_METRIC_FUNCS: Mapping[str, MetricFn] = {
    "mae": _mae,
    "mape": _mape,
    "mase": _mase,
    "smape": _smape,
    "rmse": _rmse,
    "rsq": _rsq,
}


def _resolve_metrics(metric_set: Optional[Sequence[MetricSpec]]) -> Sequence[Tuple[str, MetricFn]]:
    if metric_set is None:
        return tuple((name, _METRIC_FUNCS[name]) for name in _DEFAULT_METRICS)
    resolved = []
    for spec in metric_set:
        if isinstance(spec, str):
            if spec not in _METRIC_FUNCS:
                raise ValueError(
                    "unknown metric {0!r}. Choose from {1}.".format(spec, tuple(_METRIC_FUNCS))
                )
            resolved.append((spec, _METRIC_FUNCS[spec]))
        elif callable(spec):
            resolved.append((getattr(spec, "__name__", "metric"), spec))
        else:
            raise TypeError("metric_set entries must be metric names or callables")
    if not resolved:
        raise ValueError("metric_set must contain at least one metric")
    return tuple(resolved)


def _finite_pair(actual: np.ndarray, predicted: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mask = np.isfinite(actual) & np.isfinite(predicted)
    return actual[mask], predicted[mask]


def _score_metrics(
    metrics: Sequence[Tuple[str, MetricFn]],
    actual: np.ndarray,
    predicted: np.ndarray,
    m: int,
) -> Dict[str, float]:
    actual, predicted = _finite_pair(actual, predicted)
    scored: Dict[str, float] = {}
    for name, function in metrics:
        if len(actual) == 0:
            scored[name] = float("nan")
            continue
        try:
            scored[name] = float(function(actual, predicted, m=m))
        except TypeError:
            scored[name] = float(function(actual, predicted))
    return scored


def _accuracy_rows(
    entry: _Entry,
    metrics: Sequence[Tuple[str, MetricFn]],
    acc_by_id: bool,
    m: int,
) -> list:
    calibration = entry.calibration_data
    if calibration is None:
        row = {
            ".model_id": entry.model_id,
            ".model_desc": entry.model_desc,
            ".type": entry.sample_type,
        }
        for name, _function in metrics:
            row[name] = float("nan")
        return [row]
    id_column = entry.id_column
    if acc_by_id and id_column is not None and id_column in calibration.columns:
        groups = calibration.groupby(id_column, sort=False)
    elif acc_by_id:
        warnings.warn(
            "acc_by_id is set but the calibration has no id column. "
            "One row per model is being returned.",
            UserWarning,
            stacklevel=2,
        )
        groups = [(None, calibration)]
    else:
        groups = [(None, calibration)]
    rows = []
    for key, group in groups:
        scored = _score_metrics(
            metrics,
            group[".actual"].to_numpy(dtype=float),
            group[".prediction"].to_numpy(dtype=float),
            m,
        )
        row = {
            ".model_id": entry.model_id,
            ".model_desc": entry.model_desc,
            ".type": entry.sample_type or "Test",
        }
        if acc_by_id and id_column is not None and key is not None:
            row[id_column] = key
        row.update(scored)
        rows.append(row)
    return rows
