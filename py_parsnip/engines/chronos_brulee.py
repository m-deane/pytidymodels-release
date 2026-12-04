"""``brulee_chronos`` engine for :func:`py_parsnip.chronos_reg`.

Raw-path forecaster. The network is pretrained Chronos-2
(``chronos.Chronos2Pipeline``). Fit stores the historical context and does
not train. Predict forecasts forward from that context.

``chronos-forecasting`` is imported at module import inside a guard so a
missing extra does not break ``import py_parsnip``. The import failure is
re-raised from fit with an install hint.
"""

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from py_parsnip.engine_registry import register_engine
from py_parsnip.engines.base_ts_engine import TimeSeriesEngine, _alpha_to_col_name
from py_parsnip.model_spec import ModelFit, ModelSpec
from py_parsnip.models.chronos_reg import (
    CHRONOS2_QUANTILE_LEVELS,
    _quantile_levels,
)
from py_parsnip.utils import _expand_dot_notation, _parse_ts_formula

# Internal frame columns. Kept off the user's namespace so a covariate cannot
# collide with the id or timestamp Chronos requires.
_ITEM_ID = "chronos_item_id"
_TIME_COL = "chronos_timestamp"
_DEVICES = ("cpu", "cuda", "mps")

# Optional extra. A top-level guard keeps `import py_parsnip` working when
# chronos-forecasting (and its torch/transformers stack) is not installed.
try:
    from chronos import Chronos2Pipeline as _imported_chronos
except ImportError:
    _imported_chronos = None
_Chronos2Pipeline: Any = _imported_chronos


def _require_chronos() -> Any:
    """Return ``Chronos2Pipeline`` or raise a clear install error."""
    if _Chronos2Pipeline is None:
        raise ImportError(
            "chronos-forecasting is required for chronos_reg (engine brulee_chronos, "
            'Chronos-2). Install it with: pip install "py-tidymodels[chronos]"'
        )
    return _Chronos2Pipeline


def _resolve_device(device: Optional[str]) -> str:
    """R ``device = NULL`` auto-detects. Fall back to CPU."""
    if device is not None:
        if device not in _DEVICES:
            raise ValueError(
                f"chronos_reg device must be one of {list(_DEVICES)} or None, got {device!r}"
            )
        return device
    try:
        # torch ships with the chronos extra. Importing it here, not at module
        # import, keeps device auto-detect from loading CUDA when the extra is
        # absent. There is no circular dependency.
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def _pretrained_kwargs(
    revision: Optional[str],
    device: str,
    cache_dir: Optional[str],
    allow_download: bool,
) -> Dict[str, Any]:
    """Keyword arguments for ``Chronos2Pipeline.from_pretrained``.

    ``allow_download=False`` sets ``local_files_only`` so a missing cache
    fails instead of fetching weights. That is the non-interactive
    ``brulee_chronos()`` rule.
    """
    kwargs: Dict[str, Any] = {"device_map": device}
    if revision:
        kwargs["revision"] = revision
    if cache_dir:
        kwargs["cache_dir"] = cache_dir
    if not allow_download:
        kwargs["local_files_only"] = True
    return kwargs


def _load_pipeline(
    model_id: str,
    revision: Optional[str],
    device: Optional[str],
    cache_dir: Optional[str],
    allow_download: bool,
) -> Any:
    """Load a cached Chronos-2 pipeline, or download when allowed."""
    pipeline_cls = _require_chronos()
    resolved_device = _resolve_device(device)
    kwargs = _pretrained_kwargs(revision, resolved_device, cache_dir, allow_download)
    try:
        return pipeline_cls.from_pretrained(model_id, **kwargs)
    except ImportError:
        raise
    except Exception as exc:
        if allow_download:
            raise
        raise FileNotFoundError(
            f"Chronos-2 weights for {model_id!r} are not in the local cache. "
            "chronos_reg does not download weights unless allow_download=True "
            "(R brulee_chronos refuses a silent download in a non-interactive "
            "session). Retry with chronos_reg(..., allow_download=True), or "
            f"cache the checkpoint first. Original error: {exc}"
        ) from exc


def _trained_quantiles(pipeline: Any) -> Sequence[float]:
    reported = getattr(pipeline, "quantiles", None)
    if reported is None:
        return CHRONOS2_QUANTILE_LEVELS
    return [float(level) for level in reported]


def _check_quantile_subset(levels: Sequence[float], trained: Sequence[float]) -> None:
    allowed = {round(float(level), 10) for level in trained}
    for level in levels:
        if round(float(level), 10) not in allowed:
            raise ValueError(
                "quantile_levels must be a subset of the Chronos-2 trained "
                f"quantiles {list(trained)}, got {level!r}"
            )


def _finite_numeric(values: Any, column: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        raise ValueError(f"column {column!r} must be a numeric vector, got shape {array.shape}")
    return array


def _item_order(data: pd.DataFrame, id_column: Optional[str]) -> tuple:
    """Return ``(ids, synthetic)``. Synthetic means one series named ``default``."""
    if id_column is None:
        return ["default"], True
    if id_column not in data.columns:
        raise ValueError(
            f"id_column {id_column!r} was not found in the data. Columns: {list(data.columns)}"
        )
    order: List[Any] = []
    seen = set()
    for value in data[id_column].tolist():
        if value is None or (isinstance(value, float) and np.isnan(value)) or pd.isna(value):
            raise ValueError(f"id_column {id_column!r} contains missing values")
        if value not in seen:
            seen.add(value)
            order.append(value)
    if not order:
        raise ValueError(f"id_column {id_column!r} has no series ids")
    return order, False


def _sort_frame(data: pd.DataFrame, date_col: str) -> pd.DataFrame:
    if date_col == "__index__":
        if not isinstance(data.index, pd.DatetimeIndex):
            raise ValueError("date column is the index, but the frame has no DatetimeIndex")
        return data.sort_index(kind="mergesort")
    if date_col not in data.columns:
        raise ValueError(
            f"Column {date_col!r} was not found in the data. Columns: {list(data.columns)}"
        )
    return data.sort_values(date_col, kind="mergesort")


def _context_frame(
    slices: Dict[Any, pd.DataFrame],
    item_ids: Sequence[Any],
    outcome: str,
    covariates: Sequence[str],
) -> pd.DataFrame:
    pieces = []
    for item in item_ids:
        frame = slices[item]
        if len(frame) < 1:
            raise ValueError(f"Series {item!r} has no observations")
        target = _finite_numeric(frame[outcome].to_numpy(), outcome)
        if not np.isfinite(target).any():
            raise ValueError(f"Series {item!r} target {outcome!r} has no finite values")
        n_obs = len(frame)
        piece = pd.DataFrame(
            {
                _ITEM_ID: str(item),
                _TIME_COL: pd.date_range("2000-01-01", periods=n_obs, freq="D"),
                outcome: target,
            }
        )
        for column in covariates:
            piece[column] = _finite_numeric(frame[column].to_numpy(), column)
        pieces.append(piece)
    return pd.concat(pieces, ignore_index=True)


def _future_frame(
    future_slices: Dict[Any, pd.DataFrame],
    context_lengths: Dict[Any, int],
    item_ids: Sequence[Any],
    horizon: int,
    future_covariates: Sequence[str],
) -> Optional[pd.DataFrame]:
    """Build a future covariate frame with exactly ``horizon`` rows per series.

    Short windows are padded with NaN, which Chronos reads as unknown future
    covariates. ``None`` means there are no known future covariates (past-only).
    """
    if not future_covariates:
        return None
    pieces = []
    for item in item_ids:
        frame = future_slices.get(item)
        start = pd.Timestamp("2000-01-01") + pd.offsets.Day(int(context_lengths[item]))
        piece = pd.DataFrame(
            {
                _ITEM_ID: str(item),
                _TIME_COL: pd.date_range(start, periods=horizon, freq="D"),
            }
        )
        n_rows = 0 if frame is None else len(frame)
        for column in future_covariates:
            values = np.full(horizon, np.nan)
            if frame is not None and column in frame.columns and n_rows:
                take = min(n_rows, horizon)
                values[:take] = _finite_numeric(frame[column].to_numpy()[:take], column)
            piece[column] = values
        pieces.append(piece)
    return pd.concat(pieces, ignore_index=True)


def _quantile_array(frame: pd.DataFrame, level: float) -> np.ndarray:
    candidates = (
        str(level),
        format(float(level), "g"),
        f"{float(level):.1f}",
        f"{float(level):.2f}",
    )
    for name in candidates:
        if name in frame.columns:
            return np.asarray(frame[name].to_numpy(), dtype=float)
    raise ValueError(f"Chronos-2 did not return quantile {level!r}. Columns: {list(frame.columns)}")


@register_engine("chronos_reg", "brulee_chronos")
class ChronosBruleeEngine(TimeSeriesEngine):
    """Pretrained Chronos-2 engine.

    Point forecasts (``.pred``) are the median quantile. ``type="quantile"``
    adds ``.pred_qXX`` columns. ``type="conf_int"`` uses the two tails
    ``alpha/2`` and ``1 - alpha/2`` when both sit on the trained grid.
    """

    def fit(self, spec: ModelSpec, molded) -> Dict[str, Any]:
        raise NotImplementedError(
            "chronos_reg uses the raw time series path (fit_raw). The mold/forge "
            "path does not keep the date order Chronos uses as context."
        )

    def predict(self, fit: ModelFit, molded, type: str) -> pd.DataFrame:
        raise NotImplementedError(
            "chronos_reg uses the raw time series path (predict_raw). The mold/forge "
            "path does not keep the date order Chronos uses as context."
        )

    def fit_raw(  # type: ignore[override]
        self,
        spec: ModelSpec,
        data: pd.DataFrame,
        formula: str,
        date_col: Optional[str] = None,
        original_training_data: Optional[pd.DataFrame] = None,
    ) -> tuple:
        del original_training_data
        if date_col is None:
            raise ValueError(
                "chronos_reg fit requires a datetime column or a DatetimeIndex. "
                "brulee_chronos() can omit the timestamp; this raw-path fit cannot."
            )
        args = spec.args
        id_column = args.get("id_column")
        outcome, covariates = _parse_ts_formula(formula, date_col)
        covariates = _expand_dot_notation(covariates, data, outcome, date_col)
        covariates = [column for column in covariates if column != id_column]
        if outcome not in data.columns:
            raise ValueError(f"Outcome {outcome!r} was not found in the data")
        for column in covariates:
            if column not in data.columns:
                raise ValueError(f"Covariate {column!r} was not found in the data")
            if not pd.api.types.is_numeric_dtype(data[column]):
                raise ValueError(
                    f"Covariate {column!r} must be numeric. Encode categories before "
                    "chronos_reg (R's recipe interface requires the same)."
                )

        # Id order is first appearance in the fit frame. Each series is then
        # sorted by timestamp, matching brulee_chronos().
        item_ids, synthetic = _item_order(data, id_column)
        if synthetic:
            slices = {item_ids[0]: _sort_frame(data, date_col)}
        else:
            slices = {
                item: _sort_frame(data.loc[data[id_column] == item].copy(), date_col)
                for item in item_ids
            }
        date_parts = []
        for item in item_ids:
            frame = slices[item]
            if date_col == "__index__":
                date_parts.append(pd.to_datetime(pd.Series(frame.index)))
            else:
                date_parts.append(pd.to_datetime(frame[date_col]))
        dates = pd.concat(date_parts, ignore_index=True)

        pipeline = _load_pipeline(
            str(args.get("model_id")),
            args.get("revision"),
            args.get("device"),
            args.get("cache_dir"),
            bool(args.get("allow_download", False)),
        )
        levels = _quantile_levels(args.get("quantile_levels"))
        _check_quantile_subset(levels, _trained_quantiles(pipeline))

        requested = args.get("prediction_length")
        model_max = getattr(pipeline, "model_prediction_length", None)
        if model_max is not None:
            model_max = int(model_max)
        if requested is None:
            if model_max is None:
                raise ValueError(
                    "chronos_reg prediction_length is None and the pipeline did not "
                    "report a maximum. Pass prediction_length=."
                )
            horizon = model_max
        else:
            horizon = int(requested)
            if model_max is not None and horizon > model_max:
                raise ValueError(
                    f"prediction_length={horizon} exceeds the Chronos-2 maximum ({model_max})."
                )

        context = _context_frame(slices, item_ids, outcome, covariates)
        context_lengths = {item: int(len(slices[item])) for item in item_ids}
        y_train = np.concatenate(
            [_finite_numeric(slices[item][outcome].to_numpy(), outcome) for item in item_ids]
        )
        n_obs = int(len(y_train))
        fitted = np.full(n_obs, np.nan)

        fit_data = {
            "model": pipeline,
            "pretrained": True,
            "trained": False,
            "outcome_name": outcome,
            "exog_vars": list(covariates),
            "date_col": date_col,
            "id_column": id_column,
            "id_synthetic": synthetic,
            "item_ids": list(item_ids),
            "context_lengths": context_lengths,
            "context": context,
            "y_train": y_train,
            "fitted": fitted,
            "residuals": y_train - fitted,
            "dates": dates.to_numpy(),
            "horizon": horizon,
            "model_prediction_length": model_max,
            "quantile_levels": levels,
            "model_id": args.get("model_id"),
            "revision": args.get("revision"),
            "device": _resolve_device(args.get("device")),
            "allow_download": bool(args.get("allow_download", False)),
        }
        blueprint = {
            "formula": formula,
            "outcome_name": outcome,
            "exog_vars": list(covariates),
            "date_col": date_col,
            "id_column": id_column,
        }
        return fit_data, blueprint

    def predict_raw(
        self,
        fit: ModelFit,
        new_data: pd.DataFrame,
        type: str = "numeric",
        alpha: Optional[Any] = None,
    ) -> pd.DataFrame:
        if type not in ("numeric", "quantile", "conf_int"):
            raise ValueError(
                "chronos_reg supports type='numeric', 'quantile', or 'conf_int', got " f"{type!r}"
            )
        fit_data = fit.fit_data
        overrides = fit_data.get("_predict_kwargs") or {}
        horizon = fit_data["horizon"]
        if overrides.get("prediction_length") is not None:
            horizon = int(overrides["prediction_length"])
            model_max = fit_data.get("model_prediction_length")
            if horizon < 1:
                raise ValueError(f"prediction_length must be >= 1, got {horizon}")
            if model_max is not None and horizon > int(model_max):
                raise ValueError(
                    f"prediction_length={horizon} exceeds the Chronos-2 maximum ({model_max})."
                )

        if type == "numeric":
            levels = list(fit_data["quantile_levels"])
        elif type == "quantile":
            if overrides.get("quantile_levels") is not None:
                levels = _quantile_levels(overrides["quantile_levels"])
            elif alpha is not None:
                levels = _quantile_levels(alpha if isinstance(alpha, (list, tuple)) else [alpha])
            else:
                levels = list(fit_data["quantile_levels"])
        else:
            if alpha is None:
                tail = 0.05
            elif isinstance(alpha, (list, tuple)):
                tail = float(alpha[0])
            else:
                tail = float(alpha)
            if not 0.0 < tail < 1.0:
                raise ValueError(f"alpha must be in (0, 1), got {tail}")
            levels = _quantile_levels([tail / 2.0, 1.0 - tail / 2.0])
        _check_quantile_subset(levels, _trained_quantiles(fit_data["model"]))

        item_ids = list(fit_data["item_ids"])
        synthetic = bool(fit_data["id_synthetic"])
        id_column = fit_data.get("id_column")
        date_col = fit_data["date_col"]
        covariates = list(fit_data["exog_vars"])

        if new_data is None or len(new_data) == 0:
            requested = {item: horizon for item in item_ids}
            future_slices = {item: pd.DataFrame() for item in item_ids}
        else:
            if not synthetic:
                if id_column not in new_data.columns:
                    raise ValueError(
                        f"Column {id_column!r} was not found in new_data. "
                        "brulee_chronos requires the id column used at fit."
                    )
            if date_col == "__index__":
                if not isinstance(new_data.index, pd.DatetimeIndex):
                    raise ValueError(
                        "new_data must have a DatetimeIndex; fit used the index as the timestamp"
                    )
                window = new_data.sort_index(kind="mergesort")
            else:
                if date_col not in new_data.columns:
                    raise ValueError(
                        f"Column {date_col!r} was not found in new_data. "
                        "brulee_chronos requires the timestamp column used at fit."
                    )
                window = new_data.sort_values(date_col, kind="mergesort")
            if synthetic:
                future_slices = {item_ids[0]: window}
            else:
                unknown = [
                    value for value in window[id_column].unique().tolist() if value not in item_ids
                ]
                if unknown:
                    raise ValueError(
                        f"new_data has series ids that were not in the fit context: {unknown}"
                    )
                future_slices = {item: window.loc[window[id_column] == item] for item in item_ids}
            requested = {}
            for item in item_ids:
                n_rows = int(len(future_slices[item]))
                if n_rows > horizon:
                    raise ValueError(
                        f"Series {item!r}: new_data has {n_rows} rows, more than the "
                        f"prediction length ({horizon})."
                    )
                requested[item] = n_rows

        future_covariates = [
            column
            for column in covariates
            if any(
                column in future_slices[item].columns
                for item in item_ids
                if len(future_slices[item])
            )
        ]
        future = _future_frame(
            future_slices,
            fit_data["context_lengths"],
            item_ids,
            horizon,
            future_covariates,
        )
        predict_kwargs: Dict[str, Any] = {}
        for key in ("batch_size", "context_length", "cross_learning"):
            if fit.spec.args.get(key) is not None:
                predict_kwargs[key] = fit.spec.args[key]
        raw = fit_data["model"].predict_df(
            fit_data["context"],
            future_df=future,
            prediction_length=horizon,
            quantile_levels=[float(level) for level in levels],
            id_column=_ITEM_ID,
            timestamp_column=_TIME_COL,
            target=fit_data["outcome_name"],
            freq="D",
            validate_inputs=False,
            **predict_kwargs,
        )

        point_parts = []
        quantile_parts: Dict[float, List[np.ndarray]] = {level: [] for level in levels}
        id_parts: List[Any] = []
        for item in item_ids:
            n_rows = int(requested[item])
            if n_rows == 0:
                continue
            block = raw.loc[raw[_ITEM_ID].astype(str) == str(item)]
            if len(block) < n_rows:
                raise RuntimeError(
                    f"Chronos-2 returned {len(block)} rows for series {item!r}; "
                    f"needed {n_rows}."
                )
            block = block.iloc[:n_rows]
            if "predictions" not in block.columns:
                raise ValueError(
                    "Chronos-2 predict_df did not return a 'predictions' column "
                    f"(the median point forecast). Columns: {list(raw.columns)}"
                )
            point_parts.append(block["predictions"].to_numpy(dtype=float))
            if type != "numeric":
                for level in levels:
                    quantile_parts[level].append(_quantile_array(block, level))
            if not synthetic and len(item_ids) > 1:
                id_parts.extend([item] * n_rows)

        if point_parts:
            point = np.concatenate(point_parts)
        else:
            point = np.array([], dtype=float)
        result = pd.DataFrame({".pred": point})
        if not synthetic and len(item_ids) > 1:
            result.insert(0, id_column, id_parts)

        if type == "quantile":
            for level in levels:
                column = (
                    np.concatenate(quantile_parts[level])
                    if quantile_parts[level]
                    else np.array([], dtype=float)
                )
                result[_alpha_to_col_name(float(level))] = column
        elif type == "conf_int":
            lower = (
                np.concatenate(quantile_parts[levels[0]])
                if quantile_parts[levels[0]]
                else np.array([], dtype=float)
            )
            upper = (
                np.concatenate(quantile_parts[levels[1]])
                if quantile_parts[levels[1]]
                else np.array([], dtype=float)
            )
            result[".pred_lower"] = lower
            result[".pred_upper"] = upper
        return result

    def extract_outputs(self, fit: ModelFit) -> tuple:
        """Three-DataFrame output.

        Chronos-2 has no fitted coefficients and no in-sample reconstruction.
        ``fitted`` and ``residuals`` are NaN. ``coefficients`` lists the
        numeric forecast settings (horizon, series count, observation count),
        not network weights.
        """
        fit_data = fit.fit_data
        y_train = np.asarray(fit_data["y_train"], dtype=float)
        fitted = np.asarray(fit_data["fitted"], dtype=float)
        residuals = np.asarray(fit_data["residuals"], dtype=float)
        model_name = fit.model_name if fit.model_name else fit.spec.model_type
        model_group_name = fit.model_group_name if fit.model_group_name else fit.spec.engine
        outputs = self._build_outputs_df(
            fit_data["dates"],
            y_train,
            fitted,
            residuals,
            split="train",
            model_name=model_name,
            model_group_name=model_group_name,
        )
        rows = []
        for term, value in (
            ("prediction_length", float(fit_data["horizon"])),
            ("n_series", float(len(fit_data["item_ids"]))),
            ("n_obs", float(len(y_train))),
        ):
            rows.append(
                {
                    "term": term,
                    "estimate": value,
                    "std_error": float("nan"),
                    "lower_ci": float("nan"),
                    "upper_ci": float("nan"),
                    "component": "hyperparameter",
                    "model": fit.spec.model_type,
                    "model_group_name": fit.spec.engine,
                    "group": None,
                }
            )
        coefficients = pd.DataFrame(rows)
        finite = np.isfinite(residuals)
        if finite.any():
            rmse = float(np.sqrt(np.mean(residuals[finite] ** 2)))
            mae = float(np.mean(np.abs(residuals[finite])))
        else:
            rmse = float("nan")
            mae = float("nan")
        stats = self._build_stats_df(
            {"rmse": rmse, "mae": mae, "n_obs": float(len(y_train))},
            split="train",
            model_name=model_name,
            model_group_name=model_group_name,
        )
        return outputs, coefficients, stats
