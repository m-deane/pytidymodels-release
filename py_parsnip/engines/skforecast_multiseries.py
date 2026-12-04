"""Skforecast global multi-series engine for recursive_reg.

One model is fit across every series in ``series_col``. This does not
replace ``fit_nested`` (one model per group). skforecast 0.18 names the
class ForecasterAutoregMultiSeries and takes ``regressor=``; current
releases use ForecasterRecursiveMultiSeries and ``estimator=``.

Predictors named in the formula are passed to skforecast as ``exog`` (one
frame per series) and their future values are read from ``new_data`` at
predict time, as the single-series ``skforecast`` engine does.
"""

from typing import Optional, Any, Dict, Mapping, Tuple

import numpy as np
import pandas as pd

from py_parsnip.engine_registry import register_engine
from py_parsnip.engines.skforecast_direct import _estimator_from_spec
from py_parsnip.engines.skforecast_recursive import (
    SkforecastRecursiveEngine,
    _forecaster_init_kwargs,
)
from py_parsnip.model_spec import ModelFit, ModelSpec
from py_parsnip.utils import _expand_dot_notation, _infer_date_column, _parse_ts_formula

try:
    from skforecast.recursive import ForecasterRecursiveMultiSeries as _ForecasterMulti
except ImportError:  # skforecast 0.18 (Python 3.9) uses the old module name
    try:
        from skforecast.ForecasterAutoregMultiSeries import (
            ForecasterAutoregMultiSeries as _ForecasterMulti,
        )
    except ImportError:
        _ForecasterMulti = None


def _with_freq(index):
    if isinstance(index, pd.DatetimeIndex) and index.freq is None:
        freq = pd.infer_freq(index) if len(index) >= 3 else None
        if freq:
            return pd.DatetimeIndex(index, freq=freq)
    return index


def _series_dict(data, outcome_name, series_col, date_col, exog_vars=()):
    """Return ``({id: y}, {id: exog frame})``; the exog dict is empty without exog_vars."""
    if series_col not in data.columns:
        raise ValueError(
            "skforecast_multiseries requires series_col %r in the data" % (series_col,)
        )
    frame = data.copy()
    if date_col != "__index__":
        frame = frame.set_index(date_col)
    series = {}
    exog = {}
    for key, group in frame.groupby(series_col, sort=False):
        y = group[outcome_name].copy()
        y.name = str(key)
        y.index = _with_freq(y.index)
        series[str(key)] = y
        if exog_vars:
            x = group[list(exog_vars)].copy()
            x.index = y.index
            exog[str(key)] = x
    if len(series) < 2:
        raise ValueError("skforecast_multiseries needs at least two series")
    return series, exog


def _in_sample_fitted(forecaster, series):
    """One-step in-sample fitted values, concatenated in the order of ``series``.

    skforecast keeps the training residuals per series in time order. Fitted is
    actual minus residual, which also holds under differencing (the residual of
    the differenced series equals the residual of the one-step level forecast).
    The first ``window_size`` rows of each series have no lag window and stay NaN.
    A series whose residuals were subsampled by skforecast (more than 10,000
    rows) cannot be aligned and stays NaN.
    """
    store = getattr(forecaster, "in_sample_residuals_", None)
    if store is None:
        store = getattr(forecaster, "in_sample_residuals", None)
    window = getattr(forecaster, "window_size", None)
    parts = []
    for key, y in series.items():
        fitted = np.full(len(y), np.nan)
        resid = store.get(key) if isinstance(store, dict) else None
        if resid is not None and window is not None and len(resid) == len(y) - int(window):
            n = len(resid)
            if n > 0:
                fitted[-n:] = np.asarray(y, dtype=float)[-n:] - np.asarray(resid, dtype=float)
        parts.append(fitted)
    return np.concatenate(parts)


def _predictions_frame(raw, series_col):
    if isinstance(raw, pd.Series):
        return pd.DataFrame({".pred": raw.to_numpy(dtype=float)}, index=raw.index)
    frame = raw.copy()
    if "pred" in frame.columns and "level" in frame.columns:
        out = pd.DataFrame(
            {
                series_col: frame["level"].astype(str).to_numpy(),
                ".pred": frame["pred"].to_numpy(dtype=float),
            },
            index=frame.index,
        )
        return out
    # Wide layout: one column per series.
    long = frame.reset_index().melt(
        id_vars=frame.index.name or "index",
        var_name=series_col,
        value_name=".pred",
    )
    return long


@register_engine("recursive_reg", "skforecast_multiseries")
class SkforecastMultiSeriesEngine(SkforecastRecursiveEngine):
    """Global recursive forecasts across a panel via ForecasterRecursiveMultiSeries."""

    param_map = {}

    def translate_params(self, args: Mapping[str, Any]) -> Dict[str, Any]:
        return args  # type: ignore[return-value]

    def fit_raw(
        self,
        spec: ModelSpec,
        data: pd.DataFrame,
        formula: str,
        date_col: Optional[str] = None,
        **kwargs,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        if _ForecasterMulti is None:
            raise ImportError(
                "skforecast_multiseries requires skforecast. "
                "Install it with pip install skforecast."
            )
        inferred_date_col = _infer_date_column(
            data,
            spec_date_col=spec.args.get("date_col") if spec.args else None,
            fit_date_col=date_col,
        )
        outcome_name, exog_vars = _parse_ts_formula(formula, inferred_date_col)
        exog_vars = _expand_dot_notation(exog_vars, data, outcome_name, inferred_date_col)
        if outcome_name not in data.columns:
            raise ValueError(f"Outcome '{outcome_name}' not found in data")
        args = dict(spec.args)
        series_col = args.get("series_col")
        if not series_col:
            raise ValueError(
                "engine 'skforecast_multiseries' requires series_col " "(the panel id column)"
            )
        # The panel id is not a predictor: skforecast encodes the series itself.
        exog_vars = [col for col in exog_vars if col != series_col]
        missing = [col for col in exog_vars if col not in data.columns]
        if missing:
            raise ValueError(
                "Predictors %s named in the formula are not columns of the data" % (missing,)
            )
        lags = args.get("lags") or 1
        if isinstance(lags, (list, tuple)):
            lags = [int(x) for x in lags]
        else:
            lags = int(lags)
        differentiation = args.get("differentiation")
        if differentiation is not None:
            differentiation = int(differentiation)

        series, exog = _series_dict(data, outcome_name, series_col, inferred_date_col, exog_vars)
        regressor = _estimator_from_spec(args["base_model"])
        init_kwargs = _forecaster_init_kwargs(
            _ForecasterMulti.__init__, regressor, lags, differentiation
        )
        forecaster = _ForecasterMulti(**init_kwargs)
        forecaster.fit(series=series, exog=exog or None, store_in_sample_residuals=True)

        fit_data = {
            "forecaster": forecaster,
            "base_model_spec": args["base_model"],
            "outcome_name": outcome_name,
            "series_col": series_col,
            "series_ids": list(series.keys()),
            "y_train": np.concatenate([np.asarray(v, dtype=float) for v in series.values()]),
            "y_train_pred": _in_sample_fitted(forecaster, series),
            "lags": lags,
            "differentiation": differentiation,
            "exog_vars": exog_vars,
            "date_col": inferred_date_col,
            "train_index": next(iter(series.values())).index,
        }
        blueprint = {
            "formula": formula,
            "outcome_name": outcome_name,
            "series_col": series_col,
            "exog_vars": exog_vars,
            "date_col": inferred_date_col,
        }
        return fit_data, blueprint

    def fit(self, spec: ModelSpec, molded: Any) -> Dict[str, Any]:
        raise NotImplementedError("recursive_reg skforecast_multiseries uses fit_raw()")

    def predict(self, fit: ModelFit, molded, type: str) -> pd.DataFrame:
        raise NotImplementedError("recursive_reg skforecast_multiseries uses predict_raw()")

    def extract_outputs(self, fit: ModelFit):
        """Inherited layout assumes one series. Use a positional index for the panel."""
        saved = fit.fit_data.get("train_index")
        fit.fit_data["train_index"] = range(len(fit.fit_data["y_train"]))
        try:
            return super().extract_outputs(fit)
        finally:
            fit.fit_data["train_index"] = saved

    def predict_raw(
        self, fit: ModelFit, new_data: pd.DataFrame, type: str = "numeric", alpha=None
    ) -> pd.DataFrame:
        if type != "numeric":
            raise ValueError(
                "skforecast_multiseries supports type='numeric' only, got %r" % (type,)
            )
        forecaster = fit.fit_data["forecaster"]
        series_col = fit.fit_data["series_col"]
        known = [str(k) for k in fit.fit_data["series_ids"]]
        exog_vars = fit.fit_data.get("exog_vars") or []
        has_rows = new_data is not None and len(new_data) > 0
        if has_rows and series_col in new_data.columns:
            requested = list(dict.fromkeys(new_data[series_col].astype(str)))
            unknown = [key for key in requested if key not in known]
            if unknown:
                raise ValueError(
                    "skforecast_multiseries cannot predict series %s: they were not in the "
                    "training data. Known %r values: %s. Refit with those series included, "
                    "or drop their rows from new_data." % (unknown, series_col, known)
                )
        if exog_vars:
            return self._predict_with_exog(fit, new_data, has_rows)
        if not has_rows:
            raw = forecaster.predict(steps=1)
            return _predictions_frame(raw, series_col)
        if series_col not in new_data.columns:
            # #562: with no series column, forecast every trained series for
            # one step per row. The series column is what selects a subset.
            raw = forecaster.predict(steps=len(new_data))
            return _predictions_frame(raw, series_col)
        # Each named series gets its own horizon. A shared max padded shorter
        # series, and levels= only the names present keeps #562's subset predict.
        parts = []
        for key, group in new_data.groupby(new_data[series_col].astype(str), sort=False):
            raw = forecaster.predict(steps=len(group), levels=[key])
            parts.append(_predictions_frame(raw, series_col))
        return pd.concat(parts).sort_index(kind="stable")

    def _predict_with_exog(self, fit: ModelFit, new_data, has_rows: bool) -> pd.DataFrame:
        """Forecast each series in ``new_data`` for its own rows, with its future exog."""
        forecaster = fit.fit_data["forecaster"]
        series_col = fit.fit_data["series_col"]
        exog_vars = fit.fit_data["exog_vars"]
        date_col = fit.fit_data["date_col"]
        if not has_rows:
            raise ValueError(
                "This skforecast_multiseries model was fit with exogenous predictors %s; "
                "predict needs new_data with their future values, %r and the date column."
                % (exog_vars, series_col)
            )
        missing = [col for col in [series_col] + list(exog_vars) if col not in new_data.columns]
        if missing:
            raise ValueError(
                "Missing columns in new_data: %s. The model was fit with exogenous predictors "
                "%s per series, so new_data needs %r and every predictor."
                % (missing, exog_vars, series_col)
            )
        frame = new_data
        if date_col != "__index__" and date_col in new_data.columns:
            frame = new_data.set_index(date_col)
        parts = []
        for key, group in frame.groupby(frame[series_col].astype(str), sort=False):
            x = group[list(exog_vars)].sort_index()
            if x.index.has_duplicates:
                raise ValueError(
                    "new_data has duplicate dates for series %r; one row per future step "
                    "is required" % (key,)
                )
            holes = [col for col in exog_vars if x[col].isna().any()]
            if holes:
                raise ValueError(
                    "Missing future values of exogenous predictor(s) %s for series %r in "
                    "new_data (%d of %d rows). Supply a value for every forecast step."
                    % (holes, key, int(x[holes].isna().any(axis=1).sum()), len(x))
                )
            x.index = _with_freq(x.index)
            raw = forecaster.predict(steps=len(x), levels=[key], exog={key: x})
            parts.append(_predictions_frame(raw, series_col))
        out = pd.concat(parts)
        # Same layout as the no-exog path: by forecast date, series in new_data order.
        return out.sort_index(kind="stable")
