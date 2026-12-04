"""Skforecast direct multi-step engine for recursive_reg.

ForecasterDirect trains one model per horizon so the forecast does not
feed its own predictions back in. skforecast 0.18 (last release on
Python 3.9) exposes this as ForecasterAutoregDirect with ``regressor=``.
Later releases renamed it to ForecasterDirect and ``estimator=``.
"""

from typing import Optional, Any, Dict, Mapping, Tuple

import numpy as np
import pandas as pd

from py_parsnip.engine_registry import register_engine
from py_parsnip.engines.skforecast_recursive import (
    SkforecastRecursiveEngine,
    _forecaster_init_kwargs,
)
from py_parsnip.model_spec import ModelFit, ModelSpec
from py_parsnip.utils import _expand_dot_notation, _infer_date_column, _parse_ts_formula

try:
    from skforecast.direct import ForecasterDirect as _ForecasterDirect
except ImportError:  # skforecast 0.18 (Python 3.9) uses the old module name
    try:
        from skforecast.ForecasterAutoregDirect import (
            ForecasterAutoregDirect as _ForecasterDirect,
        )
    except ImportError:
        _ForecasterDirect = None


def _estimator_from_spec(base_model_spec):
    """Fit a tiny frame so the underlying sklearn estimator can be reused."""
    if getattr(base_model_spec, "mode", None) == "unknown":
        base_model_spec = base_model_spec.set_mode("regression")
    dummy = pd.DataFrame({"y": [1.0, 2.0, 3.0, 4.0], "x": [1.0, 2.0, 3.0, 4.0]})
    base_fit = base_model_spec.fit(dummy, "y ~ x")
    model = base_fit.fit_data.get("model")
    if model is None:
        raise ValueError(
            f"Base model '{base_model_spec.model_type}' did not store a fitted estimator"
        )
    return model


def _as_series(data, outcome_name, date_col):
    if date_col == "__index__":
        y = data[outcome_name].copy()
    else:
        y = data.set_index(date_col)[outcome_name].copy()
    if isinstance(y.index, pd.DatetimeIndex) and y.index.freq is None:
        freq = pd.infer_freq(y.index)
        if freq:
            y.index = pd.DatetimeIndex(y.index, freq=freq)
    return y


@register_engine("recursive_reg", "skforecast_direct")
class SkforecastDirectEngine(SkforecastRecursiveEngine):
    """Direct multi-step forecasts via skforecast ForecasterDirect."""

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
        if _ForecasterDirect is None:
            raise ImportError(
                "skforecast_direct requires skforecast. Install it with pip install skforecast."
            )
        forecaster_cls = _ForecasterDirect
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
        lags = args.get("lags") or 1
        if isinstance(lags, (list, tuple)):
            lags = [int(x) for x in lags]
        else:
            lags = int(lags)
        differentiation = args.get("differentiation")
        if differentiation is not None:
            differentiation = int(differentiation)
        steps = args.get("steps")
        steps = 3 if steps is None else int(steps)
        if steps < 1:
            raise ValueError(f"steps must be >= 1, got {steps}")

        regressor = _estimator_from_spec(args["base_model"])
        init_kwargs = _forecaster_init_kwargs(
            forecaster_cls.__init__, regressor, lags, differentiation
        )
        init_kwargs["steps"] = steps
        forecaster = forecaster_cls(**init_kwargs)

        y = _as_series(data, outcome_name, inferred_date_col)
        exog = None
        if exog_vars:
            frame = data if inferred_date_col == "__index__" else data.set_index(inferred_date_col)
            exog = frame[exog_vars]
            exog.index = y.index
        forecaster.fit(y=y, exog=exog, store_in_sample_residuals=True)

        fit_data = {
            "forecaster": forecaster,
            "base_model_spec": args["base_model"],
            "outcome_name": outcome_name,
            "y_train": np.asarray(y, dtype=float),
            "y_train_pred": np.full(len(y), np.nan),
            "lags": lags,
            "steps": steps,
            "differentiation": differentiation,
            "exog_vars": exog_vars,
            "date_col": inferred_date_col,
            "train_index": y.index,
        }
        blueprint = {
            "formula": formula,
            "outcome_name": outcome_name,
            "exog_vars": exog_vars,
            "date_col": inferred_date_col,
        }
        return fit_data, blueprint

    def fit(self, spec: ModelSpec, molded: Any) -> Dict[str, Any]:
        raise NotImplementedError("recursive_reg skforecast_direct uses fit_raw()")

    def predict(self, fit: ModelFit, molded, type: str) -> pd.DataFrame:
        raise NotImplementedError("recursive_reg skforecast_direct uses predict_raw()")

    def predict_raw(
        self, fit: ModelFit, new_data: pd.DataFrame, type: str = "numeric", alpha=None
    ) -> pd.DataFrame:
        if type != "numeric":
            raise ValueError("skforecast_direct supports type='numeric' only, got %r" % (type,))
        forecaster = fit.fit_data["forecaster"]
        trained = int(fit.fit_data["steps"])
        steps = len(new_data) if new_data is not None and len(new_data) > 0 else trained
        if steps > trained:
            raise ValueError(
                "ForecasterDirect was trained for %s steps; requested %s. "
                "Refit with steps>= the forecast horizon." % (trained, steps)
            )
        exog = None
        exog_vars = fit.fit_data["exog_vars"]
        date_col = fit.fit_data["date_col"]
        if exog_vars and new_data is not None and len(new_data) > 0:
            missing = set(exog_vars) - set(new_data.columns)
            if missing:
                raise ValueError("Missing exogenous columns in new_data: %s" % (missing,))
            if date_col != "__index__" and date_col in new_data.columns:
                exog = new_data.set_index(date_col)[exog_vars]
            else:
                exog = new_data[exog_vars]
        predictions = forecaster.predict(steps=steps, exog=exog)
        values = (
            predictions.values if isinstance(predictions, pd.Series) else np.asarray(predictions)
        )
        result_index = SkforecastRecursiveEngine()._resolve_result_index(
            new_data, date_col, steps, fit.fit_data["train_index"]
        )
        return pd.DataFrame(
            {".pred": np.asarray(values, dtype=float).reshape(-1)}, index=result_index
        )
