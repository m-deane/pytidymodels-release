"""``smooth`` engine for ADAM (Augmented Dynamic Adaptive Model).

Raw-path time series engine (like ``arima_reg``/``prophet_reg``): ADAM is a
state-space model whose states are indexed by TIME ORDER, so the data must be
sorted by the date column before fitting; the standard mold/forge path does
not guarantee that ordering.

Backed by ``smooth`` (``openforecast-org/smooth``), Ivan Svetunkov's own
Python port of the R ``smooth::adam`` implementation.
"""

from typing import Any, Dict, List, Literal, Optional, Union

import numpy as np
import pandas as pd

from py_parsnip.engine_registry import register_engine
from py_parsnip.engines.base_ts_engine import TimeSeriesEngine
from py_parsnip.model_spec import ModelFit, ModelSpec
from py_parsnip.utils import _expand_dot_notation, _infer_date_column, _parse_ts_formula

#: Pandas offset alias prefix -> number of periods in one seasonal cycle.
_FREQ_TO_PERIOD = {
    "H": 24,
    "B": 5,
    "D": 7,
    "W": 52,
    "M": 12,
    "Q": 4,
    "Y": 1,
    "A": 1,
}

_ENGINE_PASSTHROUGH = (
    "ic",
    "loss",
    "loss_horizon",
    "constant",
    "arima_select",
    "bounds",
    "regressors",
    "occurrence",
    "outliers",
    "outliers_level",
    "initial",
    "persistence",
    "phi",
    "n_iterations",
    "ets",
    "smoother",
)


def _import_smooth():
    """Lazy import so registering this engine does not hard-require smooth."""
    try:
        from smooth import ADAM
    except ImportError:
        raise ImportError(
            "smooth is required for adam_reg. "
            'Install with: pip install "py-tidymodels[adam]" '
            '(or: pip install "smooth>=1.0.8"). Note smooth requires Python >= 3.11.'
        )
    return ADAM


def _infer_seasonal_period(dates) -> int:
    """Infer the seasonal cycle length from a date index; 1 (non-seasonal) if unknown."""
    try:
        idx = pd.DatetimeIndex(pd.to_datetime(pd.Series(dates)))
    except (TypeError, ValueError):
        return 1
    if len(idx) < 3:
        return 1
    freq = pd.infer_freq(idx)
    if freq is None:
        median_days = float(np.median(np.diff(idx.values).astype("timedelta64[s]").astype(float)))
        median_days /= 86400.0
        if median_days <= 0:
            return 1
        for days, period in ((1.0, 7), (7.0, 52), (28.0, 12), (89.0, 4), (360.0, 1)):
            if median_days <= days * 1.5:
                return period
        return 1
    letter = freq.split("-")[0].lstrip("0123456789").upper()
    # Minute MUST be excluded before the prefix scan: pandas >= 2.2 emits the 'min'
    # alias for minute data (pandas < 2.2 emitted 'T'), and 'MIN' starts with 'M', so
    # the monthly entry below would otherwise claim it and return a 12-period cycle.
    if letter.startswith(("MIN", "MI")) or letter == "T":
        return 1
    for prefix in sorted(_FREQ_TO_PERIOD, key=len, reverse=True):
        if letter.startswith(prefix):
            return _FREQ_TO_PERIOD[prefix]
    return 1


@register_engine("adam_reg", "smooth")
class SmoothAdamEngine(TimeSeriesEngine):
    """``smooth`` engine for ADAM.

    Fits ETS states, ARIMA structure and exogenous regression coefficients
    jointly in one state-space model, under the error distribution selected on
    the spec. Prediction intervals come from ADAM's own ``predict`` under that
    distribution -- not from a Normal approximation.
    """

    def fit_raw(  # type: ignore[override]
        self,
        spec: ModelSpec,
        data: pd.DataFrame,
        formula: str,
        date_col: Optional[str] = None,
        original_training_data: Optional[pd.DataFrame] = None,
    ) -> tuple:
        ADAM = _import_smooth()

        inferred_date_col = (
            date_col if date_col is not None else _infer_date_column(data, spec.date_col, None)
        )

        outcome_name, exog_vars = _parse_ts_formula(formula, inferred_date_col)
        exog_vars = _expand_dot_notation(exog_vars, data, outcome_name, inferred_date_col)

        if outcome_name not in data.columns:
            raise ValueError(f"Outcome '{outcome_name}' not found in data")

        # ADAM's states are a time-indexed recursion, so row order must be date order.
        if inferred_date_col == "__index__":
            data = data.sort_index()
            dates = data.index.values
        else:
            data = data.sort_values(inferred_date_col).reset_index(drop=True)
            dates = data[inferred_date_col].values

        y = pd.Series(data[outcome_name].to_numpy(dtype=float))
        X = data[exog_vars].astype(float).reset_index(drop=True) if exog_vars else None

        args = spec.args
        model_string = args.get("model", "ZZZ")

        seasonal_period = args.get("seasonal_period")
        if seasonal_period is None:
            lags = [_infer_seasonal_period(dates)]
        elif isinstance(seasonal_period, (list, tuple, np.ndarray)):
            lags = [int(v) for v in seasonal_period]
        else:
            lags = [int(seasonal_period)]

        kwargs: Dict[str, Any] = {"model": model_string, "lags": lags}
        if "distribution" in args:
            kwargs["distribution"] = args["distribution"]
        if "orders" in args:
            kwargs["orders"] = args["orders"]
        for key in _ENGINE_PASSTHROUGH:
            if key in args and args[key] is not None:
                kwargs[key] = args[key]

        model = ADAM(**kwargs)
        model.fit(y, X)

        fitted = np.asarray(model.fitted, dtype=float).ravel()
        residuals = np.asarray(model.residuals, dtype=float).ravel()
        y_train = y.to_numpy(dtype=float)

        blueprint = {
            "formula": formula,
            "outcome_name": outcome_name,
            "exog_vars": exog_vars,
            "date_col": inferred_date_col,
        }

        fit_data = {
            "model": model,
            "outcome_name": outcome_name,
            "exog_vars": exog_vars,
            "date_col": inferred_date_col,
            "y_train": y_train,
            "fitted": fitted,
            "residuals": residuals,
            "dates": dates,
            "lags": lags,
            "model_name": str(model.model_name),
            "model_type": str(model.model_type),
            "error_type": str(model.error_type),
            "distribution": str(model.distribution_),
            "orders": model.orders,
            "coef_names": list(model.coef_names or []),
            "coef_values": np.asarray(model.coef, dtype=float).ravel(),
            "ic_name": str(args.get("ic", "AICc")),
            "nobs": int(model.nobs),
            "nparam": int(model.nparam),
        }

        return fit_data, blueprint

    def fit(self, spec: ModelSpec, molded) -> Dict[str, Any]:
        raise NotImplementedError(
            "adam_reg uses the raw time series path (fit_raw); the mold/forge path "
            "cannot preserve the date ordering ADAM's state recursion requires."
        )

    def predict(self, fit: ModelFit, molded, type: str) -> pd.DataFrame:
        raise NotImplementedError(
            "adam_reg uses the raw time series path (predict_raw); the mold/forge "
            "path cannot preserve the date ordering ADAM's state recursion requires."
        )

    def predict_raw(
        self,
        fit: ModelFit,
        new_data: pd.DataFrame,
        type: Literal["numeric", "class", "prob", "conf_int", "quantile"] = "numeric",
        alpha: Optional[Union[float, List[float]]] = None,
    ) -> pd.DataFrame:
        fit_data = fit.fit_data
        model = fit_data["model"]
        exog_vars = fit_data["exog_vars"]
        date_col = fit_data["date_col"]

        missing = [v for v in exog_vars if v not in new_data.columns]
        if missing:
            raise ValueError(
                f"new_data is missing exogenous variable(s) required by adam_reg: "
                f"{missing}. Required: {exog_vars}"
            )

        if date_col == "__index__":
            new_data = new_data.sort_index()
            requested_dates = new_data.index.values
        else:
            if date_col not in new_data.columns:
                raise ValueError(
                    f"new_data is missing the date column '{date_col}' used during training"
                )
            new_data = new_data.sort_values(date_col).reset_index(drop=True)
            requested_dates = new_data[date_col].values

        in_sample_mu, out_of_sample_mask = self._split_in_out(
            requested_dates, fit_data["dates"], fit_data["fitted"]
        )
        oos_positions = np.flatnonzero(out_of_sample_mask)

        want_interval = type == "conf_int"
        if want_interval:
            if alpha is None:
                a = 0.05
            elif isinstance(alpha, (list, tuple)):
                a = float(alpha[0])
            else:
                a = float(alpha)
            if not (0.0 < a < 1.0):
                raise ValueError(f"alpha must be in (0, 1), got {a}")
            level = 1.0 - a

        mu = np.asarray(in_sample_mu, dtype=float).copy()
        lower = np.full(len(mu), np.nan)
        upper = np.full(len(mu), np.nan)

        if len(oos_positions) > 0:
            h = int(oos_positions.max()) + 1 - int(oos_positions.min())
            start = int(oos_positions.min())
            X_future = None
            if exog_vars:
                X_future = (
                    new_data.iloc[start : start + h][exog_vars].astype(float).reset_index(drop=True)
                )
            forecast = model.predict(
                h,
                X=X_future,
                interval="prediction" if want_interval else "none",
                level=level if want_interval else 0.95,
            )
            fc_mean = np.asarray(forecast.mean, dtype=float).ravel()
            mu[oos_positions] = fc_mean[oos_positions - start]
            if want_interval:
                fc_lower = np.asarray(forecast.lower, dtype=float).ravel()
                fc_upper = np.asarray(forecast.upper, dtype=float).ravel()
                lower[oos_positions] = fc_lower[oos_positions - start]
                upper[oos_positions] = fc_upper[oos_positions - start]

        result = pd.DataFrame({".pred": mu})

        if want_interval:
            in_positions = np.flatnonzero(~out_of_sample_mask)
            if len(in_positions) > 0:
                # In-sample rows have no forecast distribution of their own; use
                # the fitted residual scale under the same interval level.
                from scipy.stats import norm

                z = float(norm.ppf(1.0 - a / 2.0))
                sigma = float(np.std(fit_data["residuals"]))
                lower[in_positions] = mu[in_positions] - z * sigma
                upper[in_positions] = mu[in_positions] + z * sigma
            result[".pred_lower"] = lower
            result[".pred_upper"] = upper

        return result

    def extract_outputs(self, fit: ModelFit) -> tuple:
        """Three-DataFrame output.

        ``coefficients`` carries one row per estimated ADAM parameter: the ETS
        smoothing parameters (``alpha``/``beta``/``gamma``/``phi``), the ARIMA
        polynomial terms and the exogenous regression coefficients, all under
        the ``term``/``estimate`` convention. ``stats`` carries rmse/mae/
        r_squared plus the information criteria ADAM uses for its ETS/ARIMA
        selection (AIC, AICc, BIC, BICc) and the log-likelihood.
        """
        fit_data = fit.fit_data
        model = fit_data["model"]
        y_train = fit_data["y_train"]
        fitted = fit_data["fitted"]
        residuals = fit_data["residuals"]
        dates = fit_data["dates"]

        model_name = fit.model_name if fit.model_name else fit.spec.model_type
        model_group_name = fit.model_group_name if fit.model_group_name else fit.spec.engine

        outputs = self._build_outputs_df(
            dates,
            y_train,
            fitted,
            residuals,
            split="train",
            model_name=model_name,
            model_group_name=model_group_name,
        )

        test_residuals = test_actuals = None
        if "test_predictions" in fit.evaluation_data:
            test_data = fit.evaluation_data["test_data"]
            test_preds = fit.evaluation_data["test_predictions"]
            outcome_col = fit.evaluation_data["outcome_col"]
            date_col = fit_data.get("date_col")

            test_actuals = test_data[outcome_col].to_numpy(dtype=float)
            test_predictions = test_preds[".pred"].to_numpy(dtype=float)
            test_residuals = test_actuals - test_predictions
            if date_col == "__index__":
                test_dates = test_data.index.values
            elif date_col and date_col in test_data.columns:
                test_dates = test_data[date_col].values
            else:
                test_dates = np.arange(len(test_actuals))

            outputs = pd.concat(
                [
                    outputs,
                    self._build_outputs_df(
                        test_dates,
                        test_actuals,
                        test_predictions,
                        test_residuals,
                        split="test",
                        model_name=model_name,
                        model_group_name=model_group_name,
                    ),
                ],
                ignore_index=True,
            )

        exog_vars = fit_data["exog_vars"]
        coef_names = fit_data["coef_names"]
        coef_values = fit_data["coef_values"]

        def _component(term: str) -> str:
            if term in ("alpha", "beta", "gamma", "phi", "delta") or term.startswith("gamma"):
                return "ets"
            if term.startswith(("phi", "theta")) and "[" in term:
                return "arima"
            if term in exog_vars or term.startswith("xreg"):
                return "regression"
            return "other"

        coef_rows = []
        for i, term in enumerate(coef_names):
            value = float(coef_values[i]) if i < len(coef_values) else float("nan")
            # smooth names regressor slopes xreg1..xregN in predictor order.
            label = term
            if term.startswith("xreg") and term[4:].isdigit():
                pos = int(term[4:]) - 1
                if 0 <= pos < len(exog_vars):
                    label = exog_vars[pos]
            coef_rows.append(
                {
                    "term": label,
                    "estimate": value,
                    "component": _component(label if label in exog_vars else term),
                    "model": fit.spec.model_type,
                    "model_group_name": fit.spec.engine,
                    "group": None,
                }
            )

        orders = fit_data["orders"] or {}
        for key, label in (
            ("ar", "arima_ar_order"),
            ("i", "arima_i_order"),
            ("ma", "arima_ma_order"),
        ):
            raw = orders.get(key)
            if raw is None:
                continue
            values = raw if isinstance(raw, (list, tuple, np.ndarray)) else [raw]
            for j, v in enumerate(values):
                coef_rows.append(
                    {
                        "term": f"{label}[lag{fit_data['lags'][j] if j < len(fit_data['lags']) else j + 1}]",
                        "estimate": float(v),
                        "component": "arima_order",
                        "model": fit.spec.model_type,
                        "model_group_name": fit.spec.engine,
                        "group": None,
                    }
                )

        coefficients = pd.DataFrame(
            coef_rows,
            columns=["term", "estimate", "component", "model", "model_group_name", "group"],
        )

        rmse = float(np.sqrt(np.mean(residuals**2)))
        mae = float(np.mean(np.abs(residuals)))
        y_var = float(np.var(y_train))
        r_squared = float(1 - np.var(residuals) / y_var) if y_var > 0 else float("nan")

        metrics: Dict[str, float] = {
            "rmse": rmse,
            "mae": mae,
            "r_squared": r_squared,
            "loglik": float(model.loglik),
            "aic": float(model.aic),
            "aicc": float(model.aicc),
            "bic": float(model.bic),
            "bicc": float(model.bicc),
            "sigma": float(model.sigma() if callable(model.sigma) else model.sigma),
            "n_params": float(fit_data["nparam"]),
        }

        stats = self._build_stats_df(
            metrics,
            split="train",
            model_name=model_name,
            model_group_name=model_group_name,
        )

        if test_residuals is not None:
            test_var = float(np.var(test_actuals))  # type: ignore[arg-type]
            stats = pd.concat(
                [
                    stats,
                    self._build_stats_df(
                        {
                            "rmse": float(np.sqrt(np.mean(test_residuals**2))),
                            "mae": float(np.mean(np.abs(test_residuals))),
                            "r_squared": (
                                float(1 - np.var(test_residuals) / test_var)
                                if test_var > 0
                                else float("nan")
                            ),
                        },
                        split="test",
                        model_name=model_name,
                        model_group_name=model_group_name,
                    ),
                ],
                ignore_index=True,
            )

        return outputs, coefficients, stats
