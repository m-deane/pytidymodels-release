"""sklearn MLP engine for nnetar_reg.

Fits one or more ``MLPRegressor`` models on non-seasonal and seasonal lags
of the outcome, then forecasts by recursion. ``repeats`` networks are
averaged. Intervals, when requested, are a constant band from the in-sample
residual standard deviation (optimistic relative to split conformal).
"""

import warnings
from typing import Any, Dict, List, Literal, Optional

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from py_parsnip.engine_registry import register_engine
from py_parsnip.engines.base_ts_engine import TimeSeriesEngine
from py_parsnip.model_spec import ModelFit, ModelSpec
from py_hardhat import MoldedData
from py_parsnip.utils import _expand_dot_notation, _parse_ts_formula
from py_parsnip.utils.metrics_utils import calculate_engine_metrics


def _max_lag(p: int, period: int, seasonal_ar: int) -> int:
    seasonal = period * seasonal_ar if period and seasonal_ar else 0
    return max(p, seasonal)


def _design_row(history: np.ndarray, p: int, period: int, seasonal_ar: int, exog_row):
    feats: List[float] = []
    for lag in range(1, p + 1):
        feats.append(float(history[-lag]))
    if period and seasonal_ar:
        for k in range(1, seasonal_ar + 1):
            feats.append(float(history[-k * period]))
    if exog_row is not None:
        feats.extend([float(v) for v in np.asarray(exog_row, dtype=float).ravel()])
    return np.asarray(feats, dtype=float)


def _feature_names(p: int, period: int, seasonal_ar: int, exog_vars: List[str]) -> List[str]:
    names = ["lag_{0}".format(lag) for lag in range(1, p + 1)]
    if period and seasonal_ar:
        for k in range(1, seasonal_ar + 1):
            names.append("seasonal_lag_{0}".format(k * period))
    names.extend(list(exog_vars))
    return names


@register_engine("nnetar_reg", "sklearn")
class SklearnNnetarEngine(TimeSeriesEngine):
    """Raw-path nnetar engine."""

    def fit(self, spec: ModelSpec, molded: MoldedData) -> Dict[str, Any]:
        raise NotImplementedError("nnetar_reg uses fit_raw() instead of fit()")

    def predict(self, fit: ModelFit, molded: MoldedData, type: str) -> pd.DataFrame:
        raise NotImplementedError("nnetar_reg uses predict_raw() instead of predict()")

    def fit_raw(
        self,
        spec: ModelSpec,
        data: pd.DataFrame,
        formula: str,
        date_col: Optional[str] = None,
        **kwargs,
    ):
        args = spec.args
        p = int(args.get("non_seasonal_ar", 2))
        period = int(args.get("seasonal_period") or 0)
        seasonal_ar = int(args.get("seasonal_ar") or 0)
        hidden = int(args.get("hidden_units", 2))
        decay = float(args.get("decay", 0.1))
        repeats = int(args.get("repeats", 1))
        max_iter = int(args.get("max_iter", 200))
        if period <= 0:
            period = 0
            seasonal_ar = 0

        outcome_name, exog_vars = _parse_ts_formula(formula, date_col)  # type: ignore[arg-type]
        exog_vars = _expand_dot_notation(exog_vars, data, outcome_name, date_col)  # type: ignore[arg-type]
        exog_vars = [col for col in exog_vars if col != outcome_name]
        if outcome_name not in data.columns:
            raise ValueError("Outcome '{0}' not found in data".format(outcome_name))

        y = np.asarray(data[outcome_name].values, dtype=float)
        if np.isnan(y).any():
            raise ValueError("nnetar_reg does not accept missing outcome values")
        exog = data[exog_vars].to_numpy(dtype=float) if exog_vars else None
        max_lag = _max_lag(p, period, seasonal_ar)
        if len(y) <= max_lag + 2:
            raise ValueError(
                "nnetar_reg needs more than {0} observations, got {1}".format(max_lag + 2, len(y))
            )

        rows = []
        targets = []
        for t in range(max_lag, len(y)):
            exog_row = None if exog is None else exog[t]
            rows.append(_design_row(y[:t], p, period, seasonal_ar, exog_row))
            targets.append(y[t])
        x_train = np.vstack(rows)
        y_train_lag = np.asarray(targets, dtype=float)

        scaler = StandardScaler()
        x_scaled = scaler.fit_transform(x_train)

        models = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for seed in range(repeats):
                model = MLPRegressor(
                    hidden_layer_sizes=(hidden,),
                    alpha=decay,
                    max_iter=max_iter,
                    random_state=seed,
                    early_stopping=False,
                )
                model.fit(x_scaled, y_train_lag)
                models.append(model)

        fitted = np.full(len(y), np.nan)
        fitted_lag = np.mean(
            [model.predict(x_scaled) for model in models],
            axis=0,
        )
        fitted[max_lag:] = fitted_lag
        residuals = y - fitted

        if date_col == "__index__":
            dates = np.asarray(data.index.values)
        elif date_col is not None and date_col in data.columns:
            dates = np.asarray(data[date_col].values)
        else:
            dates = np.arange(len(y))

        names = _feature_names(p, period, seasonal_ar, exog_vars)
        # Mean absolute input weight across repeats, as a lag importance.
        weights = []
        for model in models:
            coef = np.asarray(model.coefs_[0], dtype=float)
            weights.append(np.mean(np.abs(coef), axis=1))
        importance = np.mean(np.vstack(weights), axis=0)

        fit_data = {
            "models": models,
            "scaler": scaler,
            "y_train": y,
            "exog_train": exog,
            "fitted": fitted,
            "residuals": residuals,
            "dates": dates,
            "outcome_name": outcome_name,
            "exog_vars": exog_vars,
            "date_col": date_col,
            "p": p,
            "period": period,
            "seasonal_ar": seasonal_ar,
            "feature_names": names,
            "importance": importance,
            "n_obs": len(y),
        }
        blueprint = {
            "formula": formula,
            "outcome_name": outcome_name,
            "exog_vars": exog_vars,
            "date_col": date_col,
        }
        return fit_data, blueprint

    def predict_raw(
        self,
        fit: ModelFit,
        new_data: pd.DataFrame,
        type: Literal["numeric", "class", "prob", "conf_int", "quantile"] = "numeric",
        alpha: Optional[float] = 0.05,  # type: ignore[override]
    ) -> pd.DataFrame:
        if type not in ("numeric", "conf_int"):
            raise ValueError(
                "nnetar_reg supports type='numeric' or 'conf_int', got {0!r}".format(type)
            )

        info = fit.fit_data
        horizon = len(new_data)
        if horizon < 1:
            raise ValueError("nnetar_reg needs at least one row to forecast")

        exog_vars = info["exog_vars"]
        future_exog = None
        if exog_vars:
            missing = [col for col in exog_vars if col not in new_data.columns]
            if missing:
                raise ValueError(
                    "nnetar_reg was fit with exogenous columns {0}; new_data is missing {1}".format(
                        exog_vars, missing
                    )
                )
            future_exog = new_data[exog_vars].to_numpy(dtype=float)
            if len(future_exog) < horizon:
                raise ValueError("new_data exogenous rows do not cover the horizon")

        history = list(np.asarray(info["y_train"], dtype=float))
        preds = np.empty(horizon, dtype=float)
        p = info["p"]
        period = info["period"]
        seasonal_ar = info["seasonal_ar"]
        scaler = info["scaler"]
        models = info["models"]
        for step in range(horizon):
            exog_row = None if future_exog is None else future_exog[step]
            row = _design_row(np.asarray(history, dtype=float), p, period, seasonal_ar, exog_row)
            scaled = scaler.transform(row.reshape(1, -1))
            pred = float(np.mean([model.predict(scaled)[0] for model in models]))
            preds[step] = pred
            history.append(pred)

        result = pd.DataFrame({".pred": preds})
        if type == "conf_int":
            tail = 0.05 if alpha is None else float(alpha)
            if not 0 < tail < 1:
                raise ValueError("alpha must be in (0, 1), got {0}".format(alpha))
            residuals = np.asarray(info["residuals"], dtype=float)
            valid = residuals[np.isfinite(residuals)]
            scale = float(np.std(valid, ddof=1)) if valid.size > 1 else 0.0
            margin = float(norm.ppf(1 - tail / 2.0)) * scale
            result[".pred_lower"] = preds - margin
            result[".pred_upper"] = preds + margin

        date_col = info.get("date_col")
        if date_col == "__index__":
            result.index = new_data.index
        elif date_col and date_col in new_data.columns:
            result.index = new_data[date_col]
        return result

    def extract_outputs(self, fit: ModelFit):
        info = fit.fit_data
        y = np.asarray(info["y_train"], dtype=float)
        fitted = np.asarray(info["fitted"], dtype=float)
        residuals = np.asarray(info["residuals"], dtype=float)
        model_name = fit.model_name if fit.model_name else fit.spec.model_type
        group_name = fit.model_group_name if fit.model_group_name else ""
        outputs = self._build_outputs_df(
            info.get("dates"),
            y,
            fitted,
            residuals,
            split="train",
            model_name=model_name,
            model_group_name=group_name,
        )
        coefficients = pd.DataFrame(
            {
                "variable": info["feature_names"],
                "coefficient": np.asarray(info["importance"], dtype=float),
                "std_error": np.nan,
                "t_stat": np.nan,
                "p_value": np.nan,
            }
        )
        coefficients["model"] = model_name
        coefficients["model_group_name"] = group_name
        coefficients["group"] = "global"
        valid = np.isfinite(fitted)
        metrics = calculate_engine_metrics(y[valid], fitted[valid], residuals[valid])
        stats = self._build_stats_df(
            metrics,
            split="train",
            model_name=model_name,
            model_group_name=group_name,
        )
        return outputs, coefficients, stats
