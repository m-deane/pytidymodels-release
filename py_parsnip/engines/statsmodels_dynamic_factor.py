"""statsmodels DynamicFactor engine for dynamic_factor_reg."""

import warnings
from typing import Any, Dict, Literal, Optional

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.dynamic_factor import DynamicFactor

from py_parsnip.engine_registry import register_engine
from py_parsnip.engines.base_ts_engine import TimeSeriesEngine
from py_parsnip.engines.multivariate_formula import parse_multivariate_endog
from py_parsnip.model_spec import ModelFit, ModelSpec
from py_hardhat import MoldedData
from py_parsnip.utils.metrics_utils import calculate_engine_metrics


@register_engine("dynamic_factor_reg", "statsmodels")
class StatsmodelsDynamicFactorEngine(TimeSeriesEngine):
    """Raw-path dynamic factor model.

    Prediction intervals come from ``get_forecast().conf_int()``. Column
    names follow statsmodels (``lower {var}`` / ``upper {var}``).
    """

    def fit(self, spec: ModelSpec, molded: MoldedData) -> Dict[str, Any]:
        raise NotImplementedError("dynamic_factor_reg uses fit_raw() instead of fit()")

    def predict(self, fit: ModelFit, molded: MoldedData, type: str) -> pd.DataFrame:
        raise NotImplementedError("dynamic_factor_reg uses predict_raw() instead of predict()")

    def fit_raw(
        self,
        spec: ModelSpec,
        data: pd.DataFrame,
        formula: str,
        date_col: Optional[str] = None,
        **kwargs,
    ):
        y, exog, outcome_names, exog_vars, dates = parse_multivariate_endog(
            data, formula, date_col, min_outcomes=2
        )
        k_factors = int(spec.args.get("k_factors", 1))
        factor_order = int(spec.args.get("factor_order", 1))
        error_order = int(spec.args.get("error_order", 0))
        if k_factors >= len(outcome_names):
            raise ValueError(
                "k_factors ({0}) must be smaller than the number of outcomes ({1})".format(
                    k_factors, len(outcome_names)
                )
            )
        if len(y) < factor_order + 10:
            raise ValueError(
                "dynamic_factor_reg needs a longer series than {0} rows".format(len(y))
            )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = DynamicFactor(
                y,
                k_factors=k_factors,
                factor_order=factor_order,
                error_order=error_order,
                exog=exog,
            )
            results = model.fit(disp=False, maxiter=100)

        fitted = results.fittedvalues
        if isinstance(fitted, pd.DataFrame):
            fitted_values = fitted.to_numpy(dtype=float)
        else:
            fitted_values = np.asarray(fitted, dtype=float)
        actuals = np.asarray(y, dtype=float)
        n_fit = min(len(actuals), len(fitted_values))
        actuals = actuals[-n_fit:]
        fitted_values = fitted_values[-n_fit:]
        residuals = actuals - fitted_values
        dates_fit = np.asarray(dates)[-n_fit:]

        params = results.params
        if isinstance(params, pd.Series):
            coef_names = [str(name) for name in params.index]
            coef_values = np.asarray(params, dtype=float)
        else:
            coef_values = np.asarray(params, dtype=float).ravel()
            coef_names = ["p{0}".format(i) for i in range(len(coef_values))]

        fit_data = {
            "results": results,
            "y_train": actuals,
            "fitted": fitted_values,
            "residuals": residuals,
            "dates": dates_fit,
            "outcome_names": outcome_names,
            "exog_vars": exog_vars,
            "date_col": date_col,
            "coef_names": coef_names,
            "coef_values": coef_values,
            "n_obs": int(len(y)),
        }
        blueprint = {
            "formula": formula,
            "outcome_names": outcome_names,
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
                "dynamic_factor_reg supports type='numeric' or 'conf_int', got {0!r}".format(type)
            )
        info = fit.fit_data
        steps = len(new_data)
        if steps < 1:
            raise ValueError("dynamic_factor_reg needs at least one row to forecast")
        exog_vars = info["exog_vars"]
        exog = None
        if exog_vars:
            missing = [col for col in exog_vars if col not in new_data.columns]
            if missing:
                raise ValueError(
                    "dynamic_factor_reg new_data is missing exogenous columns {0}".format(missing)
                )
            exog = new_data[exog_vars]
        results = info["results"]
        names = info["outcome_names"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            forecast = results.get_forecast(steps=steps, exog=exog)
            point = np.asarray(forecast.predicted_mean, dtype=float)
            lower = upper = None
            if type == "conf_int":
                tail = 0.05 if alpha is None else float(alpha)
                if not 0 < tail < 1:
                    raise ValueError("alpha must be in (0, 1), got {0}".format(alpha))
                ci = forecast.conf_int(alpha=tail)
                lower = np.column_stack(
                    [np.asarray(ci["lower {0}".format(name)], dtype=float) for name in names]
                )
                upper = np.column_stack(
                    [np.asarray(ci["upper {0}".format(name)], dtype=float) for name in names]
                )

        frame = {".pred_{0}".format(name): point[:, i] for i, name in enumerate(names)}
        if lower is not None:
            for i, name in enumerate(names):
                frame[".pred_{0}_lower".format(name)] = lower[:, i]
                frame[".pred_{0}_upper".format(name)] = upper[:, i]  # type: ignore[index]
        result = pd.DataFrame(frame)
        date_col = info.get("date_col")
        if date_col == "__index__":
            result.index = new_data.index
        elif date_col and date_col in new_data.columns:
            result.index = new_data[date_col]
        return result

    def extract_outputs(self, fit: ModelFit):
        info = fit.fit_data
        names = info["outcome_names"]
        actuals = np.asarray(info["y_train"], dtype=float)
        fitted = np.asarray(info["fitted"], dtype=float)
        residuals = np.asarray(info["residuals"], dtype=float)
        dates = info["dates"]
        model_name = fit.model_name if fit.model_name else fit.spec.model_type
        group_name = fit.model_group_name if fit.model_group_name else ""
        frames = []
        metrics = {}
        for i, name in enumerate(names):
            frame = pd.DataFrame(
                {
                    "outcome_variable": name,
                    "date": dates if dates is not None else np.arange(len(actuals)),
                    "actuals": actuals[:, i],
                    "fitted": fitted[:, i],
                    "forecast": fitted[:, i],
                    "residuals": residuals[:, i],
                    "split": "train",
                }
            )
            frame["model"] = model_name
            frame["model_group_name"] = group_name
            frame["group"] = "global"
            frames.append(frame)
            series_metrics = calculate_engine_metrics(actuals[:, i], fitted[:, i], residuals[:, i])
            for key, value in series_metrics.items():
                metrics["{0}_{1}".format(name, key)] = value
        outputs = pd.concat(frames, ignore_index=True)
        coefficients = pd.DataFrame(
            {
                "variable": info["coef_names"],
                "coefficient": np.asarray(info["coef_values"], dtype=float),
                "std_error": np.nan,
                "t_stat": np.nan,
                "p_value": np.nan,
            }
        )
        coefficients["model"] = model_name
        coefficients["model_group_name"] = group_name
        coefficients["group"] = "global"
        stats = self._build_stats_df(
            metrics, split="train", model_name=model_name, model_group_name=group_name
        )
        return outputs, coefficients, stats
