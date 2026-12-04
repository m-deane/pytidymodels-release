"""statsmodels VECM engine for vecm_reg."""

import warnings
from typing import Any, Dict, Literal, Optional

import numpy as np
import pandas as pd
from statsmodels.tsa.vector_ar.vecm import VECM

from py_parsnip.engine_registry import register_engine
from py_parsnip.engines.base_ts_engine import TimeSeriesEngine
from py_parsnip.engines.multivariate_formula import parse_multivariate_endog
from py_parsnip.model_spec import ModelFit, ModelSpec
from py_hardhat import MoldedData
from py_parsnip.utils.metrics_utils import calculate_engine_metrics


def _future_exog(new_data: pd.DataFrame, exog_vars, steps: int, date_col):
    if not exog_vars:
        return None
    missing = [col for col in exog_vars if col not in new_data.columns]
    if missing:
        raise ValueError("vecm_reg new_data is missing exogenous columns {0}".format(missing))
    frame = new_data[exog_vars]
    if len(frame) < steps:
        raise ValueError("vecm_reg new_data has fewer exogenous rows than the horizon")
    return np.asarray(frame.iloc[:steps], dtype=float)


@register_engine("vecm_reg", "statsmodels")
class StatsmodelsVECMEngine(TimeSeriesEngine):
    """Raw-path VECM. Forecast intervals use statsmodels' ``alpha`` as a
    confidence *level*, so a parsnip tail probability of 0.05 is passed as 0.95.
    """

    def fit(self, spec: ModelSpec, molded: MoldedData) -> Dict[str, Any]:
        raise NotImplementedError("vecm_reg uses fit_raw() instead of fit()")

    def predict(self, fit: ModelFit, molded: MoldedData, type: str) -> pd.DataFrame:
        raise NotImplementedError("vecm_reg uses predict_raw() instead of predict()")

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
        k_ar_diff = int(spec.args.get("k_ar_diff", 1))
        coint_rank = int(spec.args.get("coint_rank", 1))
        deterministic = spec.args.get("deterministic", "n")
        if coint_rank >= len(outcome_names):
            raise ValueError(
                "coint_rank ({0}) must be smaller than the number of outcomes ({1})".format(
                    coint_rank, len(outcome_names)
                )
            )
        if len(y) < k_ar_diff + coint_rank + 8:
            raise ValueError(
                "vecm_reg needs a longer series than {0} rows for these orders".format(len(y))
            )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = VECM(
                y,
                exog=None if exog is None else np.asarray(exog, dtype=float),
                k_ar_diff=k_ar_diff,
                coint_rank=coint_rank,
                deterministic=deterministic,
            )
            results = model.fit()

        fitted = np.asarray(results.fittedvalues, dtype=float)
        n_fit = fitted.shape[0]
        actuals = np.asarray(y, dtype=float)[-n_fit:]
        residuals = actuals - fitted
        dates_fit = np.asarray(dates)[-n_fit:]

        coef_rows = []
        beta = np.asarray(getattr(results, "beta", np.empty((0, 0))), dtype=float)
        for col in range(beta.shape[1] if beta.ndim == 2 else 0):
            for row, name in enumerate(outcome_names[: beta.shape[0]]):
                coef_rows.append(("beta_{0}_{1}".format(name, col), float(beta[row, col])))
        alpha = np.asarray(getattr(results, "alpha", np.empty((0, 0))), dtype=float)
        for col in range(alpha.shape[1] if alpha.ndim == 2 else 0):
            for row, name in enumerate(outcome_names[: alpha.shape[0]]):
                coef_rows.append(("alpha_{0}_{1}".format(name, col), float(alpha[row, col])))

        fit_data = {
            "results": results,
            "y_train": actuals,
            "y_full": np.asarray(y, dtype=float),
            "fitted": fitted,
            "residuals": residuals,
            "dates": dates_fit,
            "outcome_names": outcome_names,
            "exog_vars": exog_vars,
            "date_col": date_col,
            "coef_rows": coef_rows,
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
                "vecm_reg supports type='numeric' or 'conf_int', got {0!r}".format(type)
            )
        info = fit.fit_data
        steps = len(new_data)
        if steps < 1:
            raise ValueError("vecm_reg needs at least one row to forecast")
        exog_fc = _future_exog(new_data, info["exog_vars"], steps, info.get("date_col"))
        results = info["results"]
        names = info["outcome_names"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if type == "numeric":
                point = np.asarray(results.predict(steps=steps, exog_fc=exog_fc), dtype=float)
                lower = upper = None
            else:
                tail = 0.05 if alpha is None else float(alpha)
                if not 0 < tail < 1:
                    raise ValueError("alpha must be in (0, 1), got {0}".format(alpha))
                # statsmodels treats this alpha as a confidence level, not a tail.
                level = 1.0 - tail
                interval = results.predict(steps=steps, alpha=level, exog_fc=exog_fc)
                # statsmodels 0.14 returns a plain (point, lower, upper) tuple.
                # 0.15 wraps the same three arrays in ForecastInterval.
                if hasattr(interval, "point_forecast"):
                    point = np.asarray(interval.point_forecast, dtype=float)
                    lower = np.asarray(interval.forc_lower, dtype=float)
                    upper = np.asarray(interval.forc_upper, dtype=float)
                else:
                    point = np.asarray(interval[0], dtype=float)
                    lower = np.asarray(interval[1], dtype=float)
                    upper = np.asarray(interval[2], dtype=float)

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
        coef_rows = info.get("coef_rows") or []
        coefficients = pd.DataFrame(
            {
                "variable": [row[0] for row in coef_rows] or ["none"],
                "coefficient": [row[1] for row in coef_rows] or [np.nan],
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
