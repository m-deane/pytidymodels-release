"""Two-level temporal hierarchy using seasonal naive.

``bottom_up`` returns the base seasonal-naive forecast. ``average`` averages
that forecast with the aggregate-level seasonal-naive forecast after spreading
each aggregate step evenly across its block. This is a bounded reconciler,
not modeltime's thief implementation.
"""

from typing import Any, Dict, Literal, Optional

import numpy as np
import pandas as pd
from scipy.stats import norm

from py_parsnip.engine_registry import register_engine
from py_parsnip.engines.base_ts_engine import TimeSeriesEngine
from py_parsnip.model_spec import ModelFit, ModelSpec
from py_hardhat import MoldedData
from py_parsnip.utils import _parse_ts_formula
from py_parsnip.utils.metrics_utils import calculate_engine_metrics


def seasonal_naive(y: np.ndarray, period: int, horizon: int) -> np.ndarray:
    """Repeat the last complete season. Falls back to the last value."""
    y = np.asarray(y, dtype=float).ravel()
    if period < 1 or period > len(y):
        return np.full(horizon, y[-1], dtype=float)
    out = np.empty(horizon, dtype=float)
    for step in range(horizon):
        out[step] = y[-period + (step % period)]
    return out


def _aggregate(y: np.ndarray, period: int) -> np.ndarray:
    n_blocks = len(y) // period
    if n_blocks < 1:
        raise ValueError(
            "temporal_hierarchy needs at least {0} observations to aggregate".format(period)
        )
    trimmed = y[: n_blocks * period]
    return trimmed.reshape(n_blocks, period).sum(axis=1)  # type: ignore[no-any-return]


@register_engine("temporal_hierarchy", "parsnip")
class ParsnipTemporalHierarchyEngine(TimeSeriesEngine):
    """Raw-path two-level temporal hierarchy."""

    def fit(self, spec: ModelSpec, molded: MoldedData) -> Dict[str, Any]:
        raise NotImplementedError("temporal_hierarchy uses fit_raw() instead of fit()")

    def predict(self, fit: ModelFit, molded: MoldedData, type: str) -> pd.DataFrame:
        raise NotImplementedError("temporal_hierarchy uses predict_raw() instead of predict()")

    def fit_raw(
        self,
        spec: ModelSpec,
        data: pd.DataFrame,
        formula: str,
        date_col: Optional[str] = None,
        **kwargs,
    ):
        outcome_name, exog_vars = _parse_ts_formula(formula, date_col)  # type: ignore[arg-type]
        if exog_vars:
            raise ValueError(
                "temporal_hierarchy forecasts a single series and ignores predictors; "
                "got {0}".format(exog_vars)
            )
        if outcome_name not in data.columns:
            raise ValueError("Outcome '{0}' not found in data".format(outcome_name))

        seasonal_period = int(spec.args.get("seasonal_period", 12))
        agg_period = int(spec.args.get("agg_period", 3))
        method = spec.args.get("method", "bottom_up")
        if seasonal_period % agg_period != 0:
            raise ValueError(
                "agg_period ({0}) must divide seasonal_period ({1})".format(
                    agg_period, seasonal_period
                )
            )
        y = np.asarray(data[outcome_name].values, dtype=float)
        if np.isnan(y).any():
            raise ValueError("temporal_hierarchy does not accept missing outcome values")
        if len(y) < seasonal_period * 2:
            raise ValueError(
                "temporal_hierarchy needs at least {0} observations, got {1}".format(
                    seasonal_period * 2, len(y)
                )
            )
        aggregated = _aggregate(y, agg_period)
        agg_season = seasonal_period // agg_period
        if len(aggregated) < agg_season + 1:
            raise ValueError("aggregated series is too short for seasonal_period / agg_period")

        fitted = np.full(len(y), np.nan)
        if seasonal_period < len(y):
            for t in range(seasonal_period, len(y)):
                fitted[t] = y[t - seasonal_period]
        residuals = y - fitted

        if date_col == "__index__":
            dates = np.asarray(data.index.values)
        elif date_col is not None and date_col in data.columns:
            dates = np.asarray(data[date_col].values)
        else:
            dates = np.arange(len(y))

        fit_data = {
            "y_train": y,
            "aggregated": aggregated,
            "fitted": fitted,
            "residuals": residuals,
            "dates": dates,
            "outcome_name": outcome_name,
            "date_col": date_col,
            "seasonal_period": seasonal_period,
            "agg_period": agg_period,
            "agg_season": agg_season,
            "method": method,
            "n_obs": len(y),
        }
        blueprint = {
            "formula": formula,
            "outcome_name": outcome_name,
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
                "temporal_hierarchy supports type='numeric' or 'conf_int', got {0!r}".format(type)
            )
        info = fit.fit_data
        horizon = len(new_data)
        if horizon < 1:
            raise ValueError("temporal_hierarchy needs at least one row to forecast")
        y = np.asarray(info["y_train"], dtype=float)
        base = seasonal_naive(y, int(info["seasonal_period"]), horizon)
        if info["method"] == "bottom_up":
            preds = base
        elif info["method"] == "average":
            agg_period = int(info["agg_period"])
            n_agg = int(np.ceil(horizon / float(agg_period)))
            agg_fc = seasonal_naive(
                np.asarray(info["aggregated"], dtype=float), int(info["agg_season"]), n_agg
            )
            disagg = np.repeat(agg_fc / float(agg_period), agg_period)[:horizon]
            preds = 0.5 * (base + disagg)
        else:
            raise ValueError("Unknown temporal_hierarchy method {0!r}".format(info["method"]))

        result = pd.DataFrame({".pred": preds})
        if type == "conf_int":
            tail = 0.05 if alpha is None else float(alpha)
            if not 0 < tail < 1:
                raise ValueError("alpha must be in (0, 1), got {0}".format(alpha))
            residuals = np.asarray(info["residuals"], dtype=float)
            valid = residuals[np.isfinite(residuals)]
            scale = float(np.std(valid, ddof=1)) if valid.size > 1 else 0.0
            margin = float(norm.ppf(1.0 - tail / 2.0)) * scale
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
                "variable": ["seasonal_period", "agg_period"],
                "coefficient": [float(info["seasonal_period"]), float(info["agg_period"])],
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
        metrics["n_aggregate"] = float(len(info["aggregated"]))
        stats = self._build_stats_df(
            metrics, split="train", model_name=model_name, model_group_name=group_name
        )
        return outputs, coefficients, stats
