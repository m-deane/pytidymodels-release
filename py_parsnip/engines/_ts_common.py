"""Shared helpers for the variance / regime / unobserved-components raw-path engines.

Used by ``arch_garch``, ``statsmodels_markov_switch`` and ``statsmodels_unobs_comp``.
Centralises formula/date resolution and the three-DataFrame ``extract_outputs``
assembly so each engine only supplies its model-specific pieces.

Engines store in ``fit_data``:
  ``extra_outputs`` : {column: array aligned to training rows}  (documented extra columns)
  ``coef_table``    : DataFrame with the standard coefficient columns
  ``extra_stats``   : list of {"metric", "value", "split"} rows
"""

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from py_parsnip.engines.base_ts_engine import TimeSeriesEngine
from py_parsnip.model_spec import ModelFit, ModelSpec
from py_parsnip.utils import _expand_dot_notation, _infer_date_column, _parse_ts_formula

COEF_COLUMNS = [
    "variable",
    "coefficient",
    "std_error",
    "t_stat",
    "p_value",
    "ci_0.025",
    "ci_0.975",
    "vif",
]


def make_coef_table(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    """Build a coefficient table; missing columns are NaN."""
    df = pd.DataFrame(rows)
    for col in COEF_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    return df[COEF_COLUMNS]


class RawTSEngineBase(TimeSeriesEngine):
    """Base for raw-path engines that share formula parsing and output assembly."""

    def fit(self, spec: ModelSpec, molded) -> Dict[str, Any]:
        raise NotImplementedError(f"{spec.model_type} uses fit_raw() instead of fit()")

    def predict(self, fit: ModelFit, molded, type: str) -> pd.DataFrame:
        raise NotImplementedError("raw-path engine: use predict_raw()")

    # ------------------------------------------------------------------ fit helpers
    def _resolve(
        self, data: pd.DataFrame, formula: str, date_col, original_training_data=None
    ) -> Tuple[str, List[str], str, np.ndarray, np.ndarray]:
        """Return (outcome, exog_vars, date_col, y, dates)."""
        if date_col is None:
            try:
                date_col = _infer_date_column(data, spec_date_col=None, fit_date_col=None)
            except ValueError:
                if original_training_data is None:
                    raise
                date_col = _infer_date_column(
                    original_training_data, spec_date_col=None, fit_date_col=None
                )
                if date_col != "__index__" and date_col not in data.columns:
                    data = data.copy()
                    data[date_col] = original_training_data[date_col].iloc[-len(data) :].values
        outcome, exog = _parse_ts_formula(formula, date_col)
        exog = _expand_dot_notation(exog, data, outcome, date_col)
        if outcome not in data.columns:
            raise ValueError(f"Outcome '{outcome}' not found in data")
        y = data[outcome].to_numpy(dtype=float)
        dates = data.index.values if date_col == "__index__" else data[date_col].values
        return outcome, list(exog), date_col, y, dates

    def _pred_dates(self, fit: ModelFit, new_data: pd.DataFrame):
        col = _infer_date_column(
            new_data, spec_date_col=None, fit_date_col=fit.fit_data.get("date_col")
        )
        return new_data.index if col == "__index__" else new_data[col]

    # --------------------------------------------------------------- output assembly
    def _test_block(self, fit: ModelFit, test_actuals, test_preds: pd.DataFrame):
        """Hook: return (extra test columns dict, extra stats rows). Default none."""
        return {}, []

    def extract_outputs(self, fit: ModelFit) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        fd = fit.fit_data
        name = fit.model_name if fit.model_name else fit.spec.model_type
        gname = fit.model_group_name if fit.model_group_name else ""
        y, fitted, resid, dates = fd["y_train"], fd["fitted"], fd["residuals"], fd["dates"]

        frames = []
        train = pd.DataFrame(
            {
                "date": dates,
                "actuals": y,
                "fitted": fitted,
                "forecast": np.asarray(fitted, dtype=float),
                "residuals": resid,
                "split": "train",
            }
        )
        for col, arr in fd.get("extra_outputs", {}).items():
            train[col] = np.asarray(arr, dtype=float)
        frames.append(train)

        stats_rows: List[Dict[str, Any]] = []
        valid = ~(np.isnan(y) | np.isnan(fitted))
        if valid.any():
            for m, v in self._calculate_metrics(y[valid], fitted[valid]).items():
                stats_rows.append({"metric": m, "value": v, "split": "train"})
        stats_rows.extend(fd.get("extra_stats", []))

        ev = fit.evaluation_data
        if "test_predictions" in ev:
            td, tp, oc = ev["test_data"], ev["test_predictions"], ev["outcome_col"]
            actual = self._test_actuals(fit, td[oc].to_numpy(dtype=float))
            pred = tp[".pred"].to_numpy(dtype=float)
            dc = fd.get("date_col")
            if dc == "__index__":
                tdates = td.index.values
            elif dc in td.columns:
                tdates = td[dc].values
            else:
                tdates = np.arange(len(actual))
            test = pd.DataFrame(
                {
                    "date": tdates,
                    "actuals": actual,
                    "fitted": pred,
                    "forecast": pred,
                    "residuals": actual - pred,
                    "split": "test",
                }
            )
            extra_cols, extra_stats = self._test_block(fit, actual, tp)
            for col, arr in extra_cols.items():
                test[col] = np.asarray(arr, dtype=float)
            frames.append(test)
            ok = ~(np.isnan(actual) | np.isnan(pred))
            if ok.any():
                for m, v in self._calculate_metrics(actual[ok], pred[ok]).items():
                    stats_rows.append({"metric": m, "value": v, "split": "test"})
            stats_rows.extend(extra_stats)

        outputs = pd.concat(frames, ignore_index=True)
        outputs["date"] = pd.to_datetime(outputs["date"])
        for df in (outputs,):
            df["model"] = name
            df["model_group_name"] = gname
            df["group"] = "global"

        coefficients = fd["coef_table"].copy()
        coefficients["model"] = name
        coefficients["model_group_name"] = gname
        coefficients["group"] = "global"

        stats_rows.extend(
            [
                {"metric": "formula", "value": fit.blueprint.get("formula", ""), "split": ""},
                {"metric": "model_type", "value": fit.spec.model_type, "split": ""},
                {"metric": "n_obs_train", "value": fd.get("n_obs", len(y)), "split": "train"},
            ]
        )
        stats = pd.DataFrame(stats_rows)
        stats["model"] = name
        stats["model_group_name"] = gname
        stats["group"] = "global"
        return outputs, coefficients, stats

    def _test_actuals(self, fit: ModelFit, raw_actuals: np.ndarray) -> np.ndarray:
        """Hook: map raw test outcome to the modelled series (identity by default)."""
        return raw_actuals

    @staticmethod
    def _interval_frame(index, mean, lower, upper) -> pd.DataFrame:
        out = pd.DataFrame({".pred": mean, ".pred_lower": lower, ".pred_upper": upper})
        if index is not None:
            out.index = index
        return out
