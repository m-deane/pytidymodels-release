"""statsmodels engine for ``unobs_comp_reg`` (UnobservedComponents)."""

import warnings
from typing import List, Literal, Optional, Union

import numpy as np
import pandas as pd
from scipy import stats as sps

from py_parsnip.engine_registry import register_engine
from py_parsnip.engines._ts_common import RawTSEngineBase, make_coef_table
from py_parsnip.engines.base_ts_engine import _alpha_to_col_name, _normalize_alpha
from py_parsnip.model_spec import ModelFit, ModelSpec


@register_engine("unobs_comp_reg", "statsmodels")
class StatsmodelsUnobsCompEngine(RawTSEngineBase):
    """Structural time-series (UnobservedComponents) engine (raw path)."""

    def fit_raw(self, spec: ModelSpec, data, formula, date_col=None, original_training_data=None):  # type: ignore[override]
        from statsmodels.tsa.statespace.structural import UnobservedComponents

        outcome, exog, dcol, y, dates = self._resolve(
            data, formula, date_col, original_training_data
        )
        a = spec.args
        n = len(y)
        X = data[exog].to_numpy(dtype=float) if exog else None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mod = UnobservedComponents(
                y,
                level=a["level"],
                seasonal=a.get("seasonal_period"),
                stochastic_seasonal=a.get("stochastic_seasonal", True),
                autoregressive=a.get("autoregressive"),
                exog=X,
            )
            if exog:
                mod.exog_names[:] = exog
            res = mod.fit(disp=False, maxiter=200)

        burn = max(int(res.loglikelihood_burn), 1)
        fitted = np.asarray(res.filter_results.forecasts[0], dtype=float).copy()
        fitted[:burn] = np.nan
        resid = y - fitted
        extra = {}
        for comp in ("level", "trend", "seasonal"):
            if getattr(res, comp, None) is not None:
                extra[comp] = np.asarray(getattr(res, comp).smoothed, dtype=float)

        ci = np.asarray(res.conf_int())
        prm, bse, tv, pvl = (np.asarray(v) for v in (res.params, res.bse, res.tvalues, res.pvalues))
        rows = [
            {
                "variable": nm,
                "coefficient": prm[i],
                "std_error": bse[i],
                "t_stat": tv[i],
                "p_value": pvl[i],
                "ci_0.025": ci[i, 0],
                "ci_0.975": ci[i, 1],
            }
            for i, nm in enumerate(res.model.param_names)
        ]
        stats = [
            {"metric": "log_likelihood", "value": float(res.llf), "split": "train"},
            {"metric": "aic", "value": float(res.aic), "split": "train"},
            {"metric": "bic", "value": float(res.bic), "split": "train"},
        ]
        fit_data = {
            "result": res,
            "outcome_name": outcome,
            "exog_vars": exog,
            "date_col": dcol,
            "n_obs": n,
            "y_train": y,
            "fitted": fitted,
            "residuals": resid,
            "dates": dates,
            "extra_outputs": extra,
            "coef_table": make_coef_table(rows),
            "extra_stats": stats,
        }
        return fit_data, {"formula": formula, "outcome_name": outcome, "date_col": dcol}

    def predict_raw(
        self,
        fit: ModelFit,
        new_data: pd.DataFrame,
        type: Literal["numeric", "class", "prob", "conf_int", "quantile"] = "numeric",
        alpha: Optional[Union[float, List[float]]] = None,
    ) -> pd.DataFrame:
        if type not in ("numeric", "conf_int", "quantile"):
            raise ValueError(f"unobs_comp_reg supports numeric/conf_int/quantile, got '{type}'")
        dates = self._pred_dates(fit, new_data)
        shortcut = self._maybe_in_sample(fit, new_data, dates, type, alpha)
        if shortcut is not None:
            return shortcut
        fd = fit.fit_data
        exog = fd["exog_vars"]
        Xn = None
        if exog:
            missing = [c for c in exog if c not in new_data.columns]
            if missing:
                raise ValueError(f"new_data is missing predictor columns: {missing}")
            Xn = new_data[exog].to_numpy(dtype=float)
        fc = fd["result"].get_forecast(steps=len(new_data), exog=Xn)
        mean = np.asarray(fc.predicted_mean, dtype=float)
        se = np.asarray(fc.se_mean, dtype=float)
        out = pd.DataFrame({".pred": mean})
        if type == "conf_int":
            z = sps.norm.ppf(0.95)
            out[".pred_lower"], out[".pred_upper"] = mean - z * se, mean + z * se
        elif type == "quantile":
            alphas = _normalize_alpha(alpha)
            if alphas is None:
                raise ValueError("alpha parameter is required for type='quantile'")
            for lev in alphas:
                out[_alpha_to_col_name(lev)] = mean + sps.norm.ppf(lev) * se
        out.index = dates
        return out
