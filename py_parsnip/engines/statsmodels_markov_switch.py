"""statsmodels engine for ``markov_switch_reg`` (MarkovRegression / MarkovAutoregression)."""

import re
import warnings
from typing import List, Literal, Optional, Union

import numpy as np
import pandas as pd
from scipy import optimize, stats as sps

from py_parsnip.engine_registry import register_engine
from py_parsnip.engines._ts_common import RawTSEngineBase, make_coef_table
from py_parsnip.engines.base_ts_engine import _alpha_to_col_name, _normalize_alpha
from py_parsnip.model_spec import ModelFit, ModelSpec


def _pad(arr, n, lead):
    out = np.full(n, np.nan)
    out[lead:] = np.asarray(arr, dtype=float)
    return out


def _mixture_quantile(q, w, mu, sd):
    f = lambda x: float(np.sum(w * sps.norm.cdf(x, mu, sd)) - q)  # noqa: E731
    lo, hi = float(np.min(mu - 10 * sd)), float(np.max(mu + 10 * sd))
    return optimize.brentq(f, lo, hi)


@register_engine("markov_switch_reg", "statsmodels")
class StatsmodelsMarkovSwitchEngine(RawTSEngineBase):
    """Hamilton Markov-switching regression/autoregression (raw path)."""

    def fit_raw(self, spec: ModelSpec, data, formula, date_col=None, original_training_data=None):  # type: ignore[override]
        from statsmodels.tsa.regime_switching.markov_autoregression import MarkovAutoregression
        from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

        outcome, exog, dcol, y, dates = self._resolve(
            data, formula, date_col, original_training_data
        )
        a = spec.args
        k, order = a["k_regimes"], a["order"]
        n = len(y)
        if np.isnan(y).any():
            raise ValueError("markov_switch_reg does not accept missing outcome values")
        state = np.random.get_state()
        np.random.seed(0)  # deterministic start-value search
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if order == 0:
                    X = data[exog].astype(float).reset_index(drop=True) if exog else None
                    mod = MarkovRegression(
                        pd.Series(y, name=outcome),
                        k_regimes=k,
                        trend="c",
                        exog=X,
                        switching_variance=a["switching_variance"],
                        switching_exog=a["switching_exog"],
                    )
                else:
                    if exog:
                        warnings.warn(
                            f"markov_switch_reg(order>0) ignores predictors {exog}",
                            UserWarning,
                            stacklevel=2,
                        )
                    mod = MarkovAutoregression(
                        y,
                        k_regimes=k,
                        order=order,
                        switching_ar=False,
                        switching_variance=a["switching_variance"],
                    )
                res = mod.fit(search_reps=a["search_reps"], disp=False)
        finally:
            np.random.set_state(state)

        lead = n - len(res.smoothed_marginal_probabilities)
        smooth = np.asarray(res.smoothed_marginal_probabilities).reshape(-1, k)
        filt = np.asarray(res.filtered_marginal_probabilities).reshape(-1, k)
        # expected value under filtered regime probabilities (one-step-ahead mean)
        fitted = _pad(np.asarray(res.predict()).ravel(), n, lead)
        resid = y - fitted
        extra = {f"prob_regime_{j}": _pad(smooth[:, j], n, lead) for j in range(k)}
        extra["regime"] = _pad(smooth.argmax(axis=1), n, lead)

        names = [self._rename(nm, exog if order == 0 else []) for nm in res.model.param_names]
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
            for i, nm in enumerate(names)
        ]
        dur = np.asarray(res.expected_durations).ravel()
        stats = [
            {"metric": "log_likelihood", "value": float(res.llf), "split": "train"},
            {"metric": "aic", "value": float(res.aic), "split": "train"},
            {"metric": "bic", "value": float(res.bic), "split": "train"},
        ] + [
            {"metric": f"expected_duration_regime_{j}", "value": float(dur[j]), "split": "train"}
            for j in range(k)
        ]
        fit_data = {
            "result": res,
            "outcome_name": outcome,
            "exog_vars": exog if order == 0 else [],
            "date_col": dcol,
            "n_obs": n,
            "y_train": y,
            "fitted": fitted,
            "residuals": resid,
            "dates": dates,
            "last_filtered": filt[-1],
            "extra_outputs": extra,
            "coef_table": make_coef_table(rows),
            "extra_stats": stats,
        }
        return fit_data, {"formula": formula, "outcome_name": outcome, "date_col": dcol}

    @staticmethod
    def _rename(nm, exog):
        """statsmodels names exog params x1, x2, ...; map them back to formula names."""
        m = re.match(r"^x(\d+)(.*)$", nm)
        if m and int(m.group(1)) <= len(exog):
            return exog[int(m.group(1)) - 1] + m.group(2)
        return nm

    def _regime_moments(self, fit, new_data, h):
        fd = fit.fit_data
        res = fd["result"]
        k = fit.spec.args["k_regimes"]
        p = res.params
        pn = [self._rename(nm, fd["exog_vars"]) for nm in res.model.param_names]
        pv = dict(zip(pn, np.asarray(p)))
        sw_exog = fit.spec.args["switching_exog"]
        missing = [c for c in fd["exog_vars"] if c not in new_data.columns]
        if missing:
            raise ValueError(f"new_data is missing predictor columns: {missing}")
        mu = np.zeros((h, k))
        sd = np.zeros(k)
        for j in range(k):
            m = np.full(h, pv[f"const[{j}]"])
            for x in fd["exog_vars"]:
                if sw_exog:
                    beta = pv[f"{x}[{j}]"]
                else:  # statsmodels labels a shared slope with a single regime suffix
                    beta = next(v for key, v in pv.items() if key == x or key.startswith(f"{x}["))
                m = m + beta * new_data[x].to_numpy(dtype=float)
            mu[:, j] = m
            sd[j] = np.sqrt(pv[f"sigma2[{j}]"] if f"sigma2[{j}]" in pv else pv["sigma2"])
        P = np.asarray(res.regime_transition).reshape(k, k)  # columns: from-state
        pi = fd["last_filtered"].copy()
        probs = np.zeros((h, k))
        for t in range(h):
            pi = P @ pi
            probs[t] = pi
        return mu, sd, probs

    def predict_raw(
        self,
        fit: ModelFit,
        new_data: pd.DataFrame,
        type: Literal["numeric", "class", "prob", "conf_int", "quantile"] = "numeric",
        alpha: Optional[Union[float, List[float]]] = None,
    ) -> pd.DataFrame:
        if type not in ("numeric", "conf_int", "quantile"):
            raise ValueError(f"markov_switch_reg supports numeric/conf_int/quantile, got '{type}'")
        dates = self._pred_dates(fit, new_data)
        shortcut = self._maybe_in_sample(fit, new_data, dates, type, alpha)
        if shortcut is not None:
            return shortcut
        if fit.spec.args["order"] > 0:
            raise NotImplementedError(
                "markov_switch_reg forecasts beyond the training window are only available "
                "for order=0 (MarkovRegression)"
            )
        h = len(new_data)
        mu, sd, probs = self._regime_moments(fit, new_data, h)
        mean = (probs * mu).sum(axis=1)
        out = pd.DataFrame({".pred": mean})

        def q(level):
            return np.array(
                [_mixture_quantile(level, probs[t], mu[t], sd) for t in range(h)], dtype=float
            )

        if type == "conf_int":
            out[".pred_lower"], out[".pred_upper"] = q(0.05), q(0.95)
        elif type == "quantile":
            alphas = _normalize_alpha(alpha)
            if alphas is None:
                raise ValueError("alpha parameter is required for type='quantile'")
            for lev in alphas:
                out[_alpha_to_col_name(lev)] = q(lev)
        for j in range(probs.shape[1]):
            out[f".pred_prob_regime_{j}"] = probs[:, j]
        out.index = dates
        return out
