"""statsmodels engines for zero-inflated and hurdle count regression."""

import warnings
from typing import Any, Dict, Literal, Optional

import numpy as np
import pandas as pd
from statsmodels.discrete.count_model import (
    ZeroInflatedNegativeBinomialP,
    ZeroInflatedPoisson,
)
from statsmodels.discrete.truncated_model import HurdleCountModel

from py_parsnip.engine_registry import Engine, register_engine
from py_parsnip.model_spec import ModelFit, ModelSpec
from py_hardhat import MoldedData
from py_parsnip.utils.metrics_utils import calculate_engine_metrics


def _as_1d(y):
    if isinstance(y, pd.DataFrame):
        if y.shape[1] != 1:
            raise ValueError("Count models take a single outcome column")
        y = y.iloc[:, 0]
    values = np.asarray(y, dtype=float).ravel()
    return y, values


def _require_counts(values: np.ndarray, label: str) -> None:
    if np.isnan(values).any():
        raise ValueError("{0} does not accept missing outcomes".format(label))
    if np.any(values < 0):
        raise ValueError("{0} requires non-negative counts".format(label))
    if not np.all(values == np.floor(values)):
        warnings.warn(
            "{0} expects integer counts; non-integer values detected.".format(label),
            UserWarning,
            stacklevel=2,
        )


def _coef_frame(results) -> pd.DataFrame:
    params = results.params
    if isinstance(params, pd.Series):
        names = [str(name) for name in params.index]
        estimates = np.asarray(params, dtype=float)
    else:
        estimates = np.asarray(params, dtype=float).ravel()
        names = ["p{0}".format(i) for i in range(len(estimates))]
    bse = np.asarray(getattr(results, "bse", np.full(len(estimates), np.nan)), dtype=float).ravel()
    stat = getattr(results, "tvalues", None)
    if stat is None:
        stat = np.full(len(estimates), np.nan)
    stat = np.asarray(stat, dtype=float).ravel()
    pvalues = getattr(results, "pvalues", None)
    if pvalues is None:
        pvalues = np.full(len(estimates), np.nan)
    pvalues = np.asarray(pvalues, dtype=float).ravel()
    try:
        ci = np.asarray(results.conf_int(alpha=0.05), dtype=float)
        lower = ci[:, 0]
        upper = ci[:, 1]
    except Exception:
        lower = np.full(len(estimates), np.nan)
        upper = np.full(len(estimates), np.nan)
    n = len(estimates)
    return pd.DataFrame(
        {
            "variable": names[:n],
            "coefficient": estimates,
            "std_error": bse[:n],
            "z_stat": stat[:n],
            "t_stat": stat[:n],
            "p_value": pvalues[:n],
            "ci_0.025": lower[:n],
            "ci_0.975": upper[:n],
        }
    )


class _CountEngine(Engine):
    """Shared predict / extract path for the two count engines."""

    label = "count model"

    def _fit_model(self, spec: ModelSpec, x, y_values):
        raise NotImplementedError

    def _predict_mean(self, results, x):
        raise NotImplementedError

    def _predict_interval(self, results, x, alpha: float):
        raise NotImplementedError

    def fit(
        self,
        spec: ModelSpec,
        molded: MoldedData,
        original_training_data: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        x = molded.predictors
        y_obj, y_values = _as_1d(molded.outcomes)
        _require_counts(y_values, self.label)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results = self._fit_model(spec, x, y_values)
        fitted = np.asarray(self._predict_mean(results, x), dtype=float).ravel()
        return {
            "results": results,
            "X_train": x,
            "y_train": y_obj if isinstance(y_obj, pd.Series) else pd.Series(y_values),
            "fitted": fitted,
            "residuals": y_values - fitted,
            "n_obs": int(len(y_values)),
            "n_features": int(np.asarray(x).shape[1]),
            "original_training_data": original_training_data,
        }

    def predict(
        self,
        fit: ModelFit,
        molded: MoldedData,
        type: Literal["numeric", "class", "prob", "conf_int"],
    ) -> pd.DataFrame:
        if type not in ("numeric", "conf_int"):
            raise ValueError(
                "{0} supports type='numeric' or 'conf_int', got {1!r}".format(self.label, type)
            )
        results = fit.fit_data["results"]
        x = molded.predictors
        mean = np.asarray(self._predict_mean(results, x), dtype=float).ravel()
        frame = pd.DataFrame({".pred": mean})
        if type == "conf_int":
            alpha = 0.05
            extra = fit.fit_data.get("_predict_kwargs") or {}
            if extra.get("alpha") is not None:
                alpha = float(extra["alpha"])
            if not 0 < alpha < 1:
                raise ValueError("alpha must be in (0, 1), got {0}".format(alpha))
            lower, upper = self._predict_interval(results, x, alpha)
            frame[".pred_lower"] = np.asarray(lower, dtype=float).ravel()
            frame[".pred_upper"] = np.asarray(upper, dtype=float).ravel()
        return frame

    def extract_outputs(self, fit: ModelFit):
        results = fit.fit_data["results"]
        y = fit.fit_data["y_train"]
        y_values = np.asarray(y, dtype=float).ravel()
        fitted = np.asarray(fit.fit_data["fitted"], dtype=float).ravel()
        residuals = np.asarray(fit.fit_data["residuals"], dtype=float).ravel()
        model_name = fit.model_name if fit.model_name else fit.spec.model_type
        group_name = fit.model_group_name if fit.model_group_name else ""
        outputs = pd.DataFrame(
            {
                "actuals": y_values,
                "fitted": fitted,
                "forecast": fitted,
                "residuals": residuals,
                "split": "train",
                "model": model_name,
                "model_group_name": group_name,
                "group": "global",
            }
        )
        coefficients = _coef_frame(results)
        coefficients["model"] = model_name
        coefficients["model_group_name"] = group_name
        coefficients["group"] = "global"
        metrics = calculate_engine_metrics(y_values, fitted, residuals)
        if hasattr(results, "aic"):
            metrics["aic"] = float(results.aic)
        if hasattr(results, "llf"):
            metrics["log_likelihood"] = float(results.llf)
        stats = pd.DataFrame(
            [{"metric": key, "value": value, "split": "train"} for key, value in metrics.items()]
        )
        stats["model"] = model_name
        stats["model_group_name"] = group_name
        stats["group"] = "global"
        return outputs, coefficients, stats


@register_engine("zero_inflated_reg", "statsmodels")
class StatsmodelsZeroInflatedEngine(_CountEngine):
    """Zero-inflated Poisson or negative binomial."""

    label = "zero_inflated_reg"

    def _fit_model(self, spec: ModelSpec, x, y_values):
        dist = spec.args.get("dist", "poisson")
        inflation = spec.args.get("inflation", "logit")
        if dist == "negbin":
            model = ZeroInflatedNegativeBinomialP(y_values, x, exog_infl=x, inflation=inflation)
        elif dist == "poisson":
            model = ZeroInflatedPoisson(y_values, x, exog_infl=x, inflation=inflation)
        else:
            raise ValueError("dist must be 'poisson' or 'negbin', got {0!r}".format(dist))
        return model.fit(disp=False, maxiter=200)

    def _predict_mean(self, results, x):
        return results.predict(exog=x, exog_infl=x)

    def _predict_interval(self, results, x, alpha: float):
        summary = results.get_prediction(exog=x, exog_infl=x).summary_frame(alpha=alpha)
        return summary["ci_lower"], summary["ci_upper"]


@register_engine("hurdle_reg", "statsmodels")
class StatsmodelsHurdleEngine(_CountEngine):
    """Hurdle Poisson or negative binomial."""

    label = "hurdle_reg"

    def _fit_model(self, spec: ModelSpec, x, y_values):
        dist = spec.args.get("dist", "poisson")
        zerodist = spec.args.get("zerodist", "poisson")
        model = HurdleCountModel(y_values, x, dist=dist, zerodist=zerodist)
        return model.fit(disp=False, maxiter=200)

    def _predict_mean(self, results, x):
        return results.predict(exog=x)

    def _predict_interval(self, results, x, alpha: float):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            summary = results.get_prediction(exog=x).summary_frame(alpha=alpha)
        return summary["ci_lower"], summary["ci_upper"]
