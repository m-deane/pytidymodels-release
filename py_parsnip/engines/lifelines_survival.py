"""
lifelines engine for censored (survival) regression.

Raw-path engine: survival's outcome is a ``(time, event)`` pair, which the
standard mold/forge path cannot carry (it collapses the outcome to a single
column), so ``fit_raw``/``predict_raw`` are used instead — the same mechanism
the time series engines use.
"""

import re
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import numpy as np
import pandas as pd

from py_parsnip.engine_registry import register_engine
from py_parsnip.engines.base_ts_engine import TimeSeriesEngine
from py_parsnip.model_spec import ModelFit, ModelSpec

_DIST_TO_FITTER = {
    "weibull": "WeibullAFTFitter",
    "lognormal": "LogNormalAFTFitter",
    "log_normal": "LogNormalAFTFitter",
    "loglogistic": "LogLogisticAFTFitter",
    "log_logistic": "LogLogisticAFTFitter",
    "cox": "CoxPHFitter",
    "coxph": "CoxPHFitter",
}

_SURV_LHS = re.compile(r"^\s*Surv\s*\(([^,]+),([^)]+)\)\s*$", re.IGNORECASE)


def _import_lifelines():
    """Lazy import so registering this engine does not hard-require lifelines."""
    try:
        import lifelines  # noqa: F401
    except ImportError:
        raise ImportError(
            "lifelines is required for survival_reg. "
            'Install with: pip install "py-tidymodels[survival]" '
            "(or: pip install lifelines>=0.28)"
        )
    return lifelines


@register_engine("survival_reg", "lifelines")
class LifelinesSurvivalEngine(TimeSeriesEngine):
    """
    lifelines engine for censored regression.

    Raw-path engine (like arima_reg/prophet_reg): the outcome is the pair of
    columns ``(time_col, event_col)``, named on the formula's left-hand side
    or supplied through ``spec.args``.
    """

    def _parse_formula(
        self, spec: ModelSpec, formula: str, data: pd.DataFrame
    ) -> Tuple[str, str, List[str]]:
        args = spec.args
        if formula is None or "~" not in str(formula):
            raise ValueError("survival_reg requires a formula, e.g. 'Surv(time, event) ~ x1 + x2'")

        lhs, rhs = str(formula).split("~", 1)
        lhs = lhs.strip()

        surv_match = _SURV_LHS.match(lhs)
        if surv_match:
            time_col = surv_match.group(1).strip()
            event_col = surv_match.group(2).strip()
        elif "+" in lhs:
            parts = [p.strip() for p in lhs.split("+") if p.strip()]
            if len(parts) != 2:
                raise ValueError(
                    f"survival_reg outcome must name exactly two columns "
                    f"(time + event), got '{lhs}'"
                )
            time_col, event_col = parts
        else:
            time_col = lhs
            event_col = args.get("event_col")
            if not event_col:
                raise ValueError(
                    "survival_reg needs an event indicator column. Use "
                    "'Surv(time, event) ~ ...' / 'time + event ~ ...', or pass "
                    "event_col via spec.set_args(event_col='...')."
                )

        time_col = args.get("time_col", time_col)
        event_col = args.get("event_col", event_col)

        for col, label in ((time_col, "time"), (event_col, "event")):
            if col not in data.columns:
                raise ValueError(f"survival_reg {label} column '{col}' not found in data")

        rhs = rhs.strip()
        if rhs in (".", "1"):
            predictors = []
            if rhs == ".":
                predictors = [
                    c
                    for c in data.columns
                    if c not in (time_col, event_col) and pd.api.types.is_numeric_dtype(data[c])
                ]
        else:
            predictors = [p.strip() for p in rhs.split("+") if p.strip() and p.strip() != "1"]
            if "." in predictors:
                predictors = [p for p in predictors if p != "."] + [
                    c
                    for c in data.columns
                    if c not in (time_col, event_col) and pd.api.types.is_numeric_dtype(data[c])
                ]

        seen = set()
        ordered = []
        for p in predictors:
            if p in seen:
                continue
            if p not in data.columns:
                raise ValueError(f"survival_reg predictor '{p}' not found in data")
            seen.add(p)
            ordered.append(p)
        return time_col, event_col, ordered

    def _build_fitter(self, spec: ModelSpec):
        lifelines = _import_lifelines()
        dist = spec.args.get("dist")
        dist_key = "weibull" if dist is None else str(dist).strip().lower()

        if dist_key == "exponential":
            raise ValueError(
                "dist='exponential' is not supported: lifelines provides no "
                "exponential AFT regression fitter (only the univariate "
                "ExponentialFitter). Use dist='weibull' instead."
            )
        if dist_key not in _DIST_TO_FITTER:
            raise ValueError(
                f"Unknown dist '{dist}' for survival_reg. Supported: "
                f"{sorted(set(_DIST_TO_FITTER))} (or None -> 'weibull')."
            )

        fitter_name = _DIST_TO_FITTER[dist_key]
        fitter_cls = getattr(lifelines, fitter_name)

        kwargs = {}
        penalty = spec.args.get("penalty")
        if penalty is not None:
            kwargs["penalizer"] = float(penalty)
        for passthrough in ("l1_ratio", "fit_intercept", "alpha"):
            if passthrough in spec.args:
                kwargs[passthrough] = spec.args[passthrough]

        return fitter_cls(**kwargs), fitter_name, dist_key

    def fit_raw(  # type: ignore[override]
        self,
        spec: ModelSpec,
        data: pd.DataFrame,
        formula: str,
        **kwargs,
    ) -> tuple:
        _import_lifelines()

        time_col, event_col, predictors = self._parse_formula(spec, formula, data)
        fitter, fitter_name, dist_key = self._build_fitter(spec)

        fit_frame = data[[time_col, event_col] + predictors].dropna().copy()
        if len(fit_frame) == 0:
            raise ValueError("survival_reg received no complete rows after dropping NaNs")

        fit_frame[time_col] = fit_frame[time_col].astype(float)
        event_values = fit_frame[event_col]
        if event_values.dtype == bool:
            fit_frame[event_col] = event_values.astype(int)
        else:
            fit_frame[event_col] = event_values.astype(float).astype(int)

        unique_events = set(np.unique(fit_frame[event_col].to_numpy()))
        if not unique_events <= {0, 1}:
            raise ValueError(
                f"survival_reg event column '{event_col}' must be 0/1 (or boolean); "
                f"found values {sorted(unique_events)}"
            )

        fitter.fit(fit_frame, duration_col=time_col, event_col=event_col)

        observed_time = fit_frame[time_col].to_numpy(dtype=float)
        fitted = np.asarray(fitter.predict_expectation(fit_frame), dtype=float).reshape(-1)
        residuals = observed_time - fitted

        blueprint = {
            "formula": formula,
            "outcome_name": time_col,
            "time_col": time_col,
            "event_col": event_col,
            "predictors": predictors,
        }

        fit_data = {
            "model": fitter,
            "fitter_name": fitter_name,
            "dist": dist_key,
            "time_col": time_col,
            "event_col": event_col,
            "outcome_name": time_col,
            "predictors": predictors,
            "train_frame": fit_frame,
            "y_train": observed_time,
            "events": fit_frame[event_col].to_numpy(dtype=int),
            "fitted": fitted,
            "residuals": residuals,
            "n_obs": len(fit_frame),
        }

        return fit_data, blueprint

    def fit(self, spec: ModelSpec, molded) -> Dict[str, Any]:
        raise NotImplementedError("survival_reg uses fit_raw() instead of fit()")

    def predict(self, fit: ModelFit, molded, type: str) -> pd.DataFrame:
        raise NotImplementedError("survival_reg uses predict_raw() instead of predict()")

    def predict_raw(
        self,
        fit: ModelFit,
        new_data: pd.DataFrame,
        type: Literal["numeric", "risk", "quantile", "pred_int", "interval"] = "numeric",  # type: ignore[override]
        alpha: Optional[Union[float, List[float]]] = None,
    ) -> pd.DataFrame:
        fitter = fit.fit_data["model"]
        predictors = fit.fit_data["predictors"]

        missing = [c for c in predictors if c not in new_data.columns]
        if missing:
            raise ValueError(
                f"new_data is missing predictor(s) required by survival_reg: {missing}"
            )

        X = new_data[predictors].astype(float) if predictors else new_data.iloc[:, :0]

        if type == "numeric":
            preds = np.asarray(fitter.predict_expectation(X), dtype=float).reshape(-1)
            return pd.DataFrame({".pred": preds}, index=new_data.index).reset_index(drop=True)

        if type == "risk":
            if hasattr(fitter, "predict_partial_hazard"):
                risk = np.asarray(fitter.predict_partial_hazard(X), dtype=float).reshape(-1)
            else:
                # AFT fitters have no hazard ratio; shorter expected survival is
                # higher risk, so invert the expected lifetime.
                expectation = np.asarray(fitter.predict_expectation(X), dtype=float).reshape(-1)
                with np.errstate(divide="ignore"):
                    risk = np.asarray(1.0 / expectation, dtype=float).reshape(-1)
            return pd.DataFrame({".pred_risk": risk}, index=new_data.index).reset_index(drop=True)

        if type == "quantile":
            if alpha is None:
                alpha = 0.5
            quantiles = (
                [float(alpha)] if isinstance(alpha, (int, float)) else [float(a) for a in alpha]
            )
            out = {}
            for q in quantiles:
                if not 0.0 < q < 1.0:
                    raise ValueError(f"alpha must be in (0, 1), got {q}")
                vals = fitter.predict_percentile(X, p=q)
                pct = q * 100
                name = f".pred_q{int(pct):02d}" if pct == int(pct) else f".pred_q{pct:g}"
                out[name] = np.asarray(vals, dtype=float).reshape(-1)
            return pd.DataFrame(out).reset_index(drop=True)

        if type in ("pred_int", "interval"):
            tail = 0.05 if alpha is None else alpha
            if isinstance(tail, (list, tuple)):
                if len(tail) != 1:
                    raise ValueError(
                        "survival_reg type='pred_int' accepts one alpha, " f"got {list(tail)}"
                    )
                tail = tail[0]
            tail = float(tail)
            if not 0.0 < tail < 1.0:
                raise ValueError(f"alpha must be in (0, 1), got {tail}")
            point = np.asarray(fitter.predict_expectation(X), dtype=float).reshape(-1)
            # lifelines predict_percentile(p) is the time where S(t) = p.
            # A high survival probability is an earlier time.
            lower = np.asarray(
                fitter.predict_percentile(X, p=1.0 - tail / 2.0), dtype=float
            ).reshape(-1)
            upper = np.asarray(fitter.predict_percentile(X, p=tail / 2.0), dtype=float).reshape(-1)
            return pd.DataFrame(
                {".pred": point, ".pred_lower": lower, ".pred_upper": upper}
            ).reset_index(drop=True)

        raise ValueError(
            "survival_reg supports type in "
            "{'numeric', 'risk', 'quantile', 'pred_int', 'interval'}, "
            f"got '{type}'"
        )

    def extract_outputs(self, fit: ModelFit) -> tuple:
        """
        Extract the standard three-DataFrame output.

        ``coefficients`` comes straight from lifelines' ``summary`` table. For
        the AFT fitters (weibull/lognormal/loglogistic) ``estimate`` is a
        time-scale (log-acceleration) effect on the named distribution
        parameter, and ``term`` is reported as ``"<param>:<covariate>"``. For
        ``dist='cox'`` there is a single parameter set and ``estimate`` is a
        **log-hazard-ratio** — positive means higher hazard, i.e. *shorter*
        survival.

        ``stats`` carries the concordance index plus log-likelihood, AIC and
        the event/censoring counts.
        """
        from lifelines.utils import concordance_index

        fitter = fit.fit_data["model"]
        y_train = fit.fit_data["y_train"]
        fitted = fit.fit_data["fitted"]
        residuals = fit.fit_data["residuals"]
        events = fit.fit_data["events"]

        model_name = fit.model_name if fit.model_name else fit.spec.model_type
        model_group_name = fit.model_group_name if fit.model_group_name else fit.spec.engine

        outputs = self._build_outputs_df(
            np.arange(len(y_train)),
            y_train,
            fitted,
            residuals,
            split="train",
            model_name=model_name,
            model_group_name=model_group_name,
        )

        # ===== COEFFICIENTS =====
        summary = fitter.summary
        coef_rows = []
        for idx, row in summary.iterrows():
            if isinstance(idx, tuple):
                term = ":".join(str(part) for part in idx)
            else:
                term = str(idx)
            lower_key = next((c for c in summary.columns if c.startswith("coef lower")), None)
            upper_key = next((c for c in summary.columns if c.startswith("coef upper")), None)
            coef_rows.append(
                {
                    "term": term,
                    "estimate": float(row["coef"]),
                    "std_error": float(row["se(coef)"]),
                    "lower_ci": float(row[lower_key]) if lower_key else float("nan"),
                    "upper_ci": float(row[upper_key]) if upper_key else float("nan"),
                    "p_value": float(row["p"]),
                    "model": fit.spec.model_type,
                    "model_group_name": fit.spec.engine,
                    "group": None,
                }
            )
        coefficients = pd.DataFrame(
            coef_rows,
            columns=[
                "term",
                "estimate",
                "std_error",
                "lower_ci",
                "upper_ci",
                "p_value",
                "model",
                "model_group_name",
                "group",
            ],
        )

        # ===== STATS =====
        c_index = getattr(fitter, "concordance_index_", None)
        if c_index is None:
            c_index = concordance_index(y_train, fitted, events)

        metrics: Dict[str, float] = {
            "concordance_index": float(c_index),
            "n_events": float(int(np.sum(events == 1))),
            "n_censored": float(int(np.sum(events == 0))),
        }

        log_lik = getattr(fitter, "log_likelihood_", None)
        if log_lik is not None:
            key = (
                "partial_log_likelihood"
                if fit.fit_data["dist"] in ("cox", "coxph")
                else "log_likelihood"
            )
            metrics[key] = float(log_lik)

        aic = getattr(fitter, "AIC_partial_", None)
        if aic is None:
            aic = getattr(fitter, "AIC_", None)
        if aic is not None:
            metrics["aic"] = float(aic)

        metrics["rmse"] = float(np.sqrt(np.mean(residuals**2)))
        metrics["mae"] = float(np.mean(np.abs(residuals)))

        stats = self._build_stats_df(
            metrics,
            split="train",
            model_name=model_name,
            model_group_name=model_group_name,
        )

        return outputs, coefficients, stats
