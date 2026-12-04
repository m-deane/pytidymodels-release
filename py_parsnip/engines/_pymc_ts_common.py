"""Shared helpers for the PyMC (Bayesian) engines on existing time series / regression specs.

Used by ``pymc_arima``, ``pymc_garch``, ``pymc_stoch_vol``, ``pymc_exp_smoothing``,
``pymc_gam`` and ``pymc_bart``. PyMC / ArviZ are imported lazily so registering
these engines never requires the ``bayes`` extra.

Coefficient tables follow the py_bayes convention:
``term`` / ``estimate`` / ``std_error`` / ``lower_ci`` / ``upper_ci`` plus
``rhat`` / ``ess_bulk`` / ``ess_tail`` / ``prob_positive``.
"""

from typing import Any, Dict, Iterable, List, Mapping, Optional, Union
import warnings

import numpy as np
import pandas as pd

from py_parsnip.engines._ts_common import RawTSEngineBase
from py_parsnip.model_spec import ModelFit

BAYES_COEF_COLUMNS = [
    "term",
    "estimate",
    "std_error",
    "lower_ci",
    "upper_ci",
    "rhat",
    "ess_bulk",
    "ess_tail",
    "prob_positive",
]


def import_pymc():
    """Import pymc + arviz or raise an ImportError naming the extra."""
    try:
        import pymc as pm
        import arviz as az
    except ImportError as e:
        raise ImportError(
            "PyMC and ArviZ are required for the 'pymc' engines. "
            'Install the Bayesian extra: pip install -e ".[bayes]"'
        ) from e
    return pm, az


def _compile_kwargs() -> Dict[str, Any]:
    """Numba fallback for no-compiler environments when py_bayes provides it."""
    try:
        from py_bayes.utils.backend import sampling_compile_kwargs

        return sampling_compile_kwargs()
    except Exception:
        return {}


def sample_model(model, args: Mapping[str, Any], default_target_accept: float = 0.9):
    """Run NUTS (or the step methods PyMC assigns) on ``model`` with spec-arg knobs.

    Knobs read from ``spec.args``: ``draws`` (1000), ``tune`` (1000), ``chains`` (4),
    ``target_accept``, ``random_seed`` and ``progressbar`` (False).
    """
    pm, _ = import_pymc()
    kw = dict(
        draws=int(args.get("draws", 1000)),
        tune=int(args.get("tune", 1000)),
        chains=int(args.get("chains", 4)),
        random_seed=args.get("random_seed", None),
        progressbar=bool(args.get("progressbar", False)),
        return_inferencedata=True,
    )
    ck = _compile_kwargs()
    if ck:
        kw["compile_kwargs"] = ck
    kw["target_accept"] = float(args.get("target_accept", default_target_accept))
    with model:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            trace = pm.sample(**kw)
    return trace


def flat_draws(trace, name: str) -> np.ndarray:
    """Posterior draws of ``name`` flattened over (chain, draw)."""
    arr = np.asarray(trace.posterior[name].values)
    return arr.reshape((-1,) + arr.shape[2:])


def diagnostics(trace) -> Dict[str, Any]:
    """Diagnostics dict in the same shape as the other py_bayes engines."""
    _, az = import_pymc()
    divergences = 0
    if hasattr(trace, "sample_stats") and "diverging" in trace.sample_stats:
        divergences = int(trace.sample_stats.diverging.sum().item())
    return {
        "rhat": az.rhat(trace),
        "ess_bulk": az.ess(trace, method="bulk"),
        "ess_tail": az.ess(trace, method="tail"),
        "divergences": divergences,
    }


def coef_row(
    term: str,
    samples: np.ndarray,
    diag: Dict[str, Any],
    var_name: Optional[str],
    level: float = 0.95,
) -> Dict[str, Any]:
    """One py_bayes-style coefficient row from flat posterior samples of a scalar."""
    samples = np.asarray(samples, dtype=float).ravel()
    lo = (1 - level) / 2 * 100
    hi = (1 + level) / 2 * 100
    if var_name is not None and var_name in diag["rhat"]:
        rhat = float(np.nanmax(np.atleast_1d(diag["rhat"][var_name].values)))
        essb = float(np.nanmin(np.atleast_1d(diag["ess_bulk"][var_name].values)))
        esst = float(np.nanmin(np.atleast_1d(diag["ess_tail"][var_name].values)))
    else:
        rhat = essb = esst = float("nan")
    return {
        "term": term,
        "estimate": float(np.mean(samples)),
        "std_error": float(np.std(samples)),
        "lower_ci": float(np.percentile(samples, lo)),
        "upper_ci": float(np.percentile(samples, hi)),
        "rhat": rhat,
        "ess_bulk": essb,
        "ess_tail": esst,
        "prob_positive": float((samples > 0).mean()),
    }


def coef_table(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    for col in BAYES_COEF_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    return df[BAYES_COEF_COLUMNS]


def convergence_stats(diag: Dict[str, Any], var_names: Iterable[str]) -> List[Dict[str, Any]]:
    """max_rhat / min_ess_bulk / min_ess_tail / n_divergences stats rows (train split)."""
    rh, eb, et = [], [], []
    for v in var_names:
        if v in diag["rhat"]:
            rh.append(float(np.nanmax(np.atleast_1d(diag["rhat"][v].values))))
            eb.append(float(np.nanmin(np.atleast_1d(diag["ess_bulk"][v].values))))
            et.append(float(np.nanmin(np.atleast_1d(diag["ess_tail"][v].values))))
    rows = []
    if rh:
        rows += [
            {"metric": "max_rhat", "value": max(rh), "split": "train"},
            {"metric": "min_ess_bulk", "value": min(eb), "split": "train"},
            {"metric": "min_ess_tail", "value": min(et), "split": "train"},
        ]
    rows.append({"metric": "n_divergences", "value": diag["divergences"], "split": "train"})
    return rows


def subsample_index(total: int, max_draws: int, seed: Optional[int]) -> np.ndarray:
    if total <= max_draws:
        return np.arange(total)
    rng = np.random.default_rng(seed if seed is not None else 0)
    return np.sort(rng.choice(total, size=max_draws, replace=False))


def resolve_alpha(alpha: Optional[Union[float, List[float]]], default: float = 0.05) -> float:
    if alpha is None:
        a = default
    elif isinstance(alpha, (list, tuple, np.ndarray)):
        a = float(alpha[0])
    else:
        a = float(alpha)
    if not (0.0 < a < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {a}")
    return a


def quantile_col_name(q: float) -> str:
    from py_parsnip.engines.base_ts_engine import _alpha_to_col_name

    return _alpha_to_col_name(q)


class PymcRawTSEngineBase(RawTSEngineBase):
    """Raw-path base: posterior-predictive forecasting from simulated draws.

    Subclasses implement ``fit_raw`` and ``_simulate(fit, h, new_data_oos, rng)`` which
    returns a dict with ``"y"`` (n_draws, h) predictive draws on the outcome scale and
    optionally ``"var"`` (n_draws, h) conditional-variance draws.

    In-sample rows return the one-step-ahead fitted values; their intervals use the
    stored per-row predictive sd ``fit_data["fitted_sd"]``.
    """

    supports_variance = False

    def _simulate(self, fit: ModelFit, h: int, new_data_oos: pd.DataFrame, rng):
        raise NotImplementedError

    def predict_raw(
        self,
        fit: ModelFit,
        new_data: pd.DataFrame,
        type: str = "numeric",
        alpha: Optional[Union[float, List[float]]] = None,
    ) -> pd.DataFrame:
        if type not in ("numeric", "conf_int", "pred_int", "quantile"):
            raise ValueError(
                f"{fit.spec.model_type} (pymc) supports type='numeric', 'conf_int', "
                f"'pred_int' or 'quantile', got '{type}'"
            )
        from scipy.stats import norm

        fd = fit.fit_data
        dates = self._pred_dates(fit, new_data)
        in_vals, oos = self._split_in_out(dates, fd["dates"], fd["fitted"])
        in_sd, _ = self._split_in_out(dates, fd["dates"], fd["fitted_sd"])
        in_var = None
        if self.supports_variance:
            in_var, _ = self._split_in_out(dates, fd["dates"], fd["cond_var"])

        mean = np.asarray(in_vals, dtype=float).copy()
        oos_pos = np.flatnonzero(oos)
        y_draws = var_draws = None
        if len(oos_pos) > 0:
            rng = np.random.default_rng(fit.spec.args.get("random_seed", None) or 0)
            sim = self._simulate(fit, len(oos_pos), new_data.iloc[oos_pos], rng)
            y_draws = sim["y"]
            var_draws = sim.get("var")
            mean[oos_pos] = y_draws.mean(axis=0)

        out = pd.DataFrame({".pred": mean})

        def _q(prob: float) -> np.ndarray:
            col = mean + norm.ppf(prob) * np.asarray(in_sd, dtype=float)
            if y_draws is not None:
                col[oos_pos] = np.percentile(y_draws, 100 * prob, axis=0)
            return np.asarray(col)

        if type in ("conf_int", "pred_int"):
            a = resolve_alpha(alpha)
            out[".pred_lower"] = _q(a / 2)
            out[".pred_upper"] = _q(1 - a / 2)
        elif type == "quantile":
            if alpha is None:
                raise ValueError("alpha parameter is required for type='quantile'")
            for q in np.atleast_1d(alpha):
                out[quantile_col_name(float(q))] = _q(float(q))

        if self.supports_variance:
            var = np.asarray(in_var, dtype=float).copy()
            if var_draws is not None:
                var[oos_pos] = var_draws.mean(axis=0)
            out[".pred_variance"] = var
            out[".pred_volatility"] = np.sqrt(var)
        out.index = dates if isinstance(dates, pd.Index) else pd.Index(np.asarray(dates))
        return out


def finish_fit_data(
    *,
    trace,
    model,
    outcome: str,
    exog: List[str],
    date_col: str,
    y: np.ndarray,
    dates: np.ndarray,
    fitted: np.ndarray,
    fitted_sd: np.ndarray,
    coef_rows: List[Dict[str, Any]],
    diag: Dict[str, Any],
    stat_vars: Iterable[str],
    extra: Optional[Dict[str, Any]] = None,
    extra_stats: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Assemble the fit_data dict shared by the raw-path PyMC engines."""
    fitted = np.asarray(fitted, dtype=float)
    fd = {
        "model": model,
        "posterior_samples": trace,
        "diagnostics": diag,
        "outcome_name": outcome,
        "exog_vars": list(exog),
        "date_col": date_col,
        "y_train": np.asarray(y, dtype=float),
        "dates": dates,
        "fitted": fitted,
        "fitted_sd": np.asarray(fitted_sd, dtype=float),
        "residuals": np.asarray(y, dtype=float) - fitted,
        "coef_table": coef_table(coef_rows),
        "extra_stats": convergence_stats(diag, stat_vars) + list(extra_stats or []),
        "n_obs": int(len(y)),
    }
    if extra:
        fd.update(extra)
    return fd


def blueprint(formula: str, outcome: str, exog: List[str], date_col: str) -> Dict[str, Any]:
    return {
        "formula": formula,
        "outcome_name": outcome,
        "exog_vars": list(exog),
        "date_col": date_col,
    }


def sorted_series(data: pd.DataFrame, date_col: str) -> pd.DataFrame:
    """Sort rows by the date column (or index) so recursions follow time order."""
    if date_col == "__index__":
        return data.sort_index()
    return data.sort_values(date_col).reset_index(drop=True)


def numeric_exog(data: pd.DataFrame, exog: List[str], who: str) -> np.ndarray:
    if not exog:
        return np.empty((len(data), 0))
    missing = [c for c in exog if c not in data.columns]
    if missing:
        raise ValueError(f"{who}: exogenous columns {missing} not found in data")
    try:
        X = data[exog].to_numpy(dtype=float)
    except (TypeError, ValueError) as e:
        raise ValueError(
            f"{who}: exogenous regressors {exog} must be numeric "
            "(encode categoricals with a recipe step first)"
        ) from e
    if not np.all(np.isfinite(X)):
        raise ValueError(f"{who}: exogenous regressors {exog} contain NaN/inf")
    return np.asarray(X)
