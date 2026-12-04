"""``arch`` engine for ``garch_reg``: mean model + GARCH conditional variance."""

import warnings
from typing import Any, List, Literal, Mapping, Optional, Union

import numpy as np
import pandas as pd
from scipy import stats as sps

from py_parsnip.engine_registry import register_engine
from py_parsnip.engines._ts_common import RawTSEngineBase, make_coef_table
from py_parsnip.engines.base_ts_engine import _normalize_alpha, _alpha_to_col_name
from py_parsnip.model_spec import ModelFit, ModelSpec


def _to_series(y: np.ndarray, return_type: str) -> np.ndarray:
    """Turn the raw outcome into the modelled series (first element NaN if differenced)."""
    if return_type == "none":
        return y
    out = np.full(len(y), np.nan)
    if return_type == "log_return":
        if np.any(y <= 0):
            raise ValueError(
                "garch_reg(return_type='log_return') needs strictly positive prices, but "
                f"{int((y <= 0).sum())} value(s) are <= 0 (min={np.nanmin(y):g}). Use "
                "return_type='diff' (price differences) or truncate the sample before the "
                "first non-positive price."
            )
        out[1:] = 100.0 * np.diff(np.log(y))
    else:
        out[1:] = np.diff(y)
    return out


MAX_FORECAST_STEPS = 10_000
"""Largest forecast step ``_plan_horizon`` accepts (periods after the training end).

The step of a future date is computed from the date itself, so one far-future row
on a fine-grained fit (e.g. seconds) would otherwise ask for millions of steps.
"""


def _grid_steps(fut: pd.DatetimeIndex, end: pd.Timestamp, freq: str, *, model: str):
    """Forecast step of each future date on ``freq``, counted from ``end``.

    Returns ``(k, bad)``: ``k`` is the step (1 = first period after ``end``) and ``bad``
    marks dates that are not on the frequency grid. The date range from ``end`` to the
    requested dates is never enumerated: a fixed-width frequency (seconds through days)
    is counted arithmetically, and a calendar frequency (business days, month ends, ...)
    is first checked against ``end + MAX_FORECAST_STEPS * offset``, so the grid built to
    locate its dates has at most ``MAX_FORECAST_STEPS + 1`` entries. A date beyond
    ``MAX_FORECAST_STEPS`` steps raises ``ValueError``.
    """
    from pandas.tseries.frequencies import to_offset
    from pandas.tseries.offsets import Tick

    offset = to_offset(freq)
    try:
        limit = end + MAX_FORECAST_STEPS * offset
    except (OverflowError, pd.errors.OutOfBoundsDatetime):
        limit = None  # the cap lies past the last representable timestamp
    last = fut.max()
    if limit is not None and last > limit:
        raise ValueError(
            f"{model}: future date {last} is more than MAX_FORECAST_STEPS="
            f"{MAX_FORECAST_STEPS} periods ({freq}) after the last training date {end}; "
            "request a nearer horizon."
        )
    if isinstance(offset, Tick):
        # Timedelta arithmetic keeps the index's own resolution (ns or us).
        step = pd.Timedelta(offset)
        delta = fut - end
        k = np.asarray(delta // step, dtype=np.int64)
        bad = np.asarray(delta % step != pd.Timedelta(0), dtype=bool) | (k < 1)
        return k.astype(int), bad
    grid = pd.date_range(start=end, end=last, freq=freq)
    if len(grid) == 0 or grid[0] != end:
        grid = pd.DatetimeIndex([end]).append(grid)
    k = grid.get_indexer(fut)
    return k, k < 1


def _plan_horizon(requested_dates, train_dates, *, model: str, need_contiguous: bool = False):
    """Split requested prediction dates into in-sample rows and forecast steps.

    GARCH forecasts are anchored at the end of the training sample, so a row's horizon
    is its number of periods after the last training date, not its row position.

    Returns ``(in_pos, future, steps, H)``, each array aligned to ``requested_dates``
    in the caller's row order:

    - ``in_pos``: position in ``train_dates`` of an in-sample row's date (``-1`` when
      the row is a future row, or an in-sample date that is not a training date).
    - ``future``: True where the date is after the last training date.
    - ``steps``: forecast step (1 = first period after the training end) for future
      rows, 0 for in-sample rows.
    - ``H``: the largest step requested (0 when every row is in-sample).

    The step of a future date is its period count on the training dates' inferred
    frequency; a date off that grid raises ``ValueError``. When no frequency can be
    inferred (an irregular calendar such as trading days with holidays), the distinct
    future dates are taken as consecutive steps in date order. With
    ``need_contiguous=True`` (exogenous regressors, whose future values arch needs for
    every step 1..H), duplicated future dates or a gap in the steps raise ``ValueError``.

    Returns ``None`` when either date set is not datetime-like (including plain numbers,
    such as the default RangeIndex of a new_data frame for a model fit on a DatetimeIndex:
    ``pd.to_datetime`` would read 0, 1, ... as 1970 epoch nanoseconds); callers then keep
    the row-order behaviour (row k forecast as step k).
    """
    req_raw = np.asarray(requested_dates)
    train_raw = np.asarray(train_dates)
    if req_raw.dtype.kind in "biufc" or train_raw.dtype.kind in "biufc":
        return None
    try:
        req = pd.DatetimeIndex(pd.to_datetime(req_raw))
        train = pd.DatetimeIndex(pd.to_datetime(train_raw))
    except (ValueError, TypeError):
        return None
    if len(train) == 0 or train.isna().all():
        return None
    n = len(req)
    end = train.max()
    future = np.asarray(req > end, dtype=bool)
    in_pos = np.full(n, -1, dtype=int)
    steps = np.zeros(n, dtype=int)

    if (~future).any():
        first = ~train.duplicated(keep="first")
        uniq = pd.DatetimeIndex(train[first])
        pos_map = np.flatnonzero(first)
        p = uniq.get_indexer(req[~future])
        in_pos[~future] = np.where(p >= 0, pos_map[np.maximum(p, 0)], -1)

    if future.any():
        fut = req[future]
        tr_sorted = pd.DatetimeIndex(train.dropna().unique()).sort_values()
        freq = None
        if len(tr_sorted) >= 3:
            try:
                freq = pd.infer_freq(tr_sorted)
            except (ValueError, TypeError):
                freq = None
        if freq is not None:
            k, bad = _grid_steps(fut, end, freq, model=model)
        else:
            # Irregular calendar (e.g. trading days with holidays): no grid to count
            # periods on, so the distinct future dates are taken as consecutive steps
            # in date order. Gaps cannot be detected here.
            uniq_fut = pd.DatetimeIndex(fut.unique()).sort_values()
            k = uniq_fut.get_indexer(fut) + 1
            bad = np.zeros(len(fut), dtype=bool)
        if np.any(bad):
            off = [str(d.date()) if hasattr(d, "date") else str(d) for d in fut[bad][:3]]
            raise ValueError(
                f"{model}: future date(s) {off} do not fall on the training data's "
                f"frequency ({freq}) after the last training date {end}."
            )
        steps[future] = k
        if need_contiguous:
            fs = np.sort(steps[future])
            if len(np.unique(fs)) != len(fs):
                raise ValueError(
                    f"{model}: new_data has duplicated future dates; exogenous "
                    "regressors need exactly one row per forecast step."
                )
            missing = sorted(set(range(1, int(fs[-1]) + 1)) - set(fs.tolist()))
            if missing:
                raise ValueError(
                    f"{model}: forecasting with exogenous regressors needs their future "
                    f"values for every step from the end of training ({end}) up to the "
                    f"last requested date; step(s) {missing[:5]} are missing from new_data "
                    "(a gap between the training end and the requested dates)."
                )
    H = int(steps.max()) if n else 0
    return in_pos, future, steps, H


def _qlike(var_forecast: np.ndarray, realised_sq: np.ndarray) -> float:
    """Mean QLIKE loss: log h + r^2 / h  (lower is better)."""
    ok = np.isfinite(var_forecast) & np.isfinite(realised_sq) & (var_forecast > 0)
    return float(np.mean(np.log(var_forecast[ok]) + realised_sq[ok] / var_forecast[ok]))


def _psi_weights(arma_res, h: int) -> np.ndarray:
    """MA-infinity (psi) weights psi_0..psi_{h-1} of a fitted statsmodels ARMA."""
    from statsmodels.tsa.arima_process import arma2ma

    ar = np.r_[1.0, -np.asarray(arma_res.arparams, dtype=float)]
    ma = np.r_[1.0, np.asarray(arma_res.maparams, dtype=float)]
    return np.asarray(arma2ma(ar, ma, lags=h), dtype=float)


def _arma_garch_variance(arma_res, sigma2: np.ndarray) -> np.ndarray:
    """h-step forecast-error variance of an ARMA mean with GARCH innovations.

    ``sigma2[k-1]`` is the GARCH forecast of the innovation variance at step ``k``;
    returns ``var[k-1] = sum_{j=0}^{k-1} psi_j^2 * sigma2[k-1-j]`` for k = 1..h.
    Step 1 equals ``sigma2[0]`` (psi_0 = 1).
    """
    sigma2 = np.asarray(sigma2, dtype=float)
    h = len(sigma2)
    psi2 = _psi_weights(arma_res, h) ** 2
    return np.array([float(np.dot(psi2[:k], sigma2[k - 1 :: -1])) for k in range(1, h + 1)])


def _conf_int_alpha(alpha) -> float:
    """Two-sided tail probability for ``type='conf_int'`` (default 0.05 -> 95% interval)."""
    if alpha is None:
        return 0.05
    vals = alpha if isinstance(alpha, (list, tuple, np.ndarray)) else [alpha]
    if len(vals) != 1:
        raise ValueError(
            "garch_reg type='conf_int' takes a single alpha (two-sided tail probability, "
            f"e.g. 0.05 for a 95% interval), got {list(vals)}; use type='quantile' for "
            "several quantile levels."
        )
    a = float(vals[0])
    if not 0 < a < 1:
        raise ValueError(f"garch_reg conf_int alpha must be in (0, 1), got {a}")
    return a


_SIMULATION_VOLS = ("egarch", "aparch")
_N_SIMULATIONS = 1000
_SIM_SEED = 20261103


def _vol_kwargs(vol: str, a: Mapping[str, Any]) -> dict:
    """Map garch_reg's ``vol`` choice onto ``arch_model`` volatility kwargs."""
    p, o, q = int(a.get("p", 1)), int(a.get("o", 0)), int(a.get("q", 1))
    power = float(a.get("power", 2.0))
    if vol in ("garch", "gjr"):
        return {
            "vol": "GARCH",
            "p": p,
            "o": max(o, 1) if vol == "gjr" else o,
            "q": q,
            "power": power,
        }
    if vol == "egarch":
        return {"vol": "EGARCH", "p": p, "o": o, "q": q}
    if vol == "aparch":
        return {"vol": "APARCH", "p": p, "o": o, "q": q}
    if vol == "figarch":
        return {"vol": "FIGARCH", "p": p, "q": q, "power": power}
    if vol == "harch":
        return {"vol": "HARCH", "p": p}
    raise ValueError(f"unknown garch_reg vol {vol!r}")


def _persistence(vol: str, params: pd.Series, power: float = 2.0) -> Optional[float]:
    """Model-appropriate variance persistence; None where no scalar summary exists."""

    def total(prefix):
        return float(sum(params[k] for k in params.index if k.startswith(prefix)))

    if vol in ("garch", "gjr"):
        if power != 2.0:
            return None  # alpha + beta + gamma/2 is the power-2 formula only
        return float(total(("alpha[", "beta[")) + 0.5 * total("gamma["))
    if vol == "egarch":
        return float(total("beta["))  # log-variance AR coefficient
    if vol == "harch":
        return float(total("alpha["))
    # APARCH persistence depends on E|z|^delta moments; FIGARCH is long-memory (d)
    return None


def _arma_rows(arma_res, scale: float) -> list:
    """Coefficient rows for the step-1 ARMA mean model, in outcome units.

    Names follow ``arch``: ``Const`` (the process mean), ``y[k]`` for AR lags and
    ``ma[k]`` for MA lags. Only the constant carries the data scale.
    """
    names = list(arma_res.model.param_names)
    ci = np.asarray(arma_res.conf_int(), dtype=float)
    rows = []
    for i, nm in enumerate(names):
        if nm == "sigma2":
            continue  # innovation variance: the GARCH stage owns the variance dynamics
        if nm == "const":
            label, f = "Const", 1 / scale
        elif nm.startswith("ar.L"):
            label, f = f"y[{nm[4:]}]", 1.0
        elif nm.startswith("ma.L"):
            label, f = f"ma[{nm[4:]}]", 1.0
        else:  # pragma: no cover - ARIMA(p, 0, q) has no other parameters
            raise ValueError(f"unexpected ARMA parameter {nm!r}")
        rows.append(
            {
                "variable": label,
                "coefficient": float(arma_res.params[i]) * f,
                "std_error": float(arma_res.bse[i]) * f,
                "t_stat": float(arma_res.tvalues[i]),
                "p_value": float(arma_res.pvalues[i]),
                "ci_0.025": ci[i, 0] * f,
                "ci_0.975": ci[i, 1] * f,
            }
        )
    return rows


@register_engine("garch_reg", "arch")
class ArchGarchEngine(RawTSEngineBase):
    """GARCH-family volatility via ``arch.arch_model``. Variance is reported in outcome units.

    Supports vol GARCH/GJR/EGARCH/APARCH/FIGARCH/HARCH, normal/t/skew-t/GED errors and
    exogenous mean regressors (LS/ARX). ``arch`` has no MA mean, so ``ma_order > 0``
    is estimated in two steps: a ``statsmodels`` ARIMA(``ar_lags`` or 0, 0, ``ma_order``)
    mean model, then a zero-mean ``arch`` GARCH on its residuals. This is not joint
    maximum likelihood: the ARMA standard errors ignore the conditional heteroskedasticity
    (they are the Gaussian-QMLE errors of step 1) and the GARCH standard errors treat the
    ARMA residuals as observed. The two-step estimates are consistent for correctly
    specified models. Exogenous regressors are not supported together with ``ma_order > 0``.

    Forecast variance (``.pred_variance``) is the variance of the outcome forecast error.
    For the two-step ARMA-GARCH it combines the GARCH innovation-variance path with the
    ARMA's MA-infinity weights, ``sum_{j<h} psi_j^2 * sigma2_{t+h-j}``, so an MA(1) with
    unit innovations gives ``1 + theta^2`` from h=2. ``type="conf_int"`` returns the
    two-sided ``1 - alpha`` interval (``alpha`` default 0.05 -> 95%) from the fitted error
    distribution; ``type="quantile"`` takes quantile levels in ``alpha``.

    Prediction rows are placed by date. Rows on or before the last training date get the
    fitted mean and filtered conditional variance for that date; rows after it are
    forecast at their own horizon (periods past the training end, on the training
    frequency), whatever their order in ``new_data`` and with gaps allowed. Future
    exogenous values are aligned to steps by date, so with exogenous regressors every
    step up to the last requested date must be present once (a gap raises ``ValueError``).
    """

    def fit_raw(self, spec: ModelSpec, data, formula, date_col=None, original_training_data=None):  # type: ignore[override]
        try:
            from arch import arch_model
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "garch_reg requires the 'arch' package: pip install -e \".[garch]\""
            ) from e

        outcome, exog, dcol, y_raw, dates = self._resolve(
            data, formula, date_col, original_training_data
        )
        a = spec.args
        ma_order = int(a.get("ma_order", 0) or 0)
        if ma_order > 0 and exog:
            raise NotImplementedError(
                f"garch_reg(ma_order={ma_order}) is a two-step ARMA-GARCH and does not "
                f"support exogenous mean regressors {exog}. Drop the regressors, or use "
                "ma_order=0 with mean='ar' (ARX-GARCH) instead."
            )
        rt = a.get("return_type", "none")
        y = _to_series(y_raw, rt)
        keep = np.isfinite(y)
        x_raw = None
        if exog:
            missing = [c for c in exog if c not in data.columns]
            if missing:
                raise ValueError(f"garch_reg: exogenous columns {missing} not found in data")
            try:
                x_raw = data[exog].to_numpy(dtype=float)
            except (TypeError, ValueError) as e:
                raise ValueError(
                    f"garch_reg: exogenous regressors {exog} must be numeric "
                    "(encode categoricals with a recipe step first)"
                ) from e
            keep &= np.all(np.isfinite(x_raw), axis=1)
        if keep.sum() < 50:
            raise ValueError("garch_reg needs at least 50 usable observations")
        std = float(np.std(y[keep]))
        scale = 1.0 if 1.0 <= std <= 1000.0 else 10.0 ** np.ceil(-np.log10(std))
        mean_arg = a.get("mean", "constant")
        vol_name = a.get("vol", "garch")
        power = float(a.get("power", 2.0))
        mean = {"constant": "Constant", "zero": "Zero", "ar": "AR"}[mean_arg]
        kwargs = {"lags": a.get("ar_lags", 1)} if mean == "AR" else {}
        x_df = None
        if x_raw is not None:
            x_df = pd.DataFrame(x_raw[keep], columns=exog)
            mean = {"Constant": "LS", "Zero": "LS", "AR": "ARX"}[mean]
        vol_kw = _vol_kwargs(vol_name, a)
        arma_res = None
        y_garch = y[keep] * scale
        if ma_order > 0:
            # Step 1: ARMA mean by Gaussian QMLE. Step 2 (below): zero-mean GARCH on the
            # step-1 residuals. NOT a joint likelihood; see the class docstring.
            from statsmodels.tsa.arima.model import ARIMA

            ar_order = int(a.get("ar_lags", 1)) if mean_arg == "ar" else 0
            trend = "n" if mean_arg == "zero" else "c"
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                arma_res = ARIMA(y_garch, order=(ar_order, 0, ma_order), trend=trend).fit()
            y_garch = np.asarray(arma_res.resid, dtype=float)
            mean, kwargs = "Zero", {}
        am = arch_model(
            y_garch,
            x=x_df,
            mean=mean,  # type: ignore[arg-type]
            dist=a.get("distribution", "normal"),
            rescale=False,
            **vol_kw,
            **kwargs,
        )
        if x_df is not None and mean_arg == "zero":
            from arch.univariate import LS

            # arch_model's LS always carries a constant; rebuild without it, reusing
            # the volatility process and distribution arch_model just configured.
            am = LS(
                y[keep] * scale,
                x_df,
                constant=False,
                volatility=am.volatility,
                distribution=am.distribution,
                rescale=False,
            )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = am.fit(disp="off", show_warning=False)

        n = len(y)
        cond_var = np.full(n, np.nan)
        cond_var[keep] = np.asarray(res.conditional_volatility) ** 2 / scale**2
        resid = np.full(n, np.nan)
        resid[keep] = np.asarray(res.resid) / scale
        fitted = y - resid
        fitted[~keep] = np.nan

        params = res.params
        se = res.std_err
        tv = res.tvalues
        pv = res.pvalues
        ci = res.conf_int()
        rows = []
        exog_set = set(exog)
        beta_sum = float(sum(params[k] for k in params.index if k.startswith("beta[")))
        for nm in params.index:
            # Mean-equation level terms (mu/Const/exog slopes) rescale linearly and AR
            # lags are scale-free. omega depends on the variance model: recursion
            # of degree `power` scales by scale^power, APARCH by scale^delta, and EGARCH (log
            # variance) shifts additively by (1 - sum beta) * log(scale^2).
            f, shift = 1.0, 0.0
            if nm == "omega":
                if vol_name == "egarch":
                    shift = -(1.0 - beta_sum) * 2.0 * np.log(scale)
                elif vol_name == "aparch":
                    f = 1 / scale ** float(params["delta"])
                else:
                    f = 1 / scale**power
            elif nm in ("mu", "Const") or nm in exog_set:
                f = 1 / scale
            rows.append(
                {
                    "variable": nm,
                    "coefficient": params[nm] * f + shift,
                    "std_error": se[nm] * f,
                    "t_stat": tv[nm],
                    "p_value": pv[nm],
                    "ci_0.025": ci.loc[nm].iloc[0] * f + shift,
                    "ci_0.975": ci.loc[nm].iloc[1] * f + shift,
                }
            )
        if arma_res is not None:
            rows = _arma_rows(arma_res, scale) + rows
        coef = make_coef_table(rows)
        persistence = _persistence(vol_name, params, power)
        nobs = int(keep.sum())
        qlike_in = _qlike(cond_var[keep], resid[keep] ** 2)
        # Two-step fits report each stage's criteria under its own name: a GARCH-stage
        # likelihood on ARMA residuals is not comparable with a joint ARMA-GARCH one.
        ic = "garch_stage_" if arma_res is not None else ""
        extra_stats = [
            {"metric": f"{ic}log_likelihood", "value": float(res.loglikelihood), "split": "train"},
            {"metric": f"{ic}aic", "value": float(res.aic), "split": "train"},
            {"metric": f"{ic}bic", "value": float(res.bic), "split": "train"},
            *(
                [
                    {"metric": "mean_stage_aic", "value": float(arma_res.aic), "split": "train"},
                    {"metric": "estimation", "value": "two_step", "split": ""},
                ]
                if arma_res is not None
                else []
            ),
            *(
                [{"metric": "persistence", "value": persistence, "split": "train"}]
                if persistence is not None
                else []
            ),
            {"metric": "qlike", "value": qlike_in, "split": "train"},
            {"metric": "return_type", "value": rt, "split": ""},
            {"metric": "nobs_effective", "value": nobs, "split": "train"},
        ]
        fit_data = {
            "result": res,
            "mean_result": arma_res,
            "scale": scale,
            "outcome_name": outcome,
            "exog_vars": list(exog),
            "vol": vol_name,
            "power": power,
            "date_col": dcol,
            "return_type": rt,
            "n_obs": n,
            "y_train": y,
            "y_raw": y_raw,
            "fitted": fitted,
            "residuals": resid,
            "dates": dates,
            "cond_var": cond_var,
            "extra_outputs": {
                "conditional_variance": cond_var,
                "conditional_volatility": np.sqrt(cond_var),
            },
            "coef_table": coef,
            "extra_stats": extra_stats,
        }
        blueprint = {"formula": formula, "outcome_name": outcome, "date_col": dcol}
        return fit_data, blueprint

    # ---------------------------------------------------------------- forecasting
    def _forecast(self, fit: ModelFit, h: int, x_future: Optional[pd.DataFrame] = None):
        fd = fit.fit_data
        fkw: dict = {}
        if fd.get("exog_vars"):
            if x_future is None:
                raise ValueError("garch forecast with exogenous regressors needs x_future")
            # arch expects {name: (n_origins=1, horizon)} for out-of-sample exog
            fkw["x"] = {c: x_future[c].to_numpy(dtype=float)[None, :] for c in fd["exog_vars"]}
        needs_simulation = fd.get("vol", "garch") in _SIMULATION_VOLS or (
            fd.get("power", 2.0) != 2.0 and fd.get("vol", "garch") != "harch"
        )
        if h > 1 and needs_simulation:
            # EGARCH/APARCH and power != 2 GARCH/GJR/FIGARCH have no analytic multi-step
            # variance; seeded simulation keeps predictions deterministic across calls.
            res = fd["result"]
            dist = res.model.distribution
            dparams = res.params[dist.parameter_names()].to_numpy(dtype=float)
            # fresh, seeded copy of the fitted error distribution as the shock generator
            seeded = type(dist)(seed=np.random.default_rng(_SIM_SEED))
            fc = res.forecast(
                horizon=h,
                reindex=False,
                method="simulation",
                simulations=_N_SIMULATIONS,
                rng=seeded.simulate(dparams),
                **fkw,
            )
        else:
            fc = fd["result"].forecast(horizon=h, reindex=False, method="analytic", **fkw)
        s = fd["scale"]
        var = np.asarray(fc.variance.iloc[-1], dtype=float) / s**2
        arma_res = fd.get("mean_result")
        if arma_res is not None:
            mean = np.asarray(arma_res.forecast(steps=h), dtype=float) / s
            # Two-step ARMA-GARCH: ``var`` above is the GARCH forecast of the *innovation*
            # variance sigma2_{t+k}. The h-step forecast-error variance of the ARMA mean
            # propagates earlier innovations through the MA-infinity (psi) weights:
            #   Var(y_{t+h} | F_t) = sum_{j=0}^{h-1} psi_j^2 * sigma2_{t+h-j}.
            var = _arma_garch_variance(arma_res, var)
        else:
            mean = np.asarray(fc.mean.iloc[-1], dtype=float) / s
        return mean, var

    def _quantile(self, fit, mean, var, q):
        dist = fit.spec.args.get("distribution")
        if dist in ("skewt", "ged"):
            res = fit.fit_data["result"]
            dparams = res.params[res.model.distribution.parameter_names()].to_numpy(dtype=float)
            # arch distributions' ppf is already standardised to unit variance
            z = float(np.asarray(res.model.distribution.ppf(q, dparams)).ravel()[0])
        elif dist == "t":
            nu = float(fit.fit_data["result"].params["nu"])
            z = sps.t.ppf(q, nu) * np.sqrt((nu - 2) / nu)  # unit-variance standardised t
        else:
            z = sps.norm.ppf(q)
        return mean + z * np.sqrt(var)

    def predict_raw(
        self,
        fit: ModelFit,
        new_data: pd.DataFrame,
        type: Literal["numeric", "class", "prob", "conf_int", "quantile"] = "numeric",
        alpha: Optional[Union[float, List[float]]] = None,
    ) -> pd.DataFrame:
        if type not in ("numeric", "conf_int", "quantile"):
            raise ValueError(
                f"garch_reg supports type='numeric', 'conf_int' or 'quantile', got '{type}'"
            )
        fd = fit.fit_data
        dates = self._pred_dates(fit, new_data)
        n = len(new_data)
        exog = fd.get("exog_vars") or []

        # Rows on or before the training end get the date-matched fitted mean and
        # conditional variance (NaN for a date that is not a training date). Rows after
        # it are forecast at their own horizon (periods past the training end), in any
        # row order; exogenous future values are aligned to those steps by date.
        plan = _plan_horizon(dates, fd["dates"], model="garch_reg", need_contiguous=bool(exog))
        if plan is None:  # non-datetime dates: row k is forecast step k (legacy)
            in_pos = np.full(n, -1, dtype=int)
            future = np.ones(n, dtype=bool)
            steps = np.arange(1, n + 1)
            H = n
        else:
            in_pos, future, steps, H = plan
        mean = np.full(n, np.nan)
        var = np.full(n, np.nan)
        ins = (~future) & (in_pos >= 0)
        mean[ins] = np.asarray(fd["fitted"], dtype=float)[in_pos[ins]]
        var[ins] = np.asarray(fd["cond_var"], dtype=float)[in_pos[ins]]
        if future.any():
            x_future = None
            if exog:
                missing = [c for c in exog if c not in new_data.columns]
                if missing:
                    raise ValueError(
                        f"garch_reg was fit with exogenous regressors {exog}; forecasting "
                        f"needs their future values in new_data, but {missing} are missing."
                    )
                fut_rows = np.flatnonzero(future)
                # one row per step 1..H (checked by _plan_horizon); sort rows by step
                order = fut_rows[np.argsort(steps[fut_rows], kind="stable")]
                x_future = new_data[exog].iloc[order].reset_index(drop=True)
                xv = x_future.to_numpy(dtype=float)
                if not np.all(np.isfinite(xv)):
                    raise ValueError(
                        f"garch_reg needs finite future values for exogenous regressors "
                        f"{exog}; new_data contains NaN/inf in those columns."
                    )
            f_mean, f_var = self._forecast(fit, H, x_future)
            mean[future] = f_mean[steps[future] - 1]
            var[future] = f_var[steps[future] - 1]
        sd = np.sqrt(var)
        out = pd.DataFrame({".pred": mean})
        if type == "conf_int":
            level = _conf_int_alpha(alpha)
            out[".pred_lower"] = self._quantile(fit, mean, var, level / 2)
            out[".pred_upper"] = self._quantile(fit, mean, var, 1 - level / 2)
        elif type == "quantile":
            alphas = _normalize_alpha(alpha)
            if alphas is None:
                raise ValueError("alpha parameter is required for type='quantile'")
            for q in alphas:
                out[_alpha_to_col_name(q)] = self._quantile(fit, mean, var, q)
        out[".pred_variance"] = var
        out[".pred_volatility"] = sd
        out.index = dates
        return out

    def _test_actuals(self, fit, raw_actuals):
        rt = fit.fit_data["return_type"]
        if rt == "none":
            return raw_actuals
        prev = np.concatenate([[fit.fit_data["y_raw"][-1]], raw_actuals[:-1]])
        if rt == "log_return":
            if np.any(raw_actuals <= 0) or np.any(prev <= 0):
                raise ValueError("log_return needs strictly positive prices in the test data")
            return 100.0 * (np.log(raw_actuals) - np.log(prev))
        return raw_actuals - prev

    def _test_block(self, fit, actual, test_preds):
        if ".pred_variance" not in test_preds.columns:
            return {}, []
        var = test_preds[".pred_variance"].to_numpy(dtype=float)
        mu = test_preds[".pred"].to_numpy(dtype=float)
        sq = (actual - mu) ** 2
        rows = [{"metric": "qlike", "value": _qlike(var, sq), "split": "test"}]
        return {
            "conditional_variance": var,
            "conditional_volatility": np.sqrt(var),
        }, rows
