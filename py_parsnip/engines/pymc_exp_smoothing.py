"""PyMC engine for ``exp_smoothing``: Bayesian ETS and LGT (local-global trend).

Port of R ``bayesmodels::exp_smoothing(engine = "stan")`` (Rlgt / bayesforecast).

``trend_type="ets"`` (default) - additive-error innovations state-space ETS(A, N|A|Ad, N|A):

    yhat_t = l_{t-1} + phi b_{t-1} + s_{t-m}
    e_t    = y_t - yhat_t ~ Normal(0, sigma)
    l_t    = l_{t-1} + phi b_{t-1} + alpha e_t
    b_t    = phi b_{t-1} + beta e_t
    s_t    = s_{t-m} + gamma e_t

with ``beta = alpha * beta*`` and ``gamma = (1 - alpha) * gamma*`` (``*`` ~ U(0, 1)),
which keeps the usual ``0 < beta < alpha`` and ``0 < gamma < 1 - alpha`` region. The
initial level/trend/seasonal states are sampled. ``damping=True`` estimates
``phi ~ U(0.8, 0.98)``.

``trend_type="lgt"`` (engine arg) - Smyl's Local-and-Global-Trend model (Rlgt), for
positive series without seasonality:

    yhat_t = l_{t-1} + g * l_{t-1}^rho + lambda * b_{t-1}
    l_t    = alpha y_t + (1 - alpha) l_{t-1}
    b_t    = beta (l_t - l_{t-1}) + (1 - beta) b_{t-1}
    y_t    ~ StudentT(nu, yhat_t, sigma * l_{t-1}^tau + xi)

The global trend ``g * l^rho`` grows sub-linearly with the level; ``lambda`` weights
the local trend. Multiplicative error/trend/season components raise
``NotImplementedError``. Forecasts are posterior predictive simulations of the same
recursions. Engine args: ``draws``, ``tune``, ``chains``, ``target_accept``,
``random_seed``, ``progressbar``, ``pp_draws``, ``level``, ``trend_type``.
"""

from typing import Any, Dict, List, Mapping, Optional

import numpy as np
import pandas as pd

from py_parsnip.engine_registry import register_engine
from py_parsnip.engines._pymc_ts_common import (
    PymcRawTSEngineBase,
    blueprint,
    coef_row,
    diagnostics,
    finish_fit_data,
    flat_draws,
    import_pymc,
    sample_model,
    sorted_series,
    subsample_index,
)
from py_parsnip.model_spec import ModelFit, ModelSpec


def _f64(x):
    import pytensor.tensor as pt

    return pt.as_tensor_variable(np.asarray(x, dtype="float64"))


@register_engine("exp_smoothing", "pymc")
class PymcExpSmoothingEngine(PymcRawTSEngineBase):
    """Bayesian additive ETS / LGT via PyMC."""

    def fit_raw(  # type: ignore[override]
        self,
        spec: ModelSpec,
        data: pd.DataFrame,
        formula: str,
        date_col: Optional[str] = None,
        original_training_data: Optional[pd.DataFrame] = None,
    ):
        import_pymc()
        a = spec.args
        outcome, exog, dcol, _, _ = self._resolve(data, formula, date_col, original_training_data)
        if exog:
            raise ValueError(
                "exp_smoothing (pymc) is univariate; drop the exogenous predictors "
                f"{exog} from the formula (use 'y ~ date')."
            )
        data = sorted_series(data, dcol)
        y = data[outcome].to_numpy(dtype=float)
        dates = data.index.values if dcol == "__index__" else data[dcol].values
        if not np.all(np.isfinite(y)):
            raise ValueError("exp_smoothing (pymc): the outcome contains NaN/inf values")

        trend_type = str(a.get("trend_type", "ets")).lower()
        if trend_type not in ("ets", "lgt"):
            raise ValueError(f"trend_type must be 'ets' or 'lgt', got {trend_type!r}")
        for comp in ("error", "trend", "season"):
            if a.get(comp) == "multiplicative":
                raise NotImplementedError(
                    f"exp_smoothing (pymc) supports additive components only; got "
                    f"{comp}='multiplicative'. Use set_engine('statsmodels') instead."
                )
        if trend_type == "lgt":
            if a.get("season") is not None:
                raise NotImplementedError(
                    "trend_type='lgt' has no seasonal component (season=None)"
                )
            if np.any(y <= 0):
                raise ValueError("trend_type='lgt' needs a strictly positive series")
            fd = self._fit_lgt(y, a)
        else:
            fd = self._fit_ets(y, a)
        trace, model, rows, diag, fitted, fitted_sd, pp, cfg, stat_vars = fd
        fit_data = finish_fit_data(
            trace=trace,
            model=model,
            outcome=outcome,
            exog=[],
            date_col=dcol,
            y=y,
            dates=dates,
            fitted=fitted,
            fitted_sd=fitted_sd,
            coef_rows=rows,
            diag=diag,
            stat_vars=stat_vars,
            extra={"pp_state": pp, "ets_config": cfg},
        )
        return fit_data, blueprint(formula, outcome, [], dcol)

    # ------------------------------------------------------------------ ETS(A,*,*)
    def _fit_ets(self, y: np.ndarray, a: Mapping[str, Any]):
        pm, _ = import_pymc()
        import pytensor
        import pytensor.tensor as pt

        use_trend = a.get("trend") == "additive"
        damped = bool(a.get("damping")) and use_trend
        use_season = a.get("season") == "additive"
        m = int(a.get("seasonal_period") or 0) if use_season else 0
        if use_season and m < 2:
            raise ValueError("season='additive' needs seasonal_period >= 2")
        n = len(y)
        if n < max(10, 2 * m):
            raise ValueError(f"exp_smoothing (pymc) needs more observations (got {n})")
        scale = float(np.std(y)) or 1.0
        loc = float(np.mean(y[: max(m, 5)]))
        z = (y - loc) / scale
        dz = float(np.std(np.diff(z))) or 1.0

        with pm.Model() as model:
            alpha = pm.Uniform("alpha", 0.0, 1.0)
            l0 = pm.Normal("l0", 0.0, 1.0)
            if use_trend:
                beta = pm.Deterministic("beta", alpha * pm.Uniform("beta_star", 0.0, 1.0))
                b0 = pm.Normal("b0", 0.0, dz)
                phi = pm.Uniform("phi", 0.8, 0.98) if damped else _f64(1.0)
            else:
                beta, b0, phi = _f64(0.0), _f64(0.0), _f64(0.0)
            if use_season:
                gamma = pm.Deterministic(
                    "gamma", (1.0 - alpha) * pm.Uniform("gamma_star", 0.0, 1.0)
                )
                s_raw = pm.Normal("s0_raw", 0.0, 1.0, shape=m)
                s0 = pm.Deterministic("s0", s_raw - s_raw.mean())
            else:
                gamma, s0 = _f64(0.0), _f64(np.zeros(1))
            sigma = pm.HalfNormal("sigma", 1.0)

            def step(y_t, l, b, s, al, be, ga, ph):
                pred = l + ph * b + s[0]
                e = y_t - pred
                l_new = l + ph * b + al * e
                b_new = ph * b + be * e
                s_new = pt.concatenate([s[1:], pt.stack([s[0] + ga * e])])
                return l_new, b_new, s_new, pred

            (_, _, _, pred), _ = pytensor.scan(
                step,
                sequences=[_f64(z)],
                outputs_info=[l0 + 0.0 * alpha, b0 + 0.0 * alpha, s0 + 0.0 * alpha, None],
                non_sequences=[alpha, beta, gamma, phi],
            )
            pred = pm.Deterministic("pred_z", pred)
            pm.Potential("loglik", pm.logp(pm.Normal.dist(pred, sigma), _f64(z)).sum())

        trace = sample_model(model, a)
        diag = diagnostics(trace)
        level = float(a.get("level", 0.95))
        rows: List[Dict[str, Any]] = [
            coef_row("alpha", flat_draws(trace, "alpha"), diag, "alpha", level)
        ]
        stat_vars = ["alpha", "l0", "sigma"]
        if use_trend:
            rows.append(coef_row("beta", flat_draws(trace, "beta"), diag, "beta_star", level))
            stat_vars += ["beta_star", "b0"]
            if damped:
                rows.append(coef_row("phi", flat_draws(trace, "phi"), diag, "phi", level))
                stat_vars.append("phi")
        if use_season:
            rows.append(coef_row("gamma", flat_draws(trace, "gamma"), diag, "gamma_star", level))
            stat_vars += ["gamma_star", "s0_raw"]
        sig = flat_draws(trace, "sigma") * scale
        rows.append(coef_row("sigma", sig, diag, "sigma", level))
        fitted = flat_draws(trace, "pred_z").mean(axis=0) * scale + loc

        # Rebuild final states per retained draw by replaying the recursion in numpy.
        idx = subsample_index(len(sig), int(a.get("pp_draws", 500)), a.get("random_seed"))
        k = len(idx)
        al = flat_draws(trace, "alpha")[idx]
        be = flat_draws(trace, "beta")[idx] if use_trend else np.zeros(k)
        ph = (flat_draws(trace, "phi")[idx] if damped else np.ones(k)) if use_trend else np.zeros(k)
        ga = flat_draws(trace, "gamma")[idx] if use_season else np.zeros(k)
        lv = flat_draws(trace, "l0")[idx].copy()
        bv = flat_draws(trace, "b0")[idx].copy() if use_trend else np.zeros(k)
        sv = flat_draws(trace, "s0")[idx].copy() if use_season else np.zeros((k, 1))
        for t in range(n):
            pred = lv + ph * bv + sv[:, 0]
            e = z[t] - pred
            lv, bv = lv + ph * bv + al * e, ph * bv + be * e
            sv = np.hstack([sv[:, 1:], (sv[:, 0] + ga * e)[:, None]])
        pp = {
            "kind": "ets",
            "alpha": al,
            "beta": be,
            "phi": ph,
            "gamma": ga,
            "l": lv,
            "b": bv,
            "s": sv,
            "sigma": flat_draws(trace, "sigma")[idx],
            "scale": scale,
            "loc": loc,
        }
        cfg = {
            "trend_type": "ets",
            "trend": use_trend,
            "damped": damped,
            "season": use_season,
            "m": m,
        }
        return trace, model, rows, diag, fitted, np.full(n, float(sig.mean())), pp, cfg, stat_vars

    # ------------------------------------------------------------------ LGT
    def _fit_lgt(self, y: np.ndarray, a: Mapping[str, Any]):
        pm, _ = import_pymc()
        import pytensor
        import pytensor.tensor as pt

        n = len(y)
        if n < 10:
            raise ValueError(f"trend_type='lgt' needs at least 10 observations (got {n})")
        ysd = float(np.std(y)) or 1.0
        with pm.Model() as model:
            alpha = pm.Uniform("alpha", 0.0, 1.0)
            beta = pm.Uniform("beta", 0.0, 1.0)
            g = pm.Cauchy("coef_trend", 0.0, 0.5 * ysd / max(float(np.mean(y)), 1e-8) ** 0.5)
            rho = pm.Uniform("pow_trend", 0.0, 1.0)
            lam = pm.Uniform("loc_trend_fract", 0.0, 1.0)
            tau = pm.Uniform("pow_sigma", 0.0, 1.0)
            sigma = pm.HalfCauchy("sigma", 0.5 * ysd / max(float(np.mean(y)), 1e-8) ** 0.5)
            xi = pm.HalfNormal("offset_sigma", 0.1 * ysd)
            nu = pm.Uniform("nu", 2.0, 20.0)

            def step(y_t, l, b, al, be, g_, r_, la):
                pred = l + g_ * pt.power(l, r_) + la * b
                l_new = pt.maximum(al * y_t + (1.0 - al) * l, 1e-8)
                b_new = be * (l_new - l) + (1.0 - be) * b
                return l_new, b_new, pred, l

            (_, _, pred, l_prev), _ = pytensor.scan(
                step,
                sequences=[_f64(y[1:])],
                outputs_info=[_f64(y[0]) + 0.0 * alpha, _f64(0.0) + 0.0 * alpha, None, None],
                non_sequences=[alpha, beta, g, rho, lam],
            )
            pred = pm.Deterministic("pred", pred)
            scale_t = sigma * pt.power(l_prev, tau) + xi
            pm.Potential(
                "loglik",
                pm.logp(pm.StudentT.dist(nu=nu, mu=pred, sigma=scale_t), _f64(y[1:])).sum(),
            )
            pm.Deterministic("scale_t", scale_t)

        trace = sample_model(model, a, default_target_accept=0.95)
        diag = diagnostics(trace)
        level = float(a.get("level", 0.95))
        names = [
            ("alpha", "alpha"),
            ("beta", "beta"),
            ("coef_trend", "coef_trend"),
            ("pow_trend", "pow_trend"),
            ("loc_trend_fract", "loc_trend_fract"),
            ("sigma", "sigma"),
            ("pow_sigma", "pow_sigma"),
            ("offset_sigma", "offset_sigma"),
            ("nu", "nu"),
        ]
        rows = [coef_row(t, flat_draws(trace, v), diag, v, level) for t, v in names]
        fitted = np.full(n, np.nan)
        fitted[1:] = flat_draws(trace, "pred").mean(axis=0)
        fitted_sd = np.full(n, np.nan)
        nu_mean = float(flat_draws(trace, "nu").mean())
        fitted_sd[1:] = flat_draws(trace, "scale_t").mean(axis=0) * np.sqrt(
            nu_mean / (nu_mean - 2.0)
        )

        idx = subsample_index(
            flat_draws(trace, "alpha").shape[0], int(a.get("pp_draws", 500)), a.get("random_seed")
        )
        draws = {v: flat_draws(trace, v)[idx] for _, v in names}
        lv = np.full(len(idx), y[0])
        bv = np.zeros(len(idx))
        for t in range(1, n):
            l_new = np.maximum(draws["alpha"] * y[t] + (1 - draws["alpha"]) * lv, 1e-8)
            bv = draws["beta"] * (l_new - lv) + (1 - draws["beta"]) * bv
            lv = l_new
        pp = {"kind": "lgt", "l": lv, "b": bv, **draws}
        cfg = {"trend_type": "lgt"}
        return trace, model, rows, diag, fitted, fitted_sd, pp, cfg, [v for _, v in names]

    # ------------------------------------------------------------------ forecasting
    def _simulate(self, fit: ModelFit, h: int, new_data_oos: pd.DataFrame, rng):
        pp = fit.fit_data["pp_state"]
        out = np.empty((len(pp["l"]), h))
        lv, bv = pp["l"].copy(), pp["b"].copy()
        k = len(lv)
        if pp["kind"] == "ets":
            sv = pp["s"].copy()
            for t in range(h):
                pred = lv + pp["phi"] * bv + sv[:, 0]
                e = pp["sigma"] * rng.standard_normal(k)
                out[:, t] = (pred + e) * pp["scale"] + pp["loc"]
                lv, bv = lv + pp["phi"] * bv + pp["alpha"] * e, pp["phi"] * bv + pp["beta"] * e
                sv = np.hstack([sv[:, 1:], (sv[:, 0] + pp["gamma"] * e)[:, None]])
            return {"y": out}
        for t in range(h):
            pred = (
                lv + pp["coef_trend"] * np.power(lv, pp["pow_trend"]) + pp["loc_trend_fract"] * bv
            )
            sc = pp["sigma"] * np.power(lv, pp["pow_sigma"]) + pp["offset_sigma"]
            y_t = pred + sc * rng.standard_t(pp["nu"])
            out[:, t] = y_t
            l_new = np.maximum(pp["alpha"] * y_t + (1 - pp["alpha"]) * lv, 1e-8)
            bv = pp["beta"] * (l_new - lv) + (1 - pp["beta"]) * bv
            lv = l_new
        return {"y": out}
