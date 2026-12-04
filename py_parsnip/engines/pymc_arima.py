"""PyMC engine for ``arima_reg``: Bayesian SARIMA(p,d,q)(P,D,Q)s with regression errors.

Port of the idea behind R ``bayesmodels::sarima_reg(engine = "stan")``. The series is
differenced with ``(1 - B)^d (1 - B^s)^D``; the differenced series ``w`` is modelled as
``w_t = mu + x_t' beta + u_t`` where ``u`` follows a multiplicative seasonal ARMA with
Gaussian innovations. The likelihood is the conditional (CSS-style) Gaussian likelihood:
innovations before the first full lag window are set to zero, as in the
``bayesforecast``/``bayesmodels`` Stan programs. MA recursions use a PyTensor scan.

Forecasts are posterior predictive draws: every retained posterior draw is simulated
forward (new Gaussian innovations each step) and integrated back through the
differencing polynomial, so intervals carry both parameter and innovation uncertainty.

Engine-only args (``set_engine("pymc", ...)``): ``draws``, ``tune``, ``chains``,
``target_accept``, ``random_seed``, ``progressbar``, ``prior_coef_scale`` (sd of the
truncated-normal AR/MA priors, default 0.5), ``pp_draws`` (forecast draws kept, 500),
``level`` (credible level for the coefficient table, 0.95).
"""

from typing import Any, Dict, List, Optional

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
    numeric_exog,
    sample_model,
    sorted_series,
    subsample_index,
)
from py_parsnip.model_spec import ModelFit, ModelSpec


def diff_poly(d: int, D: int, s: int) -> np.ndarray:
    """Ascending-power coefficients of (1 - B)^d (1 - B^s)^D."""
    poly = np.array([1.0])
    for _ in range(d):
        poly = np.convolve(poly, [1.0, -1.0])
    if D > 0:
        seas = np.zeros(s + 1)
        seas[0], seas[s] = 1.0, -1.0
        for _ in range(D):
            poly = np.convolve(poly, seas)
    return poly


def apply_diff(x: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Apply an ascending lag polynomial to the rows of ``x``; drops the first len-1 rows."""
    nd = len(poly) - 1
    x = np.asarray(x, dtype=float)
    out = np.zeros((len(x) - nd,) + x.shape[1:])
    for k, c in enumerate(poly):
        if c != 0.0:
            out = out + c * x[nd - k : len(x) - k]
    return out


def expand_lag_poly(a: np.ndarray, A: np.ndarray, s: int, sign: float) -> np.ndarray:
    """Coefficients k=1..L of (1 + sign*sum a_i B^i)(1 + sign*sum A_j B^{sj}) (numpy).

    ``a``/``A`` may carry a leading draws axis: shapes (..., p) and (..., P).
    Returns shape (..., L) with L = p + s*P (lag-0 coefficient 1 dropped).
    """
    a = np.asarray(a, dtype=float)
    A = np.asarray(A, dtype=float)
    lead = a.shape[:-1] if a.ndim > 1 else A.shape[:-1] if A.ndim > 1 else ()
    p, P = a.shape[-1], A.shape[-1]
    L = p + s * P
    full = np.zeros(lead + (L + 1,))
    ones = np.ones(lead)
    small = [ones] + [sign * a[..., i] for i in range(p)]
    big = [ones] + [sign * A[..., j] for j in range(P)]
    for i, ai in enumerate(small):
        for j, Aj in enumerate(big):
            full[..., i + s * j] += ai * Aj
    return full[..., 1:]


@register_engine("arima_reg", "pymc")
class PymcArimaEngine(PymcRawTSEngineBase):
    """Bayesian SARIMA via PyMC (conditional likelihood, posterior predictive forecasts)."""

    def fit_raw(  # type: ignore[override]
        self,
        spec: ModelSpec,
        data: pd.DataFrame,
        formula: str,
        date_col: Optional[str] = None,
        original_training_data: Optional[pd.DataFrame] = None,
    ):
        pm, _ = import_pymc()
        import pytensor
        import pytensor.tensor as pt

        outcome, exog, dcol, _, _ = self._resolve(data, formula, date_col, original_training_data)
        data = sorted_series(data, dcol)
        y = data[outcome].to_numpy(dtype=float)
        dates = data.index.values if dcol == "__index__" else data[dcol].values
        if not np.all(np.isfinite(y)):
            raise ValueError("arima_reg (pymc): the outcome contains NaN/inf values")
        X = numeric_exog(data, exog, "arima_reg (pymc)")

        a = spec.args
        p = int(a.get("non_seasonal_ar") or 0)
        d = int(a.get("non_seasonal_differences") or 0)
        q = int(a.get("non_seasonal_ma") or 0)
        P = int(a.get("seasonal_ar") or 0)
        D = int(a.get("seasonal_differences") or 0)
        Q = int(a.get("seasonal_ma") or 0)
        s = int(a.get("seasonal_period") or 0)
        if (P or D or Q) and s < 2:
            raise ValueError(
                "arima_reg (pymc): seasonal_ar/differences/ma need seasonal_period >= 2"
            )
        if not (P or D or Q):
            s = max(s, 1)
        with_intercept = bool(a.get("with_intercept", True))
        coef_scale = float(a.get("prior_coef_scale", 0.5))

        dpoly = diff_poly(d, D, s)
        nd = len(dpoly) - 1
        Lp, Lq = p + s * P, q + s * Q
        w = apply_diff(y, dpoly)
        Xd = apply_diff(X, dpoly) if X.shape[1] else np.empty((len(w), 0))
        m = len(w)
        if m - Lp < 10:
            raise ValueError(
                f"arima_reg (pymc): too few observations ({len(y)}) for orders "
                f"({p},{d},{q})({P},{D},{Q})[{s}]"
            )
        w_sd = float(np.std(w)) or 1.0
        x_sd = np.where(Xd.std(axis=0) > 0, Xd.std(axis=0), 1.0) if Xd.shape[1] else np.ones(0)

        with pm.Model() as model:
            mu = (
                pm.Normal("intercept", mu=float(np.mean(w)), sigma=2.0 * w_sd)
                if with_intercept
                else pt.as_tensor_variable(0.0)
            )
            mean = mu + 0.0 * pt.zeros(m)
            if Xd.shape[1]:
                beta = pm.Normal("beta", mu=0.0, sigma=2.0 * w_sd / x_sd, shape=Xd.shape[1])
                mean = mean + pt.dot(Xd, beta)

            def tn(name, k):
                return pm.TruncatedNormal(
                    name, mu=0.0, sigma=coef_scale, lower=-0.99, upper=0.99, shape=k
                )

            ar = tn("ar", p) if p else None
            sar = tn("sar", P) if P else None
            ma = tn("ma", q) if q else None
            sma = tn("sma", Q) if Q else None
            sigma = pm.HalfNormal("sigma", sigma=w_sd)

            def sym_expand(small, big, ns, nS, sign):
                L = ns + s * nS
                coefs = [pt.as_tensor_variable(0.0) for _ in range(L + 1)]
                sm = [1.0] + [sign * small[i] for i in range(ns)]
                bg = [1.0] + [sign * big[j] for j in range(nS)]
                for i, ai in enumerate(sm):
                    for j, Aj in enumerate(bg):
                        coefs[i + s * j] = coefs[i + s * j] + ai * Aj
                return pt.stack(coefs[1:]) if L else None

            u = pt.as_tensor_variable(w) - mean
            v = u[Lp:]
            if Lp:
                # (1 - sum c_k B^k) u_t  -> u_t + sum ar_poly_k u_{t-k}
                ar_poly = sym_expand(
                    ar if ar is not None else [], sar if sar is not None else [], p, P, -1.0
                )
                for k in range(1, Lp + 1):
                    v = v + ar_poly[k - 1] * u[Lp - k : m - k]
            if Lq:
                ma_poly = sym_expand(
                    ma if ma is not None else [], sma if sma is not None else [], q, Q, 1.0
                )

                def step(v_t, prev, coefs):
                    e_t = v_t - pt.dot(coefs, prev)
                    return e_t, pt.concatenate([pt.stack([e_t]), prev[:-1]])

                (e, _), _ = pytensor.scan(
                    step,
                    sequences=[v],
                    outputs_info=[None, pt.zeros(Lq)],
                    non_sequences=[ma_poly],
                )
            else:
                e = v
            e = pm.Deterministic("innovations", e)
            pm.Potential("loglik", pm.logp(pm.Normal.dist(0.0, sigma), e).sum())

        trace = sample_model(model, a)
        diag = diagnostics(trace)

        level = float(a.get("level", 0.95))
        rows: List[Dict[str, Any]] = []
        if with_intercept:
            rows.append(
                coef_row("intercept", flat_draws(trace, "intercept"), diag, "intercept", level)
            )
        for name, k, lab in (
            ("ar", p, "ar"),
            ("ma", q, "ma"),
            ("sar", P, "sar"),
            ("sma", Q, "sma"),
        ):
            if k:
                dr = flat_draws(trace, name)
                for i in range(k):
                    rows.append(coef_row(f"{lab}{i + 1}", dr[:, i], diag, name, level))
        if exog:
            dr = flat_draws(trace, "beta")
            for i, c in enumerate(exog):
                rows.append(coef_row(c, dr[:, i], diag, "beta", level))
        sig = flat_draws(trace, "sigma")
        rows.append(coef_row("sigma", sig, diag, "sigma", level))

        e_mean = flat_draws(trace, "innovations").mean(axis=0)
        fitted = np.full(len(y), np.nan)
        start = nd + Lp
        fitted[start:] = y[start:] - e_mean
        sigma_mean = float(sig.mean())

        # Posterior state for forecasting (subsampled draws).
        idx = subsample_index(len(sig), int(a.get("pp_draws", 500)), a.get("random_seed"))

        def get(name, k):
            return flat_draws(trace, name)[idx] if k else np.zeros((len(idx), 0))

        pp = {
            "mu": flat_draws(trace, "intercept")[idx] if with_intercept else np.zeros(len(idx)),
            "beta": get("beta", len(exog)),
            "ar_full": (
                expand_lag_poly(get("ar", p), get("sar", P), s, -1.0) * -1.0
                if Lp
                else np.zeros((len(idx), 0))
            ),
            "ma_full": (
                expand_lag_poly(get("ma", q), get("sma", Q), s, 1.0)
                if Lq
                else np.zeros((len(idx), 0))
            ),
            "sigma": sig[idx],
            "e_tail": (
                flat_draws(trace, "innovations")[idx][:, max(0, m - Lp - Lq) :]
                if Lq
                else np.zeros((len(idx), 0))
            ),
        }
        # ar_full holds phi-style coefficients: u_t = sum ar_full[k] u_{t-k} + ...
        fit_data = finish_fit_data(
            trace=trace,
            model=model,
            outcome=outcome,
            exog=exog,
            date_col=dcol,
            y=y,
            dates=dates,
            fitted=fitted,
            fitted_sd=np.full(len(y), sigma_mean),
            coef_rows=rows,
            diag=diag,
            stat_vars=[
                v
                for v in ("intercept", "ar", "ma", "sar", "sma", "beta", "sigma")
                if v in trace.posterior
            ],
            extra={
                "orders": {"p": p, "d": d, "q": q, "P": P, "D": D, "Q": Q, "s": s},
                "diff_poly": dpoly,
                "w_train": w,
                "X_train": X,
                "pp_state": pp,
                "sigma_mean": sigma_mean,
            },
        )
        return fit_data, blueprint(formula, outcome, exog, dcol)

    def _simulate(self, fit: ModelFit, h: int, new_data_oos: pd.DataFrame, rng):
        fd = fit.fit_data
        pp = fd["pp_state"]
        dpoly = fd["diff_poly"]
        nd = len(dpoly) - 1
        exog = fd["exog_vars"]
        y = fd["y_train"]
        w = fd["w_train"]
        n_draws = len(pp["sigma"])
        ar_full, ma_full = pp["ar_full"], pp["ma_full"]
        Lp, Lq = ar_full.shape[1], ma_full.shape[1]

        if exog:
            Xf = numeric_exog(new_data_oos, exog, "arima_reg (pymc) forecast")
            Xall = np.vstack([fd["X_train"], Xf])
            Xd_all = apply_diff(Xall, dpoly)  # aligned with w then future
            xb_all = Xd_all @ pp["beta"].T  # (len, draws)
            xb_hist, xb_fut = xb_all[: len(w)].T, xb_all[len(w) :].T
        else:
            xb_hist = np.zeros((n_draws, len(w)))
            xb_fut = np.zeros((n_draws, h))

        u_hist = w[None, :] - pp["mu"][:, None] - xb_hist  # (draws, m)
        u_lags = u_hist[:, ::-1][:, :Lp] if Lp else np.zeros((n_draws, 0))  # most recent first
        e_lags = pp["e_tail"][:, ::-1][:, :Lq] if Lq else np.zeros((n_draws, 0))
        if e_lags.shape[1] < Lq:
            e_lags = np.hstack([e_lags, np.zeros((n_draws, Lq - e_lags.shape[1]))])
        y_lags = np.tile(y[::-1][:nd], (n_draws, 1)) if nd else np.zeros((n_draws, 0))

        out = np.empty((n_draws, h))
        for t in range(h):
            e_new = pp["sigma"] * rng.standard_normal(n_draws)
            u_new = e_new.copy()
            if Lp:
                u_new += np.sum(ar_full * u_lags, axis=1)
            if Lq:
                u_new += np.sum(ma_full * e_lags, axis=1)
            w_new = pp["mu"] + xb_fut[:, t] + u_new
            y_new = w_new - (np.sum(dpoly[1:] * y_lags, axis=1) if nd else 0.0)
            out[:, t] = y_new
            if Lp:
                u_lags = np.hstack([u_new[:, None], u_lags[:, :-1]])
            if Lq:
                e_lags = np.hstack([e_new[:, None], e_lags[:, :-1]])
            if nd:
                y_lags = np.hstack([y_new[:, None], y_lags[:, :-1]])
        return {"y": out}
