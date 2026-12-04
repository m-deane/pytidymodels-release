"""Maximum-likelihood engine for arfima_reg (numpy / scipy / statsmodels tools only).

Model (on ``w_t``, the outcome after ``k = non_seasonal_differences`` integer
differences, minus the regression part ``z_t' beta``)::

    phi(L) (1 - L)^d u_t = theta(L) e_t,    e_t ~ N(0, sigma^2),   d in (-0.5, 0.5)

Estimation
----------
``method="whittle"`` (default) minimises the concentrated Whittle negative
log-likelihood over the Fourier frequencies ``lambda_j = 2 pi j / n``,
``j = 1..floor((n-1)/2)``::

    g(lambda) = |theta(e^{-i lambda})|^2 / |phi(e^{-i lambda})|^2 * |2 sin(lambda/2)|^{-2d}
    NLL       = m * [ log(mean(I_j / g_j)) + mean(log g_j) ]

with ``I_j`` the periodogram; ``sigma^2 = 2 pi mean(I_j / g_j)``. Whittle is the
standard frequency-domain approximation to the exact Gaussian likelihood and is
asymptotically efficient for ``d`` (Fox & Taqqu 1986).

``method="css"`` minimises ``(n/2) log(SSR/n)`` where the one-step errors are
``e_t = sum_{j=0}^{t} pi_j u_{t-j}`` with ``pi(L) = theta(L)^{-1} phi(L) (1-L)^d``
expanded by the binomial series over the full available history.

``d``, AR and MA parameters are optimised jointly in an unconstrained space:
``d = 0.499 tanh(.)``, AR via the Monahan/Jones PACF transform (stationary) and
MA via the same transform with the sign flipped (invertible). Standard errors
come from a numerical Hessian of the criterion in the constrained space.

Forecasting and intervals
-------------------------
Point forecasts invert the fractional filter through the AR(infinity) form
``u_t = - sum_{j>=1} pi_j u_{t-j}``, using all training history, then add the
regression part and undo the ``k`` integer differences. Interval variance at
horizon ``h`` is ``sigma^2 sum_{j<h} psi_j^2`` where ``psi(L) = theta(L) /
(phi(L) (1-L)^{d+k})`` is the MA(infinity) representation, so the band widens
with ``h`` (and keeps widening, slowly, for long memory). Parameter uncertainty
is not propagated.

Exogenous regressors are handled in two steps (OLS of ``w`` on ``[1, x]``, then
ARFIMA on the OLS residuals); the regression standard errors are not reported
because naive OLS errors are invalid under long-memory residuals.
"""

from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import optimize
from scipy.signal import fftconvolve, lfilter
from scipy.stats import norm

from py_hardhat import MoldedData
from py_parsnip.engine_registry import register_engine
from py_parsnip.engines.base_ts_engine import (
    TimeSeriesEngine,
    _alpha_to_col_name,
    _normalize_alpha,
)
from py_parsnip.model_spec import ModelFit, ModelSpec
from py_parsnip.utils import _expand_dot_notation, _infer_date_column, _parse_ts_formula
from py_parsnip.utils.metrics_utils import calculate_engine_metrics

_D_BOUND = 0.499


# ---------------------------------------------------------------------------
# Polynomial / filter helpers (module-level so tests and simulation can reuse)
# ---------------------------------------------------------------------------


def frac_diff_weights(d: float, n: int) -> np.ndarray:
    """Coefficients of ``(1 - L)^d`` up to lag ``n - 1`` (binomial expansion)."""
    w = np.empty(n, dtype=float)
    if n == 0:
        return w
    w[0] = 1.0
    for k in range(1, n):
        w[k] = w[k - 1] * (k - 1 - d) / k
    return w


def ar_inf_weights(d: float, ar: np.ndarray, ma: np.ndarray, n: int) -> np.ndarray:
    """``pi`` weights of ``theta(L)^{-1} phi(L) (1-L)^d`` (``pi_0 = 1``)."""
    phi_poly = np.r_[1.0, -np.asarray(ar, dtype=float)]
    theta_poly = np.r_[1.0, np.asarray(ma, dtype=float)]
    return np.asarray(lfilter(phi_poly, theta_poly, frac_diff_weights(d, n)))


def ma_inf_weights(d: float, ar: np.ndarray, ma: np.ndarray, n: int) -> np.ndarray:
    """``psi`` weights of ``theta(L) / (phi(L) (1-L)^d)`` (``psi_0 = 1``)."""
    phi_poly = np.r_[1.0, -np.asarray(ar, dtype=float)]
    theta_poly = np.r_[1.0, np.asarray(ma, dtype=float)]
    return np.asarray(lfilter(theta_poly, phi_poly, frac_diff_weights(-d, n)))


def simulate_arfima(
    n: int,
    d: float,
    ar=(),
    ma=(),
    sigma: float = 1.0,
    mu: float = 0.0,
    burn: int = 2000,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Simulate a stationary ARFIMA(p, d, q) path via its (truncated) MA(infinity) form."""
    rng = np.random.default_rng(seed)
    total = n + burn
    e = rng.normal(scale=sigma, size=total)
    psi = ma_inf_weights(d, np.asarray(ar, float), np.asarray(ma, float), total)
    x = fftconvolve(e, psi)[:total]
    return np.asarray(mu + x[burn:])


def _transform(params: np.ndarray, estimate_d: bool, fixed_d: float, p: int, q: int):
    from statsmodels.tsa.statespace.tools import constrain_stationary_univariate

    i = 0
    if estimate_d:
        d = _D_BOUND * np.tanh(params[0])
        i = 1
    else:
        d = fixed_d
    ar = constrain_stationary_univariate(params[i : i + p]) if p else np.zeros(0)
    ma = -constrain_stationary_univariate(params[i + p : i + p + q]) if q else np.zeros(0)
    return float(d), np.asarray(ar, float), np.asarray(ma, float)


def _untransform(d: float, ar: np.ndarray, ma: np.ndarray, estimate_d: bool) -> np.ndarray:
    from statsmodels.tsa.statespace.tools import unconstrain_stationary_univariate

    parts: List[np.ndarray] = []
    if estimate_d:
        parts.append(np.array([np.arctanh(np.clip(d / _D_BOUND, -0.999, 0.999))]))
    if len(ar):
        parts.append(np.asarray(unconstrain_stationary_univariate(np.asarray(ar, float))))
    if len(ma):
        parts.append(np.asarray(unconstrain_stationary_univariate(-np.asarray(ma, float))))
    return np.concatenate(parts) if parts else np.zeros(0)


class _Whittle:
    """Concentrated Whittle criterion for a zero-mean series ``u``."""

    def __init__(self, u: np.ndarray):
        n = len(u)
        m = (n - 1) // 2
        if m < 4:
            raise ValueError("Whittle estimation needs at least 9 observations")
        fft = np.fft.fft(u)
        self.lam = 2.0 * np.pi * np.arange(1, m + 1) / n
        self.periodogram = (np.abs(fft[1 : m + 1]) ** 2) / (2.0 * np.pi * n)
        self.m = m
        z = np.exp(-1j * self.lam)
        self._z_powers = z[None, :] ** np.arange(0, 64)[:, None]
        self._log_frac = np.log(np.abs(2.0 * np.sin(self.lam / 2.0)))

    def _g(self, d, ar, ma):
        zp = self._z_powers
        phi = 1.0 - (ar[:, None] * zp[1 : len(ar) + 1]).sum(axis=0) if len(ar) else 1.0
        theta = 1.0 + (ma[:, None] * zp[1 : len(ma) + 1]).sum(axis=0) if len(ma) else 1.0
        log_g = (
            np.log(np.abs(theta) ** 2 + 1e-300)
            - np.log(np.abs(phi) ** 2 + 1e-300)
            - 2.0 * d * self._log_frac
        )
        return log_g

    def nll(self, d, ar, ma) -> float:
        log_g = self._g(d, ar, ma)
        ratio = self.periodogram / np.exp(log_g)
        return float(self.m * (np.log(np.mean(ratio)) + np.mean(log_g)))

    def sigma2(self, d, ar, ma) -> float:
        log_g = self._g(d, ar, ma)
        return float(2.0 * np.pi * np.mean(self.periodogram / np.exp(log_g)))


def _css_errors(u: np.ndarray, d: float, ar: np.ndarray, ma: np.ndarray) -> np.ndarray:
    n = len(u)
    pi = ar_inf_weights(d, ar, ma, n)
    return np.asarray(fftconvolve(pi, u)[:n])


class _CSS:
    def __init__(self, u: np.ndarray):
        self.u = u
        self.n = len(u)

    def nll(self, d, ar, ma) -> float:
        e = _css_errors(self.u, d, ar, ma)
        ssr = float(np.dot(e, e))
        if not np.isfinite(ssr) or ssr <= 0:
            return 1e300
        return float(0.5 * self.n * np.log(ssr / self.n))

    def sigma2(self, d, ar, ma) -> float:
        e = _css_errors(self.u, d, ar, ma)
        return float(np.dot(e, e) / self.n)


def _numerical_hessian(fun, x: np.ndarray) -> np.ndarray:
    k = len(x)
    h = np.maximum(np.abs(x), 1.0) * 1e-4
    hess = np.empty((k, k))
    f0 = fun(x)
    for i in range(k):
        for j in range(i, k):
            if i == j:
                xp = x.copy()
                xm = x.copy()
                xp[i] += h[i]
                xm[i] -= h[i]
                hess[i, i] = (fun(xp) - 2.0 * f0 + fun(xm)) / h[i] ** 2
            else:
                xpp, xpm, xmp, xmm = x.copy(), x.copy(), x.copy(), x.copy()
                xpp[i] += h[i]
                xpp[j] += h[j]
                xpm[i] += h[i]
                xpm[j] -= h[j]
                xmp[i] -= h[i]
                xmp[j] += h[j]
                xmm[i] -= h[i]
                xmm[j] -= h[j]
                hess[i, j] = (fun(xpp) - fun(xpm) - fun(xmp) + fun(xmm)) / (4.0 * h[i] * h[j])
                hess[j, i] = hess[i, j]
    return hess


def estimate_arfima(
    u: np.ndarray,
    p: int,
    q: int,
    fractional_d: Union[str, float] = "estimate",
    method: str = "whittle",
) -> Dict[str, Any]:
    """Estimate ``(d, ar, ma, sigma2)`` for a zero-mean series ``u``.

    Returns a dict with keys ``d``, ``ar``, ``ma``, ``sigma2``, ``nll``,
    ``std_errors`` (aligned to ``["d"] + ar + ma`` for the estimated
    parameters; ``d``'s entry is NaN when it is held fixed), ``converged``.
    """
    u = np.asarray(u, dtype=float)
    estimate_d = fractional_d == "estimate"
    fixed_d = 0.0 if estimate_d else float(fractional_d)
    crit = _Whittle(u) if method == "whittle" else _CSS(u)

    def objective(params):
        d, ar, ma = _transform(params, estimate_d, fixed_d, p, q)
        val = crit.nll(d, ar, ma)
        return val if np.isfinite(val) else 1e300

    d_starts = [-0.2, 0.1, 0.35] if estimate_d else [fixed_d]
    arma_starts = [0.0, 0.3] if (p or q) else [0.0]
    best = None
    if not estimate_d and p == 0 and q == 0:
        best = (crit.nll(fixed_d, np.zeros(0), np.zeros(0)), np.zeros(0), True)
    else:
        for d0 in d_starts:
            for a0 in arma_starts:
                ar0 = np.full(p, a0 / max(p, 1))
                ma0 = np.full(q, a0 / max(q, 1))
                x0 = _untransform(d0, ar0, ma0, estimate_d)
                res = optimize.minimize(objective, x0, method="L-BFGS-B")
                if best is None or res.fun < best[0]:
                    best = (float(res.fun), res.x, bool(res.success))

    assert best is not None  # d_starts and arma_starts are never empty
    nll_val, x_hat, converged = best
    d_hat, ar_hat, ma_hat = _transform(np.asarray(x_hat), estimate_d, fixed_d, p, q)
    sigma2 = crit.sigma2(d_hat, ar_hat, ma_hat)

    # Standard errors from the Hessian of the criterion in the constrained space.
    theta_c = np.r_[[d_hat] if estimate_d else [], ar_hat, ma_hat].astype(float)
    std_errors: np.ndarray = np.full(len(theta_c), np.nan)
    if len(theta_c):

        def constrained_obj(theta):
            i = 1 if estimate_d else 0
            d_val = theta[0] if estimate_d else fixed_d
            return crit.nll(d_val, theta[i : i + p], theta[i + p :])

        try:
            hess = _numerical_hessian(constrained_obj, theta_c)
            cov = np.linalg.inv(hess)
            diag = np.diag(cov)
            std_errors = np.where(diag > 0, np.sqrt(np.abs(diag)), np.nan)
        except (np.linalg.LinAlgError, FloatingPointError, ValueError):
            pass

    se_d = float(std_errors[0]) if estimate_d else np.nan
    offset = 1 if estimate_d else 0
    return {
        "d": d_hat,
        "ar": ar_hat,
        "ma": ma_hat,
        "sigma2": sigma2,
        "nll": nll_val,
        "se_d": se_d,
        "se_ar": std_errors[offset : offset + p],
        "se_ma": std_errors[offset + p : offset + p + q],
        "converged": converged,
        "estimate_d": estimate_d,
    }


def _difference(x: np.ndarray, k: int) -> np.ndarray:
    for _ in range(k):
        x = np.diff(x, axis=0)
    return x


@register_engine("arfima_reg", "mle")
class ArfimaMLEEngine(TimeSeriesEngine):
    """Raw-path ARFIMA(p, d, q) engine (Whittle or CSS maximum likelihood)."""

    def fit(self, spec: ModelSpec, molded: MoldedData) -> Dict[str, Any]:
        raise NotImplementedError("arfima_reg uses fit_raw() instead of fit()")

    def predict(self, fit: ModelFit, molded: MoldedData, type: str) -> pd.DataFrame:
        raise NotImplementedError("arfima_reg uses predict_raw() instead of predict()")

    def fit_raw(  # type: ignore[override]
        self,
        spec: ModelSpec,
        data: pd.DataFrame,
        formula: str,
        date_col: Optional[str] = None,
        original_training_data: Optional[pd.DataFrame] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        args = spec.args
        p = int(args.get("non_seasonal_ar", 0))
        q = int(args.get("non_seasonal_ma", 0))
        k = int(args.get("non_seasonal_differences", 0))
        fractional_d = args.get("fractional_d", "estimate")
        if fractional_d is None:
            fractional_d = "estimate"
        with_intercept = bool(args.get("with_intercept", True))
        method = str(args.get("method", "whittle"))

        if date_col is None:
            try:
                date_col = _infer_date_column(data, spec_date_col=None, fit_date_col=None)
            except ValueError:
                date_col = None
        if (
            date_col not in (None, "__index__")
            and date_col not in data.columns
            and original_training_data is not None
            and date_col in original_training_data.columns
            and len(original_training_data) == len(data)
        ):
            data = data.copy()
            data[date_col] = original_training_data[date_col].values

        outcome_name, exog_vars = _parse_ts_formula(formula, date_col)  # type: ignore[arg-type]
        exog_vars = _expand_dot_notation(exog_vars, data, outcome_name, date_col)  # type: ignore[arg-type]
        exog_vars = [c for c in exog_vars if c != outcome_name]
        if outcome_name not in data.columns:
            raise ValueError(f"Outcome '{outcome_name}' not found in data")

        y = np.asarray(data[outcome_name].values, dtype=float)
        if not np.all(np.isfinite(y)):
            raise ValueError("arfima_reg does not accept missing or infinite outcome values")
        exog = data[exog_vars].to_numpy(dtype=float) if exog_vars else None
        if exog is not None and not np.all(np.isfinite(exog)):
            raise ValueError("arfima_reg does not accept missing exogenous values")

        n = len(y)
        min_n = 20 + k + p + q
        if n < min_n:
            raise ValueError(f"arfima_reg needs at least {min_n} observations, got {n}")

        w = _difference(y, k)
        cols: List[np.ndarray] = []
        names: List[str] = []
        if with_intercept:
            cols.append(np.ones(len(w)))
            names.append("intercept")
        if exog is not None:
            x_diff = _difference(exog, k)
            for j, name in enumerate(exog_vars):
                cols.append(x_diff[:, j])
                names.append(name)
        if cols:
            design = np.column_stack(cols)
            beta, *_ = np.linalg.lstsq(design, w, rcond=None)
            u = w - design @ beta
        else:
            beta = np.zeros(0)
            u = w.copy()

        est = estimate_arfima(u, p, q, fractional_d=fractional_d, method=method)
        e = _css_errors(u, est["d"], est["ar"], est["ma"])

        residuals = np.full(n, np.nan)
        residuals[k:] = e
        fitted = y - residuals

        if date_col == "__index__":
            dates = np.asarray(data.index.values)
        elif date_col is not None and date_col in data.columns:
            dates = np.asarray(data[date_col].values)
        else:
            dates = np.arange(n)

        # Gaussian log-likelihood of the one-step errors (for AIC/BIC).
        sigma2 = float(est["sigma2"])
        n_eff = len(e)
        loglik = float(
            -0.5 * n_eff * np.log(2.0 * np.pi * sigma2) - 0.5 * float(np.dot(e, e)) / sigma2
        )
        n_params = (1 if est["estimate_d"] else 0) + p + q + len(beta) + 1

        fit_data = {
            "y_train": y,
            "exog_train": exog,
            "w_train": w,
            "u_train": u,
            "fitted": fitted,
            "residuals": residuals,
            "dates": dates,
            "outcome_name": outcome_name,
            "exog_vars": exog_vars,
            "date_col": date_col,
            "p": p,
            "q": q,
            "k": k,
            "d": float(est["d"]),
            "ar": est["ar"],
            "ma": est["ma"],
            "sigma2": sigma2,
            "beta": beta,
            "beta_names": names,
            "se_d": est["se_d"],
            "se_ar": est["se_ar"],
            "se_ma": est["se_ma"],
            "estimate_d": est["estimate_d"],
            "method": method,
            "converged": est["converged"],
            "log_likelihood": loglik,
            "aic": -2.0 * loglik + 2.0 * n_params,
            "bic": -2.0 * loglik + np.log(n_eff) * n_params,
            "n_obs": n,
        }
        blueprint = {
            "formula": formula,
            "outcome_name": outcome_name,
            "exog_vars": exog_vars,
            "date_col": date_col,
        }
        return fit_data, blueprint

    # ------------------------------------------------------------------
    # Forecasting
    # ------------------------------------------------------------------

    @staticmethod
    def _forecast_path(info: Dict[str, Any], horizon: int, future_exog: Optional[np.ndarray]):
        """Point forecasts of the outcome and MA(inf) std errors for h = 1..horizon."""
        d, ar, ma, k = info["d"], info["ar"], info["ma"], info["k"]
        u_hist = np.asarray(info["u_train"], dtype=float)
        n_u = len(u_hist)
        pi = ar_inf_weights(d, ar, ma, n_u + horizon)
        u_ext = np.concatenate([u_hist, np.zeros(horizon)])
        for h in range(horizon):
            t = n_u + h
            # u_t = - sum_{j=1}^{t} pi_j u_{t-j}
            u_ext[t] = -float(np.dot(pi[1 : t + 1], u_ext[t - 1 :: -1]))
        u_fc = u_ext[n_u:]

        beta = np.asarray(info["beta"], dtype=float)
        reg = np.zeros(horizon)
        names = info["beta_names"]
        bi = 0
        if names and names[0] == "intercept":
            reg += beta[0]
            bi = 1
        if info["exog_vars"]:
            if future_exog is None:
                raise ValueError("arfima_reg: future exogenous values are required to forecast")
            x_train = np.asarray(info["exog_train"], dtype=float)
            x_all = np.vstack([x_train[len(x_train) - k :] if k else x_train[:0], future_exog])
            x_diff = _difference(x_all, k) if k else future_exog
            reg += x_diff @ beta[bi:]
        w_fc = u_fc + reg

        # Undo k integer differences: (1-L)^k y_t = w_t.
        y_hist = list(np.asarray(info["y_train"], dtype=float))
        if k:
            c = frac_diff_weights(float(k), k + 1)
            y_fc = np.empty(horizon)
            for h in range(horizon):
                val = w_fc[h] - sum(c[j] * y_hist[-j] for j in range(1, k + 1))
                y_fc[h] = val
                y_hist.append(val)
        else:
            y_fc = w_fc

        psi = ma_inf_weights(d + k, ar, ma, horizon)
        se = np.sqrt(info["sigma2"] * np.cumsum(psi**2))
        return y_fc, se

    def _resolve_steps(self, info, requested_dates) -> Tuple[np.ndarray, np.ndarray]:
        """Return (in-sample position or -1, out-of-sample step (>=1) or 0) per row."""
        train_dates = info["dates"]
        n_req = len(requested_dates)
        in_pos = np.full(n_req, -1)
        steps = np.zeros(n_req, dtype=int)
        try:
            req = pd.DatetimeIndex(pd.to_datetime(np.asarray(requested_dates)))
            train = pd.DatetimeIndex(pd.to_datetime(np.asarray(train_dates)))
        except (TypeError, ValueError):
            steps[:] = np.arange(1, n_req + 1)
            return in_pos, steps
        if train.has_duplicates:
            steps[:] = np.arange(1, n_req + 1)
            return in_pos, steps
        in_pos = train.get_indexer(req)
        oos = (in_pos == -1) & (req > train.max())
        if oos.any():
            freq = pd.infer_freq(train[-min(len(train), 60) :]) if len(train) >= 3 else None
            oos_dates = req[oos]
            if freq is not None:
                grid = pd.date_range(start=train.max(), periods=2, freq=freq)
                # Grow the grid until it covers the furthest requested date.
                n_periods = 2
                while grid[-1] < oos_dates.max() and n_periods < 1_000_000:
                    n_periods *= 2
                    grid = pd.date_range(start=train.max(), periods=n_periods, freq=freq)
                pos = grid.get_indexer(oos_dates)
                if (pos > 0).all():
                    steps[oos] = pos
                else:
                    freq = None
            if freq is None:
                order = pd.Series(oos_dates).rank(method="dense").astype(int).to_numpy()
                steps[oos] = order
        # Requested dates before training start (not matched) -> treat as unavailable.
        return in_pos, steps

    def predict_raw(
        self,
        fit: ModelFit,
        new_data: pd.DataFrame,
        type: Literal["numeric", "class", "prob", "conf_int", "quantile"] = "numeric",
        alpha: Optional[Union[float, List[float]]] = None,
    ) -> pd.DataFrame:
        if type not in ("numeric", "conf_int", "quantile", "pred_int"):
            raise ValueError(
                f"arfima_reg supports type='numeric', 'conf_int' or 'quantile', got {type!r}"
            )
        info = fit.fit_data
        n_req = len(new_data)
        if n_req < 1:
            raise ValueError("arfima_reg needs at least one row to predict")

        date_col = info.get("date_col")
        date_index = None
        if date_col == "__index__":
            date_index = new_data.index
        elif date_col and date_col in new_data.columns:
            date_index = pd.Index(new_data[date_col])

        if date_index is not None:
            in_pos, steps = self._resolve_steps(info, date_index)
        else:
            in_pos = np.full(n_req, -1)
            steps = np.arange(1, n_req + 1)

        unresolved = (in_pos == -1) & (steps == 0)
        if unresolved.any():
            raise ValueError(
                "arfima_reg can only predict dates inside the training window or after it; "
                f"{int(unresolved.sum())} requested date(s) precede the training data"
            )

        exog_vars = info["exog_vars"]
        horizon = int(steps.max()) if (steps > 0).any() else 0
        future_exog = None
        if horizon and exog_vars:
            missing = [c for c in exog_vars if c not in new_data.columns]
            if missing:
                raise ValueError(
                    f"arfima_reg was fit with exogenous columns {exog_vars}; "
                    f"new_data is missing {missing}"
                )
            oos_rows = np.flatnonzero(steps > 0)
            if len(np.unique(steps[oos_rows])) != horizon:
                raise ValueError(
                    "arfima_reg with exogenous regressors needs new_data rows for every "
                    f"step 1..{horizon} after the training data"
                )
            order = oos_rows[np.argsort(steps[oos_rows])]
            future_exog = new_data[exog_vars].to_numpy(dtype=float)[order]

        point = np.full(n_req, np.nan)
        se = np.full(n_req, np.nan)
        if horizon:
            y_fc, se_fc = self._forecast_path(info, horizon, future_exog)
            oos = steps > 0
            point[oos] = y_fc[steps[oos] - 1]
            se[oos] = se_fc[steps[oos] - 1]
        ins = in_pos >= 0
        if ins.any():
            point[ins] = np.asarray(info["fitted"], dtype=float)[in_pos[ins]]
            se[ins] = np.sqrt(info["sigma2"])

        result = pd.DataFrame({".pred": point})
        if type in ("conf_int", "pred_int"):
            tail = 0.05 if alpha is None else float(alpha)  # type: ignore[arg-type]
            if not 0 < tail < 1:
                raise ValueError(f"alpha must be in (0, 1), got {alpha}")
            z = float(norm.ppf(1.0 - tail / 2.0))
            result[".pred_lower"] = point - z * se
            result[".pred_upper"] = point + z * se
        elif type == "quantile":
            alphas = _normalize_alpha(alpha)
            if alphas is None:
                raise ValueError("alpha parameter is required for type='quantile'")
            for a in alphas:
                result[_alpha_to_col_name(a)] = point + float(norm.ppf(a)) * se
            if len(alphas) == 1 and alphas[0] != 0.5:
                a = min(alphas[0], 1.0 - alphas[0])
                result[".pred_lower"] = point + float(norm.ppf(a)) * se
                result[".pred_upper"] = point + float(norm.ppf(1.0 - a)) * se

        if date_index is not None:
            result.index = date_index
        return result

    # ------------------------------------------------------------------
    # Outputs
    # ------------------------------------------------------------------

    def extract_outputs(self, fit: ModelFit):
        info = fit.fit_data
        model_name = fit.model_name if fit.model_name else fit.spec.model_type
        group_name = fit.model_group_name if fit.model_group_name else ""
        y = np.asarray(info["y_train"], dtype=float)
        fitted = np.asarray(info["fitted"], dtype=float)
        residuals = np.asarray(info["residuals"], dtype=float)

        frames = [
            self._build_outputs_df(
                info.get("dates"),
                y,
                fitted,
                residuals,
                split="train",
                model_name=model_name,
                model_group_name=group_name,
            )
        ]
        test_actuals = test_pred = None
        if "test_predictions" in fit.evaluation_data:
            test_data = fit.evaluation_data["test_data"]
            test_pred = np.asarray(fit.evaluation_data["test_predictions"][".pred"], dtype=float)
            outcome_col = fit.evaluation_data["outcome_col"]
            test_actuals = np.asarray(test_data[outcome_col].values, dtype=float)
            date_col = info.get("date_col")
            if date_col == "__index__":
                test_dates = test_data.index.values
            elif date_col and date_col in test_data.columns:
                test_dates = test_data[date_col].values
            else:
                test_dates = np.arange(len(test_actuals))
            frames.append(
                self._build_outputs_df(
                    test_dates,
                    test_actuals,
                    test_pred,
                    test_actuals - test_pred,
                    split="test",
                    model_name=model_name,
                    model_group_name=group_name,
                )
            )
        outputs = pd.concat(frames, ignore_index=True)

        # Coefficients
        variables: List[str] = []
        coefs: List[float] = []
        ses: List[float] = []
        variables.append("d")
        coefs.append(float(info["d"]))
        ses.append(float(info["se_d"]))
        for i, (c, s) in enumerate(zip(info["ar"], info["se_ar"]), start=1):
            variables.append(f"ar.L{i}")
            coefs.append(float(c))
            ses.append(float(s))
        for i, (c, s) in enumerate(zip(info["ma"], info["se_ma"]), start=1):
            variables.append(f"ma.L{i}")
            coefs.append(float(c))
            ses.append(float(s))
        for name, c in zip(info["beta_names"], info["beta"]):
            variables.append(name)
            coefs.append(float(c))
            ses.append(np.nan)
        variables.append("sigma2")
        coefs.append(float(info["sigma2"]))
        ses.append(np.nan)

        coef_arr = np.asarray(coefs, dtype=float)
        se_arr = np.asarray(ses, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            t_stat = coef_arr / se_arr
        p_value = 2.0 * norm.sf(np.abs(t_stat))
        z = float(norm.ppf(0.975))
        coefficients = pd.DataFrame(
            {
                "variable": variables,
                "coefficient": coef_arr,
                "std_error": se_arr,
                "t_stat": t_stat,
                "p_value": p_value,
                "ci_0.025": coef_arr - z * se_arr,
                "ci_0.975": coef_arr + z * se_arr,
                "vif": np.nan,
            }
        )
        coefficients["model"] = model_name
        coefficients["model_group_name"] = group_name
        coefficients["group"] = "global"

        # Stats
        valid = np.isfinite(fitted)
        metrics = calculate_engine_metrics(y[valid], fitted[valid], residuals[valid])
        stats = self._build_stats_df(
            metrics, split="train", model_name=model_name, model_group_name=group_name
        )
        extra_rows: List[Dict[str, Any]] = []
        if test_actuals is not None and test_pred is not None:
            test_metrics = calculate_engine_metrics(test_actuals, test_pred)
            extra_rows.extend(
                {"metric": m, "value": v, "split": "test"} for m, v in test_metrics.items()
            )
        blueprint = fit.blueprint if isinstance(fit.blueprint, dict) else {}
        extra_rows.extend(
            [
                {"metric": "d", "value": float(info["d"]), "split": "train"},
                {"metric": "sigma2", "value": float(info["sigma2"]), "split": "train"},
                {"metric": "log_likelihood", "value": info["log_likelihood"], "split": "train"},
                {"metric": "aic", "value": info["aic"], "split": "train"},
                {"metric": "bic", "value": info["bic"], "split": "train"},
                {"metric": "method", "value": info["method"], "split": ""},
                {"metric": "converged", "value": bool(info["converged"]), "split": ""},
                {"metric": "formula", "value": blueprint.get("formula", ""), "split": ""},
                {"metric": "model_type", "value": fit.spec.model_type, "split": ""},
                {"metric": "n_obs_train", "value": info["n_obs"], "split": "train"},
            ]
        )
        if extra_rows:
            extra = pd.DataFrame(extra_rows)
            extra["model"] = model_name
            extra["model_group_name"] = group_name
            extra["group"] = "global"
            stats = pd.concat([stats, extra], ignore_index=True)
        return outputs, coefficients, stats
