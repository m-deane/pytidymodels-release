"""PyMC engine for ``stoch_vol_reg``: stochastic volatility with AR(1) log-variance.

    r_t = mu + x_t' beta + exp(h_t / 2) z_t
    h_t = mu_h + phi (h_{t-1} - mu_h) + sigma_h eta_t,   h_0 ~ stationary distribution

Non-centred parameterisation: ``eta ~ N(0, 1)`` and the AR(1) path is built in closed
form ``x_t = sum_{j<=t} phi^(t-j) c_j eta_j`` (``c_0 = sigma_h / sqrt(1 - phi^2)``,
``c_j = sigma_h``) as a causal convolution, avoiding a scan. Priors follow ``stochvol``: ``(phi + 1)/2 ~
Beta(20, 1.5)``, ``sigma_h ~ HalfNormal(0.5)``, ``mu_h ~ Normal(0, 2)`` on the
standardised series. Reported parameters are mapped back to outcome units
(``mu_h`` shifts by ``2 log(scale)``).

In-sample conditional variance is causal. ``conditional_variance`` / ``fitted_sd`` /
train ``qlike`` hold the one-step-ahead predictive variance
``E[exp(h_t) | r_1..r_{t-1}, theta]``, averaged over a subsample of posterior parameter
draws ``theta``. It comes from a bootstrap particle filter run per draw: filtered particles
for ``h_{t-1}`` go one step through the AR(1) transition, and the lognormal correction is
applied analytically,
``E[exp(h_t) | h_{t-1}] = exp(mu_h + phi (h_{t-1} - mu_h) + sigma_h^2 / 2)``. Row 0 uses the
stationary moment ``exp(mu_h + sigma_h^2 / (2 (1 - phi^2)))``. The value for row t uses no
return from row t onward. Only the parameter draws use the full sample, as GARCH's MLE does.
This replaces the full-sample smoothed ``E[exp(h_t) | r_1..r_n]``. That smoothed estimate looked
ahead, so in-sample intervals were too narrow and train ``qlike`` was optimistic. Propagating
the smoothed ``h_{t-1}`` would still look ahead, because ``h_{t-1}`` is conditioned on r_t..r_n.
The smoothed latent path stays available as ``extra_outputs["log_variance"]``
(posterior mean of ``h_t``). Knobs: ``filter_draws`` (200) and ``filter_particles`` (200).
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
from py_parsnip.engines.arch_garch import _qlike, _to_series
from py_parsnip.model_spec import ModelFit, ModelSpec


def one_step_variance(
    resid_z: np.ndarray,
    mu_h: np.ndarray,
    phi: np.ndarray,
    sigma_h: np.ndarray,
    nu: Optional[np.ndarray],
    n_particles: int,
    seed: Optional[int],
) -> np.ndarray:
    """Causal one-step predictive variance ``E[exp(h_t) | e_1..e_{t-1}]`` (standardised scale).

    ``resid_z`` is (D, n): mean-model residuals per posterior draw. ``mu_h``/``phi``/``sigma_h``
    (and ``nu`` for Student-t, else ``None``) are length-D parameter draws. A bootstrap particle
    filter with systematic resampling runs per draw. Random numbers are drawn in fixed amounts
    that do not depend on the data, so the output at t uses ``resid_z[:, :t]`` only. Returns
    the mean over draws, length n.
    """
    resid_z = np.asarray(resid_z, dtype=float)
    D, n = resid_z.shape
    P = int(n_particles)
    if P < 1 or D < 1:
        raise ValueError(
            f"stoch_vol_reg: filter_particles and filter_draws must be >= 1, got {P} and {D}"
        )
    rng = np.random.default_rng(seed if seed is not None else 0)
    mu_h = np.asarray(mu_h, dtype=float)[:, None]
    phi = np.asarray(phi, dtype=float)[:, None]
    sig = np.asarray(sigma_h, dtype=float)[:, None]
    nu_c = None if nu is None else np.asarray(nu, dtype=float)[:, None]
    out = np.empty(n)
    offsets = np.arange(D, dtype=float)[:, None]
    # h_0 ~ stationary N(mu_h, sigma_h^2 / (1 - phi^2)), the same prior as the model's c_0
    stat_sd = sig / np.sqrt(1.0 - phi**2)
    out[0] = np.mean(np.exp(mu_h[:, 0] + 0.5 * stat_sd[:, 0] ** 2))
    h = mu_h + stat_sd * rng.standard_normal((D, P))
    for t in range(n):
        if t > 0:
            m = mu_h + phi * (h - mu_h)
            # Rao-Blackwellised lognormal moment of the one-step transition
            out[t] = np.mean(np.exp(m + 0.5 * sig**2))
            h = m + sig * rng.standard_normal((D, P))
        e = resid_z[:, t : t + 1]
        if nu_c is None:
            logw = -0.5 * (h + e**2 * np.exp(-h))
        else:
            s2 = np.exp(h) * (nu_c - 2.0) / nu_c
            logw = -0.5 * np.log(s2) - 0.5 * (nu_c + 1.0) * np.log1p(e**2 / (s2 * nu_c))
        w = np.exp(logw - logw.max(axis=1, keepdims=True))
        w /= w.sum(axis=1, keepdims=True)
        # systematic resampling, vectorised over draws via row offsets on one flat search
        cum = np.cumsum(w, axis=1)
        cum[:, -1] = 1.0
        u = (rng.uniform(size=(D, 1)) + np.arange(P)) / P
        flat = np.searchsorted((cum + offsets).ravel(), (u + offsets).ravel())
        h = h.ravel()[np.minimum(flat, D * P - 1)].reshape(D, P)
    return out


@register_engine("stoch_vol_reg", "pymc")
class PymcStochVolEngine(PymcRawTSEngineBase):
    """Bayesian stochastic volatility model via PyMC (NUTS)."""

    supports_variance = True

    def fit_raw(  # type: ignore[override]
        self,
        spec: ModelSpec,
        data: pd.DataFrame,
        formula: str,
        date_col: Optional[str] = None,
        original_training_data: Optional[pd.DataFrame] = None,
    ):
        pm, _ = import_pymc()
        import pytensor.tensor as pt
        from pytensor.tensor.signal import convolve1d

        a = spec.args
        with_mu = a.get("mean", "constant") == "constant"
        dist = a.get("distribution", "normal")
        if dist not in ("normal", "t"):
            raise ValueError(f"stoch_vol_reg: distribution must be 'normal' or 't', got {dist!r}")
        rt = a.get("return_type", "none")

        outcome, exog, dcol, _, _ = self._resolve(data, formula, date_col, original_training_data)
        data = sorted_series(data, dcol)
        y_raw = data[outcome].to_numpy(dtype=float)
        dates = data.index.values if dcol == "__index__" else data[dcol].values
        y_all = _to_series(y_raw, rt)
        X_all = numeric_exog(data, exog, "stoch_vol_reg") if exog else np.empty((len(y_all), 0))
        keep = np.isfinite(y_all)
        if keep.sum() < 30:
            raise ValueError("stoch_vol_reg needs at least 30 usable observations")
        r = y_all[keep]
        Xk = X_all[keep]
        n = len(r)
        scale = float(np.std(r)) or 1.0
        z = r / scale
        x_sd = np.where(Xk.std(axis=0) > 0, Xk.std(axis=0), 1.0) if exog else np.ones(0)
        step_idx = np.arange(n, dtype=float)

        with pm.Model() as model:
            mu = pm.Normal("mu", 0.0, 1.0) if with_mu else pt.as_tensor_variable(0.0)
            mean = mu + pt.zeros(n)
            if exog:
                beta_x = pm.Normal("beta_x", 0.0, 1.0 / x_sd, shape=len(exog))
                mean = mean + pt.dot(Xk, beta_x)
            phi_raw = pm.Beta("phi_raw", alpha=20.0, beta=1.5)
            phi = pm.Deterministic("phi", 2.0 * phi_raw - 1.0)
            sigma_h = pm.HalfNormal("sigma_h", sigma=0.5)
            mu_h = pm.Normal("mu_h_z", 0.0, 2.0)
            eta = pm.Normal("eta", 0.0, 1.0, shape=n)
            c = pt.concatenate(
                [pt.stack([sigma_h / pt.sqrt(1.0 - phi**2)]), sigma_h * pt.ones(n - 1)]
            )
            # x_t = sum_{j<=t} phi^(t-j) c_j eta_j: a causal convolution (compiled C loop).
            x = convolve1d(pt.power(phi, step_idx), c * eta, mode="full")[:n]
            h = pm.Deterministic("h_z", mu_h + x)
            sd = pt.exp(h / 2.0)
            if dist == "t":
                nu = pm.Deterministic("nu", 2.0 + pm.Gamma("nu_minus_2", alpha=2.0, beta=0.1))
                pm.StudentT("obs", nu=nu, mu=mean, sigma=sd * pt.sqrt((nu - 2.0) / nu), observed=z)
            else:
                pm.Normal("obs", mu=mean, sigma=sd, observed=z)
            pm.Deterministic("mean_z", mean)

        trace = sample_model(model, a)
        diag = diagnostics(trace)
        level = float(a.get("level", 0.95))
        log_s2 = 2.0 * np.log(scale)

        rows: List[Dict[str, Any]] = []
        if with_mu:
            rows.append(coef_row("mu", flat_draws(trace, "mu") * scale, diag, "mu", level))
        if exog:
            bx = flat_draws(trace, "beta_x")
            for i, col in enumerate(exog):
                rows.append(coef_row(col, bx[:, i] * scale, diag, "beta_x", level))
        rows.append(coef_row("mu_h", flat_draws(trace, "mu_h_z") + log_s2, diag, "mu_h_z", level))
        rows.append(coef_row("phi", flat_draws(trace, "phi"), diag, "phi_raw", level))
        rows.append(coef_row("sigma_h", flat_draws(trace, "sigma_h"), diag, "sigma_h", level))
        if dist == "t":
            rows.append(coef_row("nu", flat_draws(trace, "nu"), diag, "nu_minus_2", level))

        h_draws = flat_draws(trace, "h_z") + log_s2
        mean_z_draws = flat_draws(trace, "mean_z")
        mean_fit = mean_z_draws.mean(axis=0) * scale
        # Causal one-step predictive variance (no look-ahead), not the smoothed E[exp(h_t)].
        n_fdraws = int(a.get("filter_draws", 200))
        if n_fdraws < 1:
            raise ValueError(f"stoch_vol_reg: filter_draws must be >= 1, got {n_fdraws}")
        f_idx = subsample_index(h_draws.shape[0], n_fdraws, a.get("random_seed"))
        var_mean = (
            one_step_variance(
                z[None, :] - mean_z_draws[f_idx],
                flat_draws(trace, "mu_h_z")[f_idx],
                flat_draws(trace, "phi")[f_idx],
                flat_draws(trace, "sigma_h")[f_idx],
                flat_draws(trace, "nu")[f_idx] if dist == "t" else None,
                int(a.get("filter_particles", 200)),
                a.get("random_seed"),
            )
            * scale**2
        )
        N = len(y_all)
        cond_var = np.full(N, np.nan)
        cond_var[keep] = var_mean
        fitted = np.full(N, np.nan)
        fitted[keep] = mean_fit

        idx = subsample_index(h_draws.shape[0], int(a.get("pp_draws", 1000)), a.get("random_seed"))
        pp = {
            "mu": flat_draws(trace, "mu")[idx] * scale if with_mu else np.zeros(len(idx)),
            "beta_x": flat_draws(trace, "beta_x")[idx] * scale if exog else np.zeros((len(idx), 0)),
            "mu_h": flat_draws(trace, "mu_h_z")[idx] + log_s2,
            "phi": flat_draws(trace, "phi")[idx],
            "sigma_h": flat_draws(trace, "sigma_h")[idx],
            "h_last": h_draws[idx, -1],
            "nu": flat_draws(trace, "nu")[idx] if dist == "t" else None,
        }
        # Smoothed latent path E[h_t | r_1..r_n]. It is a state estimate, not a forecast.
        log_var = np.full(N, np.nan)
        log_var[keep] = h_draws.mean(axis=0)
        extra_stats = [
            {"metric": "qlike", "value": _qlike(var_mean, (r - mean_fit) ** 2), "split": "train"},
            {"metric": "return_type", "value": rt, "split": ""},
            {"metric": "nobs_effective", "value": int(keep.sum()), "split": "train"},
        ]
        fit_data = finish_fit_data(
            trace=trace,
            model=model,
            outcome=outcome,
            exog=exog,
            date_col=dcol,
            y=y_all,
            dates=dates,
            fitted=fitted,
            fitted_sd=np.sqrt(cond_var),
            coef_rows=rows,
            diag=diag,
            stat_vars=[
                v
                for v in ("mu", "beta_x", "mu_h_z", "phi_raw", "sigma_h", "nu_minus_2")
                if v in trace.posterior
            ],
            extra={
                "y_raw": y_raw,
                "return_type": rt,
                "cond_var": cond_var,
                "pp_state": pp,
                "extra_outputs": {
                    "conditional_variance": cond_var,
                    "conditional_volatility": np.sqrt(cond_var),
                    "log_variance": log_var,
                },
            },
            extra_stats=extra_stats,
        )
        return fit_data, blueprint(formula, outcome, exog, dcol)

    def _simulate(self, fit: ModelFit, h: int, new_data_oos: pd.DataFrame, rng):
        fd = fit.fit_data
        pp = fd["pp_state"]
        exog = fd["exog_vars"]
        n_draws = len(pp["phi"])
        if exog:
            Xf = numeric_exog(new_data_oos, exog, "stoch_vol_reg forecast")
            xb = Xf @ pp["beta_x"].T
        else:
            xb = np.zeros((h, n_draws))
        h_prev = pp["h_last"].copy()
        y = np.empty((n_draws, h))
        var = np.empty((n_draws, h))
        for t in range(h):
            h_t = (
                pp["mu_h"]
                + pp["phi"] * (h_prev - pp["mu_h"])
                + pp["sigma_h"] * rng.standard_normal(n_draws)
            )
            if pp["nu"] is not None:
                nu = pp["nu"]
                zt = rng.standard_t(nu) * np.sqrt((nu - 2.0) / nu)
            else:
                zt = rng.standard_normal(n_draws)
            y[:, t] = pp["mu"] + xb[t] + np.exp(h_t / 2.0) * zt
            var[:, t] = np.exp(h_t)
            h_prev = h_t
        return {"y": y, "var": var}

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
        rows = [{"metric": "qlike", "value": _qlike(var, (actual - mu) ** 2), "split": "test"}]
        return {"conditional_variance": var, "conditional_volatility": np.sqrt(var)}, rows
