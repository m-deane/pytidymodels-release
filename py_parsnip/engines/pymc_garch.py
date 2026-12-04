"""PyMC engine for ``garch_reg``: Bayesian GARCH(1,1), optional GARCH-in-mean, Student-t.

Port of R ``bayesmodels::garch_reg(engine = "stan")`` / ``bayesforecast::stan_garch``:

    r_t   = mu + x_t' beta + lambda * g(h_t) + eps_t,     eps_t = sqrt(h_t) z_t
    h_t   = omega + alpha * eps_{t-1}^2 + beta_1 * h_{t-1}

``z_t`` is standard normal (``distribution="normal"``) or a unit-variance Student-t
(``distribution="t"``, ``nu > 2`` estimated). ``garch_in_mean`` (engine arg via
``set_engine``/``set_args``) adds the in-mean term: ``True``/``"sd"`` uses
``g(h) = sqrt(h)`` (rugarch ``archm`` default), ``"variance"`` uses ``g(h) = h``.
Stationarity ``alpha + beta_1 < 1`` is enforced by construction
(``persistence ~ Uniform(0, 1)`` split by ``Uniform(0, 1)``), and ``omega`` is
variance-targeted: ``omega = (1 - persistence) * uncond_var`` with
``uncond_var ~ LogNormal(0, 1)`` on the standardised series. Without an in-mean term the
variance recursion is evaluated in closed form (a causal convolution); GARCH-M uses a
PyTensor scan. The series is standardised for sampling and every reported parameter
is mapped back to the outcome's units.

Supported spec args: ``p = q = 1``, ``o = 0``, ``vol = "garch"``,
``mean = "constant" | "zero"``, ``return_type``, exogenous mean regressors. Other
``garch_reg`` configurations raise ``NotImplementedError`` (use the ``arch`` engine).

Predictions add ``.pred_variance`` / ``.pred_volatility`` (posterior-mean conditional
variance); forecasts are posterior predictive simulations.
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


def _in_mean_kind(val) -> Optional[str]:
    if val in (None, False, "none", "None"):
        return None
    if val is True or val in ("sd", "volatility", "std"):
        return "sd"
    if val in ("variance", "var"):
        return "variance"
    raise ValueError(f"garch_in_mean must be False, True, 'sd' or 'variance', got {val!r}")


@register_engine("garch_reg", "pymc")
class PymcGarchEngine(PymcRawTSEngineBase):
    """Bayesian GARCH(1,1) / GARCH-M via PyMC."""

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
        import pytensor
        import pytensor.tensor as pt
        from pytensor.tensor.signal import convolve1d

        a = spec.args
        unsupported = []
        if int(a.get("p", 1)) != 1 or int(a.get("q", 1)) != 1:
            unsupported.append("p=q=1 only")
        if int(a.get("o", 0)) != 0:
            unsupported.append("o=0 only")
        if a.get("vol", "garch") != "garch":
            unsupported.append("vol='garch' only")
        if a.get("mean", "constant") not in ("constant", "zero"):
            unsupported.append("mean='constant' or 'zero' only")
        if int(a.get("ma_order", 0) or 0) != 0:
            unsupported.append("ma_order=0 only")
        dist = a.get("distribution", "normal")
        if dist not in ("normal", "t"):
            unsupported.append("distribution='normal' or 't' only")
        if unsupported:
            raise NotImplementedError(
                "garch_reg (pymc) supports a GARCH(1,1) volatility model: "
                + "; ".join(unsupported)
                + ". Use set_engine('arch') for other configurations."
            )
        in_mean = _in_mean_kind(a.get("garch_in_mean", None))
        with_mu = a.get("mean", "constant") == "constant"
        rt = a.get("return_type", "none")

        outcome, exog, dcol, _, _ = self._resolve(data, formula, date_col, original_training_data)
        data = sorted_series(data, dcol)
        y_raw = data[outcome].to_numpy(dtype=float)
        dates_all = data.index.values if dcol == "__index__" else data[dcol].values
        y_all = _to_series(y_raw, rt)
        X_all = numeric_exog(data, exog, "garch_reg (pymc)") if exog else np.empty((len(y_all), 0))
        keep = np.isfinite(y_all)
        if keep.sum() < 50:
            raise ValueError("garch_reg (pymc) needs at least 50 usable observations")
        r = y_all[keep]
        Xk = X_all[keep]
        scale = float(np.std(r)) or 1.0
        z = r / scale
        x_sd = np.where(Xk.std(axis=0) > 0, Xk.std(axis=0), 1.0) if exog else np.ones(0)
        h0 = 1.0  # standardised series has unit sample variance
        t_idx = np.arange(len(z), dtype=float)

        with pm.Model() as model:
            mu = pm.Normal("mu", 0.0, 1.0) if with_mu else pt.as_tensor_variable(0.0)
            mean_x = pt.zeros(len(z))
            if exog:
                beta_x = pm.Normal("beta_x", 0.0, 1.0 / x_sd, shape=len(exog))
                mean_x = pt.dot(Xk, beta_x)
            persistence = pm.Uniform("persistence", 0.0, 1.0)
            share = pm.Uniform("arch_share", 0.0, 1.0)
            alpha = pm.Deterministic("alpha", persistence * share)
            beta1 = pm.Deterministic("beta", persistence * (1.0 - share))
            # Variance-targeting parameterisation: omega = (1 - persistence) * uncond_var
            # removes the omega/persistence ridge that stalls NUTS near unit persistence.
            uncond_var = pm.LogNormal("uncond_var", mu=0.0, sigma=1.0)
            omega = pm.Deterministic("omega_z", (1.0 - persistence) * uncond_var)
            lam = pm.Normal("lambda_z", 0.0, 1.0) if in_mean else None

            def step(z_t, mx_t, h_prev, e_prev, mu_, om, al, be, *rest):
                h_t = om + al * e_prev**2 + be * h_prev
                m_t = mu_ + mx_t
                if in_mean == "sd":
                    m_t = m_t + rest[0] * pt.sqrt(h_t)
                elif in_mean == "variance":
                    m_t = m_t + rest[0] * h_t
                return h_t, z_t - m_t

            if in_mean:
                non_seq = [mu, omega, alpha, beta1, lam]
                (h, eps), _ = pytensor.scan(
                    step,
                    sequences=[pt.as_tensor_variable(z), mean_x],
                    outputs_info=[
                        pt.as_tensor_variable(np.float64(h0)),
                        pt.as_tensor_variable(np.float64(0.0)),
                    ],
                    non_sequences=non_seq,
                )
            else:
                # Without an in-mean term the shocks do not depend on h, so the
                # recursion has a closed form (a causal convolution, no scan):
                # h_t = omega (1 - b^(t+1)) / (1 - b) + alpha sum_{j<t} b^(t-1-j) eps_j^2
                #       + b^(t+1) h0
                eps = pt.as_tensor_variable(z) - mu - mean_x
                eps_sq_lag = pt.concatenate([pt.zeros(1), eps[:-1] ** 2])
                h = (
                    omega * (1.0 - pt.power(beta1, t_idx + 1.0)) / (1.0 - beta1)
                    + alpha * convolve1d(pt.power(beta1, t_idx), eps_sq_lag, mode="full")[: len(z)]
                    + pt.power(beta1, t_idx + 1.0) * h0
                )
            h = pm.Deterministic("h_z", h)
            eps = pm.Deterministic("eps_z", eps)
            if dist == "t":
                nu = pm.Deterministic("nu", 2.0 + pm.Gamma("nu_minus_2", alpha=2.0, beta=0.1))
                sd_t = pt.sqrt(h * (nu - 2.0) / nu)
                pm.Potential(
                    "loglik", pm.logp(pm.StudentT.dist(nu=nu, mu=0.0, sigma=sd_t), eps).sum()
                )
            else:
                pm.Potential("loglik", pm.logp(pm.Normal.dist(0.0, pt.sqrt(h)), eps).sum())

        trace = sample_model(model, a)
        diag = diagnostics(trace)
        level = float(a.get("level", 0.95))

        rows: List[Dict[str, Any]] = []
        if with_mu:
            rows.append(coef_row("mu", flat_draws(trace, "mu") * scale, diag, "mu", level))
        if exog:
            bx = flat_draws(trace, "beta_x")
            for i, c in enumerate(exog):
                rows.append(coef_row(c, bx[:, i] * scale, diag, "beta_x", level))
        rows.append(
            coef_row("omega", flat_draws(trace, "omega_z") * scale**2, diag, "omega_z", level)
        )
        rows.append(coef_row("alpha[1]", flat_draws(trace, "alpha"), diag, "persistence", level))
        rows.append(coef_row("beta[1]", flat_draws(trace, "beta"), diag, "persistence", level))
        rows.append(
            coef_row("persistence", flat_draws(trace, "persistence"), diag, "persistence", level)
        )
        lam_factor = 1.0 if in_mean == "sd" else 1.0 / scale
        if in_mean:
            rows.append(
                coef_row(
                    "lambda", flat_draws(trace, "lambda_z") * lam_factor, diag, "lambda_z", level
                )
            )
        if dist == "t":
            rows.append(coef_row("nu", flat_draws(trace, "nu"), diag, "nu_minus_2", level))

        h_mean = flat_draws(trace, "h_z").mean(axis=0) * scale**2
        eps_mean = flat_draws(trace, "eps_z").mean(axis=0) * scale
        n = len(y_all)
        cond_var = np.full(n, np.nan)
        cond_var[keep] = h_mean
        resid = np.full(n, np.nan)
        resid[keep] = eps_mean
        fitted = y_all - resid
        fitted[~keep] = np.nan

        # Forecast state from retained draws (outcome units).
        idx = subsample_index(
            flat_draws(trace, "omega_z").shape[0],
            int(a.get("pp_draws", 1000)),
            a.get("random_seed"),
        )
        pp = {
            "mu": (flat_draws(trace, "mu")[idx] * scale) if with_mu else np.zeros(len(idx)),
            "beta_x": flat_draws(trace, "beta_x")[idx] * scale if exog else np.zeros((len(idx), 0)),
            "omega": flat_draws(trace, "omega_z")[idx] * scale**2,
            "alpha": flat_draws(trace, "alpha")[idx],
            "beta": flat_draws(trace, "beta")[idx],
            "lambda": (
                flat_draws(trace, "lambda_z")[idx] * lam_factor if in_mean else np.zeros(len(idx))
            ),
            "nu": flat_draws(trace, "nu")[idx] if dist == "t" else None,
            "h_last": flat_draws(trace, "h_z")[idx, -1] * scale**2,
            "eps_last": flat_draws(trace, "eps_z")[idx, -1] * scale,
        }
        extra_stats = [
            {
                "metric": "persistence",
                "value": float(flat_draws(trace, "persistence").mean()),
                "split": "train",
            },
            {"metric": "qlike", "value": _qlike(h_mean, eps_mean**2), "split": "train"},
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
            dates=dates_all,
            fitted=fitted,
            fitted_sd=np.sqrt(cond_var),
            coef_rows=rows,
            diag=diag,
            stat_vars=[
                v
                for v in (
                    "mu",
                    "beta_x",
                    "uncond_var",
                    "persistence",
                    "arch_share",
                    "lambda_z",
                    "nu_minus_2",
                )
                if v in trace.posterior
            ],
            extra={
                "y_raw": y_raw,
                "return_type": rt,
                "cond_var": cond_var,
                "garch_in_mean": in_mean,
                "distribution": dist,
                "pp_state": pp,
                "extra_outputs": {
                    "conditional_variance": cond_var,
                    "conditional_volatility": np.sqrt(cond_var),
                },
            },
            extra_stats=extra_stats,
        )
        return fit_data, blueprint(formula, outcome, exog, dcol)

    def _simulate(self, fit: ModelFit, h: int, new_data_oos: pd.DataFrame, rng):
        fd = fit.fit_data
        pp = fd["pp_state"]
        exog = fd["exog_vars"]
        n_draws = len(pp["omega"])
        if exog:
            Xf = numeric_exog(new_data_oos, exog, "garch_reg (pymc) forecast")
            xb = Xf @ pp["beta_x"].T  # (h, draws)
        else:
            xb = np.zeros((h, n_draws))
        h_prev, e_prev = pp["h_last"].copy(), pp["eps_last"].copy()
        y = np.empty((n_draws, h))
        var = np.empty((n_draws, h))
        kind = fd["garch_in_mean"]
        for t in range(h):
            h_t = pp["omega"] + pp["alpha"] * e_prev**2 + pp["beta"] * h_prev
            if pp["nu"] is not None:
                nu = pp["nu"]
                z = rng.standard_t(nu) * np.sqrt((nu - 2.0) / nu)
            else:
                z = rng.standard_normal(n_draws)
            e_t = np.sqrt(h_t) * z
            m_t = pp["mu"] + xb[t]
            if kind == "sd":
                m_t = m_t + pp["lambda"] * np.sqrt(h_t)
            elif kind == "variance":
                m_t = m_t + pp["lambda"] * h_t
            y[:, t] = m_t + e_t
            var[:, t] = h_t
            h_prev, e_prev = h_t, e_t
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
