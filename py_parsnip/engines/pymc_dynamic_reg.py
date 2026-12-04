"""
PyMC engine for dynamic (time-varying-coefficient) Bayesian regression.

Implements a Dynamic Linear Model (DLM): the intercept and each predictor's
coefficient follow an independent Gaussian random walk over time (West &
Harrison's classic time-varying-parameter regression / Kalman-filter state-
space formulation), rather than being fixed constants as in ``linear_reg``.
"""

from typing import Dict, Any, List, Literal, Optional, Union
import warnings
import pandas as pd
import numpy as np

from py_parsnip.engine_registry import register_engine
from py_parsnip.engines.base_ts_engine import TimeSeriesEngine
from py_parsnip.model_spec import ModelSpec, ModelFit
from py_parsnip.utils import _infer_date_column, _parse_ts_formula, _expand_dot_notation


def _parse_prior(spec_str, *args, **kwargs):
    """Lazy import so registering this engine does not hard-require py_bayes at import time."""
    from py_bayes.priors import parse_prior

    return parse_prior(spec_str, *args, **kwargs)


@register_engine("dynamic_reg", "pymc")
class PymcDynamicRegEngine(TimeSeriesEngine):
    """
    PyMC engine for dynamic (time-varying-coefficient) regression.

    Raw-path time series engine (like arima_reg/prophet_reg): requires a
    date column and sorts by it before fitting, since the Gaussian-random-
    walk coefficients are defined over the TIME ORDER of observations, not
    row order.
    """

    def fit_raw(  # type: ignore[override]
        self,
        spec: ModelSpec,
        data: pd.DataFrame,
        formula: str,
        date_col: Optional[str] = None,
        original_training_data: Optional[pd.DataFrame] = None,
    ) -> tuple:
        try:
            import pymc as pm
            import arviz as az
        except ImportError:
            raise ImportError(
                "PyMC and ArviZ are required for Bayesian models. "
                "Install with: pip install pymc>=5.10.0 arviz>=0.16.0"
            )

        if date_col is None:
            inferred_date_col = _infer_date_column(data, spec.date_col, None)
        else:
            inferred_date_col = date_col

        outcome_name, exog_vars = _parse_ts_formula(formula, inferred_date_col)
        exog_vars = _expand_dot_notation(exog_vars, data, outcome_name, inferred_date_col)

        if outcome_name not in data.columns:
            raise ValueError(f"Outcome '{outcome_name}' not found in data")

        # Sort by date: the random-walk coefficients are indexed by TIME
        # ORDER, so out-of-order rows would corrupt the drift structure.
        if inferred_date_col == "__index__":
            data = data.sort_index()
            dates = data.index.values
        else:
            data = data.sort_values(inferred_date_col).reset_index(drop=True)
            dates = data[inferred_date_col].values

        y_array = data[outcome_name].to_numpy(dtype=float)
        if exog_vars:
            X = data[exog_vars]
            X_array = X.to_numpy(dtype=float)
        else:
            X_array = np.empty((len(y_array), 0))

        n_obs = len(y_array)
        n_features = X_array.shape[1]

        args = spec.args
        drift_prior = _parse_prior(args.get("prior_coef_drift", "half_cauchy(0.1)"))
        sigma_prior = _parse_prior(args.get("prior_sigma", "half_cauchy(2.5)"))

        draws = args.get("draws", 1000)
        tune = args.get("tune", 1000)
        chains = args.get("chains", 4)
        target_accept = args.get("target_accept", 0.95)
        random_seed = args.get("random_seed", None)
        progressbar = args.get("progressbar", True)

        use_trend = bool(args.get("trend", False))
        damped = bool(args.get("damped_trend", False))
        use_seasonal = bool(args.get("seasonal", False))
        seasonal_period = int(args.get("seasonal_period") or 0)

        if use_seasonal:
            if seasonal_period < 2:
                raise ValueError(f"seasonal_period must be >= 2, got {seasonal_period}")
            if n_obs < 2 * seasonal_period:
                raise ValueError(
                    f"dynamic_reg(seasonal=True, seasonal_period={seasonal_period}) needs at "
                    f"least two full cycles ({2 * seasonal_period} observations); got {n_obs}."
                )

        y_scale = float(np.std(y_array))
        if not np.isfinite(y_scale) or y_scale <= 0:
            y_scale = 1.0
        # Step-to-step variation sets the natural scale for state innovations.
        # A scale-free prior on the new states would let them absorb the
        # regression signal entirely on series whose level is far from unit scale.
        step_scale = float(np.std(np.diff(y_array))) if n_obs > 1 else y_scale
        if not np.isfinite(step_scale) or step_scale <= 0:
            step_scale = y_scale

        level_drift_prior = (
            _parse_prior(args["prior_level_drift"])
            if args.get("prior_level_drift")
            else _parse_prior(f"half_cauchy({0.02 * step_scale:.6g})")
        )
        trend_drift_prior = (
            _parse_prior(args["prior_trend_drift"])
            if args.get("prior_trend_drift")
            else _parse_prior(f"half_cauchy({0.01 * step_scale:.6g})")
        )
        seasonal_drift_prior = (
            _parse_prior(args["prior_seasonal_drift"])
            if args.get("prior_seasonal_drift")
            else _parse_prior(f"half_cauchy({0.05 * step_scale:.6g})")
        )

        import pytensor.tensor as pt

        with pm.Model() as model:
            if use_trend:
                sigma_drift_intercept = self._create_prior("sigma_level", level_drift_prior)
                sigma_trend = self._create_prior("sigma_trend", trend_drift_prior)
                level_init = pm.Normal(
                    "level_init", mu=float(np.mean(y_array)), sigma=10.0 * y_scale
                )
                slope_init = pm.Normal("slope_init", mu=0.0, sigma=step_scale)
                level_innov = pm.Normal("level_innov", 0.0, 1.0, shape=n_obs)
                slope_innov = pm.Normal("slope_innov", 0.0, 1.0, shape=n_obs)

                step_idx = np.arange(n_obs, dtype=float)
                if damped:
                    phi_trend = pm.Beta("phi_trend", alpha=9.0, beta=1.0)
                    # Closed-form damped accumulation: W[t, j] = phi^(t-j) for j <= t,
                    # avoids a pytensor scan over the whole series.
                    lag = step_idx[:, None] - step_idx[None, :]
                    causal = (lag >= 0).astype(float)
                    weights = pt.power(phi_trend, np.clip(lag, 0.0, None)) * causal
                    slope_t = phi_trend ** (step_idx + 1.0) * slope_init + sigma_trend * pt.dot(
                        weights, slope_innov
                    )
                else:
                    slope_t = slope_init + sigma_trend * pt.cumsum(slope_innov)

                slope_carried = pt.concatenate([pt.zeros(1), pt.cumsum(slope_t)[:-1]])
                intercept_t = pm.Deterministic(
                    "Intercept",
                    level_init + slope_carried + sigma_drift_intercept * pt.cumsum(level_innov),
                )
                pm.Deterministic("trend", slope_t)
            else:
                sigma_drift_intercept = self._create_prior("sigma_drift_intercept", drift_prior)
                intercept_t = pm.GaussianRandomWalk(
                    "Intercept", sigma=sigma_drift_intercept, shape=n_obs
                )

            beta_t_list = []
            for col in exog_vars:
                sigma_drift_col = self._create_prior(f"sigma_drift_{col}", drift_prior)
                beta_t_list.append(
                    pm.GaussianRandomWalk(f"beta_{col}", sigma=sigma_drift_col, shape=n_obs)
                )

            mu = intercept_t
            for i, beta_t in enumerate(beta_t_list):
                mu = mu + beta_t * X_array[:, i]

            if use_seasonal:
                n_cycles = int(np.ceil(n_obs / seasonal_period))
                sigma_seasonal = self._create_prior("sigma_seasonal", seasonal_drift_prior)
                seasonal_raw = pm.GaussianRandomWalk(
                    "seasonal_raw",
                    sigma=sigma_seasonal,
                    init_dist=pm.Normal.dist(0.0, y_scale),
                    shape=(seasonal_period, n_cycles),
                )
                # Re-centre within each cycle so the seasonal state is identified
                # against the level rather than absorbing it.
                seasonal_state = pm.Deterministic(
                    "seasonal", seasonal_raw - seasonal_raw.mean(axis=0, keepdims=True)
                )
                season_idx = np.arange(n_obs) % seasonal_period
                cycle_idx = np.arange(n_obs) // seasonal_period
                mu = mu + seasonal_state[season_idx, cycle_idx]

            sigma = self._create_prior("sigma", sigma_prior)
            y_obs = pm.Normal("y_obs", mu=mu, sigma=sigma, observed=y_array)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                from py_bayes.utils.backend import sampling_compile_kwargs

                # No-C++-compiler environments fall back to PyTensor's numba backend
                # (see py_bayes/utils/backend.py); a no-op when a compiler exists.
                compile_kwargs = sampling_compile_kwargs()
                trace = pm.sample(
                    draws=draws,
                    tune=tune,
                    chains=chains,
                    target_accept=target_accept,
                    random_seed=random_seed,
                    progressbar=progressbar,
                    return_inferencedata=True,
                    idata_kwargs={"log_likelihood": True},
                    compile_kwargs=compile_kwargs,
                )

        posterior_mean = trace.posterior.mean(dim=["chain", "draw"])
        intercept_mean = posterior_mean["Intercept"].values  # shape (n_obs,)

        # Per-time-step coefficient trajectories (posterior mean), keyed by
        # feature name -- lets callers inspect how each coefficient evolved.
        coef_trace = {"Intercept": intercept_mean}
        fitted = intercept_mean.copy()
        for i, col in enumerate(exog_vars):
            beta_mean_col = posterior_mean[f"beta_{col}"].values
            coef_trace[f"beta_{col}"] = beta_mean_col
            fitted = fitted + beta_mean_col * X_array[:, i]

        seasonal_trace = None
        if use_seasonal:
            seasonal_mean = posterior_mean["seasonal"].values
            season_idx = np.arange(n_obs) % seasonal_period
            cycle_idx = np.arange(n_obs) // seasonal_period
            seasonal_trace = seasonal_mean[season_idx, cycle_idx]
            coef_trace["seasonal"] = seasonal_trace
            fitted = fitted + seasonal_trace
        if use_trend:
            coef_trace["trend"] = posterior_mean["trend"].values

        residuals = y_array - fitted

        # Last-time-step posterior mean/std per parameter -- held constant
        # for out-of-sample forecasting (standard DLM extrapolation: with no
        # further observations, the random walk's best h-step-ahead point
        # estimate is just the last state, with variance growing by h *
        # drift_variance -- see predict_raw()).
        posterior_std = trace.posterior.std(dim=["chain", "draw"])
        last_state_mean = {"Intercept": float(intercept_mean[-1])}
        last_state_std = {"Intercept": float(posterior_std["Intercept"].values[-1])}
        for col in exog_vars:
            last_state_mean[f"beta_{col}"] = float(coef_trace[f"beta_{col}"][-1])
            last_state_std[f"beta_{col}"] = float(posterior_std[f"beta_{col}"].values[-1])

        # Persist RW innovation scales so OOS intervals use the model's
        # estimated drift variance (not last-state posterior SD).
        level_sd_name = "sigma_level" if use_trend else "sigma_drift_intercept"
        sigma_drift_means = {
            "Intercept": float(posterior_mean[level_sd_name].values),
        }
        for col in exog_vars:
            sigma_drift_means[f"beta_{col}"] = float(posterior_mean[f"sigma_drift_{col}"].values)

        state_config = {
            "trend": use_trend,
            "damped_trend": damped,
            "seasonal": use_seasonal,
            "seasonal_period": seasonal_period if use_seasonal else None,
        }
        pp_state = self._collect_pp_state(
            trace,
            exog_vars=exog_vars,
            use_trend=use_trend,
            damped=damped,
            use_seasonal=use_seasonal,
            seasonal_period=seasonal_period,
            n_obs=n_obs,
            level_sd_name=level_sd_name,
            max_draws=int(args.get("pp_draws", 2000)),
            random_seed=random_seed,
        )

        blueprint = {
            "formula": formula,
            "outcome_name": outcome_name,
            "exog_vars": exog_vars,
            "date_col": inferred_date_col,
        }

        fit_data = {
            "model": model,
            "posterior_samples": trace,
            "sampling_backend": compile_kwargs.get("mode", "default"),
            "summary": az.summary(
                trace, var_names=["Intercept", "sigma"] + [f"beta_{c}" for c in exog_vars]
            ),
            "diagnostics": {
                "rhat": az.rhat(trace),
                "ess_bulk": az.ess(trace, method="bulk"),
                "ess_tail": az.ess(trace, method="tail"),
                "divergences": (
                    int(trace.sample_stats.diverging.sum().item())
                    if hasattr(trace, "sample_stats")
                    else 0
                ),
            },
            "outcome_name": outcome_name,
            "exog_vars": exog_vars,
            "date_col": inferred_date_col,
            "y_train": y_array,
            "fitted": fitted,
            "residuals": residuals,
            "dates": dates,
            "coef_trace": coef_trace,
            "last_state_mean": last_state_mean,
            "last_state_std": last_state_std,
            "sigma_drift_means": sigma_drift_means,
            "sigma_mean": float(posterior_mean["sigma"].values),
            "n_obs": n_obs,
            "n_features": n_features,
            "state_config": state_config,
            "pp_state": pp_state,
            "seasonal_fitted": seasonal_trace,
        }

        return fit_data, blueprint

    @staticmethod
    def _flat(trace, name):
        arr = trace.posterior[name].values
        return arr.reshape((-1,) + arr.shape[2:])

    def _collect_pp_state(
        self,
        trace,
        *,
        exog_vars,
        use_trend,
        damped,
        use_seasonal,
        seasonal_period,
        n_obs,
        level_sd_name,
        max_draws=2000,
        random_seed=None,
    ):
        """Snapshot the posterior draws needed to simulate states forward.

        Only the final training state and the innovation scales are kept, so
        the stored payload is O(n_draws) rather than O(n_draws * n_obs).
        """
        total = self._flat(trace, "sigma").shape[0]
        rng = np.random.default_rng(random_seed if random_seed is not None else 0)
        if total > max_draws:
            idx = rng.choice(total, size=max_draws, replace=False)
        else:
            idx = np.arange(total)

        state = {
            "sigma": self._flat(trace, "sigma")[idx],
            "level_last": self._flat(trace, "Intercept")[idx, -1],
            "sigma_level": self._flat(trace, level_sd_name)[idx],
            "beta_last": {},
            "sigma_beta": {},
        }
        for col in exog_vars:
            state["beta_last"][col] = self._flat(trace, f"beta_{col}")[idx, -1]
            state["sigma_beta"][col] = self._flat(trace, f"sigma_drift_{col}")[idx]

        if use_trend:
            state["trend_last"] = self._flat(trace, "trend")[idx, -1]
            state["sigma_trend"] = self._flat(trace, "sigma_trend")[idx]
            state["phi_trend"] = (
                self._flat(trace, "phi_trend")[idx] if damped else np.ones(len(idx), dtype=float)
            )
        if use_seasonal:
            state["seasonal_last"] = self._flat(trace, "seasonal")[idx][:, :, -1]
            state["sigma_seasonal"] = self._flat(trace, "sigma_seasonal")[idx]
            state["seasonal_period"] = int(seasonal_period)
            state["last_position"] = int(n_obs - 1)
        return state

    def _simulate_forward(self, fit_data, X_oos, horizon, seed=None):
        """Draw the posterior predictive for `horizon` steps beyond training.

        Returns (mu_draws, y_draws), each shaped (n_draws, horizon): the
        latent mean and the observation-noise-inflated predictive draws.
        """
        pp = fit_data["pp_state"]
        cfg = fit_data["state_config"]
        exog_vars = fit_data["exog_vars"]
        rng = np.random.default_rng(seed if seed is not None else 0)

        n_draws = pp["sigma"].shape[0]
        level = pp["level_last"].astype(float).copy()
        sigma_level = pp["sigma_level"].astype(float)
        sigma_obs = pp["sigma"].astype(float)

        if cfg["trend"]:
            slope = pp["trend_last"].astype(float).copy()
            sigma_trend = pp["sigma_trend"].astype(float)
            phi = pp["phi_trend"].astype(float)

        betas = {c: pp["beta_last"][c].astype(float).copy() for c in exog_vars}

        if cfg["seasonal"]:
            period = int(pp["seasonal_period"])
            seasonal = pp["seasonal_last"].astype(float).copy()
            sigma_seasonal = pp["sigma_seasonal"].astype(float)
            last_pos = int(pp["last_position"])
            prev_cycle = last_pos // period

        mu_draws = np.empty((n_draws, horizon), dtype=float)
        for step in range(1, horizon + 1):
            if cfg["trend"]:
                new_level = level + slope + sigma_level * rng.standard_normal(n_draws)
                slope = phi * slope + sigma_trend * rng.standard_normal(n_draws)
                level = new_level
            else:
                level = level + sigma_level * rng.standard_normal(n_draws)

            mu = level.copy()

            for i, col in enumerate(exog_vars):
                betas[col] = betas[col] + pp["sigma_beta"][col] * rng.standard_normal(n_draws)
                mu = mu + betas[col] * float(X_oos[step - 1, i])

            if cfg["seasonal"]:
                pos = last_pos + step
                cycle = pos // period
                if cycle > prev_cycle:
                    for _ in range(cycle - prev_cycle):
                        seasonal = seasonal + sigma_seasonal[:, None] * rng.standard_normal(
                            (n_draws, period)
                        )
                    seasonal = seasonal - seasonal.mean(axis=1, keepdims=True)
                    prev_cycle = cycle
                mu = mu + seasonal[:, pos % period]

            mu_draws[:, step - 1] = mu

        y_draws = mu_draws + sigma_obs[:, None] * rng.standard_normal(mu_draws.shape)
        return mu_draws, y_draws

    def _create_prior(self, name: str, prior_spec: Dict[str, Any], shape: Optional[int] = None):
        """Create a PyMC prior distribution from a parsed prior_spec dict
        (mirrors py_bayes.engines.pymc_linear_reg.PymcLinearRegEngine's
        helper of the same name -- kept local to avoid a cross-package
        py_parsnip -> py_bayes runtime import for a small shared helper)."""
        import pymc as pm

        dist_name = prior_spec["dist"]

        if dist_name == "normal":
            return pm.Normal(name, mu=prior_spec["mu"], sigma=prior_spec["sigma"], shape=shape)
        elif dist_name == "student_t":
            return pm.StudentT(
                name,
                nu=prior_spec["nu"],
                mu=prior_spec["mu"],
                sigma=prior_spec["sigma"],
                shape=shape,
            )
        elif dist_name == "half_cauchy":
            return pm.HalfCauchy(name, beta=prior_spec["beta"], shape=shape)
        elif dist_name == "exponential":
            return pm.Exponential(name, lam=prior_spec["lam"], shape=shape)
        elif dist_name == "gamma":
            return pm.Gamma(name, alpha=prior_spec["alpha"], beta=prior_spec["beta"], shape=shape)
        elif dist_name == "beta":
            return pm.Beta(name, alpha=prior_spec["alpha"], beta=prior_spec["beta"], shape=shape)
        elif dist_name == "uniform":
            return pm.Uniform(
                name, lower=prior_spec["lower"], upper=prior_spec["upper"], shape=shape
            )
        else:
            raise ValueError(f"Unsupported distribution: {dist_name}")

    def fit(self, spec: ModelSpec, molded) -> Dict[str, Any]:
        raise NotImplementedError("dynamic_reg uses fit_raw() instead of fit()")

    def predict(self, fit: ModelFit, molded, type: str) -> pd.DataFrame:
        raise NotImplementedError("dynamic_reg uses predict_raw() instead of predict()")

    def predict_raw(
        self,
        fit: ModelFit,
        new_data: pd.DataFrame,
        type: Literal["numeric", "class", "prob", "conf_int", "quantile"] = "numeric",
        alpha: Optional[Union[float, List[float]]] = None,
    ) -> pd.DataFrame:
        fit_data = fit.fit_data
        exog_vars = fit_data["exog_vars"]
        date_col = fit_data["date_col"]

        missing = [v for v in exog_vars if v not in new_data.columns]
        if missing:
            raise ValueError(
                f"new_data is missing exogenous variable(s) required by dynamic_reg: "
                f"{missing}. Required: {exog_vars}"
            )

        if date_col == "__index__":
            requested_dates = new_data.index.values
        else:
            if date_col not in new_data.columns:
                raise ValueError(
                    f"new_data is missing the date column '{date_col}' used during training"
                )
            requested_dates = new_data[date_col].values

        train_dates = fit_data["dates"]
        in_sample_mu, out_of_sample_mask = self._split_in_out(
            requested_dates, train_dates, fit_data["fitted"]
        )

        # Out-of-sample rows: hold the last estimated state constant (mean
        # intercept/coefficients from the final training timestep) and
        # combine with this row's own predictors -- the DLM's coefficients
        # are not observed beyond the training window, so "last known
        # state" is the standard point-forecast convention.
        last_state_mean = fit_data["last_state_mean"]
        last_state_std = fit_data["last_state_std"]
        sigma_mean = fit_data["sigma_mean"]

        state_config = fit_data.get("state_config") or {}
        use_pp = bool(state_config.get("trend") or state_config.get("seasonal"))

        mu = in_sample_mu.copy()
        oos_positions = np.flatnonzero(out_of_sample_mask)

        if use_pp and len(oos_positions) > 0:
            X_new_all = (
                new_data[exog_vars].to_numpy(dtype=float)
                if exog_vars
                else np.empty((len(new_data), 0))
            )
            mu_draws, y_draws = self._simulate_forward(
                fit_data,
                X_new_all[oos_positions],
                len(oos_positions),
                seed=fit.spec.args.get("random_seed"),
            )
            mu[oos_positions] = mu_draws.mean(axis=0)
            result = pd.DataFrame({".pred": mu})
            if type == "conf_int":
                if alpha is None:
                    a = 0.05
                elif isinstance(alpha, (list, tuple)):
                    a = float(alpha[0])
                else:
                    a = float(alpha)
                if not (0.0 < a < 1.0):
                    raise ValueError(f"alpha must be in (0, 1), got {a}")
                from scipy.stats import norm

                z = float(norm.ppf(1.0 - a / 2.0))
                lower = np.full(len(mu), np.nan)
                upper = np.full(len(mu), np.nan)
                in_pos = np.flatnonzero(~out_of_sample_mask)
                if len(in_pos) > 0:
                    lower[in_pos] = mu[in_pos] - z * sigma_mean
                    upper[in_pos] = mu[in_pos] + z * sigma_mean
                lower[oos_positions] = np.percentile(y_draws, 100 * a / 2.0, axis=0)
                upper[oos_positions] = np.percentile(y_draws, 100 * (1 - a / 2.0), axis=0)
                result[".pred_lower"] = lower
                result[".pred_upper"] = upper
            return result

        if len(oos_positions) > 0:
            X_new = (
                new_data[exog_vars].to_numpy(dtype=float)
                if exog_vars
                else np.empty((len(new_data), 0))
            )
            oos_mu = np.full(len(oos_positions), last_state_mean["Intercept"], dtype=float)
            for i, col in enumerate(exog_vars):
                oos_mu = oos_mu + last_state_mean[f"beta_{col}"] * X_new[oos_positions, i]
            mu[oos_positions] = oos_mu

        result = pd.DataFrame({".pred": mu})

        if type == "conf_int":
            # Variance grows the further out-of-sample the forecast reaches:
            # each additional step accumulates one more random-walk
            # innovation on top of the observation noise. Steps-ahead is
            # approximated as this row's rank among the out-of-sample rows
            # (1-indexed) since dates are expected to be sorted/contiguous
            # beyond the training window (matches how new_data is normally
            # constructed for forecasting).
            #
            # Prefer estimated RW innovation scales (sigma_drift_*) persisted
            # at fit time. Coefficient drifts are weighted by X^2 so larger
            # predictor values correctly inflate predictive variance. Fall
            # back to last-state posterior SD for fits produced before that
            # field existed.
            from scipy.stats import norm

            if alpha is None:
                a = 0.05
            elif isinstance(alpha, (list, tuple)):
                a = float(alpha[0])
            else:
                a = float(alpha)
            if not (0.0 < a < 1.0):
                raise ValueError(f"alpha must be in (0, 1), got {a}")
            z = float(norm.ppf(1.0 - a / 2.0))

            se = np.full(len(mu), sigma_mean, dtype=float)
            if len(oos_positions) > 0:
                steps_ahead = np.arange(1, len(oos_positions) + 1, dtype=float)
                sigma_drift_means = fit_data.get("sigma_drift_means")
                if sigma_drift_means:
                    X_oos = (
                        new_data[exog_vars].to_numpy(dtype=float)[oos_positions]
                        if exog_vars
                        else np.empty((len(oos_positions), 0))
                    )
                    drift_var = np.full(
                        len(oos_positions),
                        float(sigma_drift_means.get("Intercept", 0.0)) ** 2,
                        dtype=float,
                    )
                    for i, col in enumerate(exog_vars):
                        sd = float(sigma_drift_means.get(f"beta_{col}", 0.0))
                        drift_var += (sd**2) * (X_oos[:, i] ** 2)
                else:
                    # Backward-compat for older fit_data without sigma_drift_means
                    drift_var = sum(last_state_std[k] ** 2 for k in last_state_std)
                se[oos_positions] = np.sqrt(sigma_mean**2 + steps_ahead * drift_var)
            result[".pred_lower"] = mu - z * se
            result[".pred_upper"] = mu + z * se

        return result

    def extract_outputs(self, fit: ModelFit) -> tuple:
        """
        Extract comprehensive three-DataFrame output.

        Coefficients report the LAST (most recent) timestep's posterior
        state -- dynamic_reg's coefficients drift over time, so a single
        "current" snapshot (the most decision-relevant value) is reported
        here rather than one row per timestep. The FULL per-timestep
        trajectory is available via ``fit.fit_data["coef_trace"]``.

        When the optional trend/seasonal states are enabled, extra component
        rows (``sigma_level``, ``sigma_trend``, ``phi_trend``,
        ``sigma_seasonal``) are appended -- never present for a default
        ``dynamic_reg()`` fit.
        """
        trace = fit.fit_data["posterior_samples"]
        exog_vars = fit.fit_data["exog_vars"]
        y_train = fit.fit_data["y_train"]
        fitted = fit.fit_data["fitted"]
        residuals = fit.fit_data["residuals"]
        dates = fit.fit_data["dates"]

        level = fit.spec.args.get("level", 0.95)
        lower_pct = (1 - level) / 2 * 100
        upper_pct = (1 + level) / 2 * 100

        model_name = fit.model_name if fit.model_name else fit.spec.model_type
        model_group_name = fit.model_group_name if fit.model_group_name else fit.spec.engine

        outputs = self._build_outputs_df(
            dates,
            y_train,
            fitted,
            residuals,
            split="train",
            model_name=model_name,
            model_group_name=model_group_name,
        )

        test_residuals = test_actuals = None
        if "test_predictions" in fit.evaluation_data:
            test_data = fit.evaluation_data["test_data"]
            test_preds = fit.evaluation_data["test_predictions"]
            outcome_col = fit.evaluation_data["outcome_col"]
            date_col = fit.fit_data.get("date_col")

            test_actuals = test_data[outcome_col].to_numpy(dtype=float)
            test_predictions = test_preds[".pred"].to_numpy(dtype=float)
            test_residuals = test_actuals - test_predictions
            if date_col == "__index__":
                test_dates = test_data.index.values
            elif date_col and date_col in test_data.columns:
                test_dates = test_data[date_col].values
            else:
                test_dates = np.arange(len(test_actuals))

            test_df = self._build_outputs_df(
                test_dates,
                test_actuals,
                test_predictions,
                test_residuals,
                split="test",
                model_name=model_name,
                model_group_name=model_group_name,
            )
            outputs = pd.concat([outputs, test_df], ignore_index=True)

        if "date" in outputs.columns and len(outputs) > 0:
            outputs["date"] = pd.to_datetime(outputs["date"])

        # ===== COEFFICIENTS (last-timestep snapshot) =====
        diagnostics = fit.fit_data["diagnostics"]
        param_names = ["Intercept"] + [f"beta_{c}" for c in exog_vars]
        term_labels = ["Intercept"] + list(exog_vars)

        coef_rows = []
        for param_name, term in zip(param_names, term_labels):
            samples_last = trace.posterior[param_name].values[:, :, -1].flatten()
            rhat_val = float(np.max(np.atleast_1d(diagnostics["rhat"][param_name].values)))
            ess_bulk_val = float(np.min(np.atleast_1d(diagnostics["ess_bulk"][param_name].values)))
            ess_tail_val = float(np.min(np.atleast_1d(diagnostics["ess_tail"][param_name].values)))
            coef_rows.append(
                {
                    "term": term,
                    "estimate": float(np.mean(samples_last)),
                    "std_error": float(np.std(samples_last)),
                    "lower_ci": float(np.percentile(samples_last, lower_pct)),
                    "upper_ci": float(np.percentile(samples_last, upper_pct)),
                    "rhat": rhat_val,
                    "ess_bulk": ess_bulk_val,
                    "ess_tail": ess_tail_val,
                    "prob_positive": float((samples_last > 0).mean()),
                    "model": fit.spec.model_type,
                    "model_group_name": fit.spec.engine,
                    "group": None,
                }
            )
        state_config = fit.fit_data.get("state_config") or {}
        component_params = []
        if state_config.get("trend"):
            component_params.append(("sigma_level", "sigma_level"))
            component_params.append(("sigma_trend", "sigma_trend"))
            if state_config.get("damped_trend"):
                component_params.append(("phi_trend", "phi_trend"))
        if state_config.get("seasonal"):
            component_params.append(("sigma_seasonal", "sigma_seasonal"))

        for param_name, term in component_params:
            samples = trace.posterior[param_name].values.flatten()
            coef_rows.append(
                {
                    "term": term,
                    "estimate": float(np.mean(samples)),
                    "std_error": float(np.std(samples)),
                    "lower_ci": float(np.percentile(samples, lower_pct)),
                    "upper_ci": float(np.percentile(samples, upper_pct)),
                    "rhat": float(np.max(np.atleast_1d(diagnostics["rhat"][param_name].values))),
                    "ess_bulk": float(
                        np.min(np.atleast_1d(diagnostics["ess_bulk"][param_name].values))
                    ),
                    "ess_tail": float(
                        np.min(np.atleast_1d(diagnostics["ess_tail"][param_name].values))
                    ),
                    "prob_positive": float((samples > 0).mean()),
                    "model": fit.spec.model_type,
                    "model_group_name": fit.spec.engine,
                    "group": None,
                }
            )

        coefficients = pd.DataFrame(coef_rows)

        # ===== STATS =====
        rmse = float(np.sqrt(np.mean(residuals**2)))
        mae = float(np.mean(np.abs(residuals)))
        y_var = np.var(y_train)
        r_squared = float(1 - np.var(residuals) / y_var) if y_var > 0 else float("nan")

        stats = self._build_stats_df(
            {
                "rmse": rmse,
                "mae": mae,
                "r_squared": r_squared,
                "max_rhat": float(coefficients["rhat"].max()),
                "min_ess_bulk": float(coefficients["ess_bulk"].min()),
                "min_ess_tail": float(coefficients["ess_tail"].min()),
            },
            split="train",
            model_name=model_name,
            model_group_name=model_group_name,
        )

        if test_residuals is not None:
            test_var = np.var(test_actuals)  # type: ignore[arg-type]
            test_stats = self._build_stats_df(
                {
                    "rmse": float(np.sqrt(np.mean(test_residuals**2))),
                    "mae": float(np.mean(np.abs(test_residuals))),
                    "r_squared": (
                        float(1 - np.var(test_residuals) / test_var)
                        if test_var > 0
                        else float("nan")
                    ),
                },
                split="test",
                model_name=model_name,
                model_group_name=model_group_name,
            )
            stats = pd.concat([stats, test_stats], ignore_index=True)

        return outputs, coefficients, stats
