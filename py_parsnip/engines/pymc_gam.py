"""PyMC engine for ``gen_additive_mod``: Bayesian penalised-spline additive model.

Port of R ``bayesmodels::additive_mod`` (brms ``s()`` smooths). Each numeric predictor
with more than ``n_basis`` distinct values gets a smooth ``f_j(x_j)`` built from a cubic
B-spline basis (``n_basis`` functions, quantile knots, columns centred on the training
data); the basis spans linear functions, so no separate slope is added. Spline weights follow a second-order random
walk (Bayesian P-spline: ``Delta^2 w ~ Normal(0, tau_j)``), so ``tau_j`` is the
smoothing penalty learned from the data. Other predictors (dummies, few-level numerics)
enter linearly.

    y = b0 + sum_smooth B_j(x_j) w_j + sum_linear beta_k x_k + eps,   eps ~ Normal(0, sigma)

Spec args: ``adjust_deg_free`` -> ``n_basis`` (default 10, minimum 4);
``select_features=True`` gives each smooth a HalfCauchy(0.05) penalty prior that can
shrink a term to (near) zero, otherwise ``tau_j ~ HalfNormal(0.5)``. Predictor values
beyond the training range are clamped to it for the smooth part (the linear part
extrapolates). Engine args: ``draws``, ``tune``, ``chains``, ``target_accept``,
``random_seed``, ``progressbar``, ``level``.
"""

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from py_parsnip.engine_registry import register_engine
from py_parsnip.engines._pymc_std_common import (
    PymcStandardEngineBase,
    outcome_array,
    predictor_frame,
)
from py_parsnip.engines._pymc_ts_common import (
    coef_row,
    coef_table,
    diagnostics,
    flat_draws,
    import_pymc,
    sample_model,
)
from py_parsnip.model_spec import ModelFit, ModelSpec


def _bspline_basis(x: np.ndarray, knots: np.ndarray, lo: float, hi: float) -> np.ndarray:
    from scipy.interpolate import BSpline

    xc = np.clip(np.asarray(x, dtype=float), lo, hi)
    return np.asarray(BSpline.design_matrix(xc, knots, 3, extrapolate=False).toarray())


def _make_knots(x: np.ndarray, n_basis: int):
    lo, hi = float(np.min(x)), float(np.max(x))
    n_inner = n_basis - 4  # cubic: n_basis = n_inner + 4
    inner = np.quantile(x, np.linspace(0, 1, n_inner + 2)[1:-1]) if n_inner > 0 else np.array([])
    inner = np.unique(inner[(inner > lo) & (inner < hi)])
    knots = np.concatenate([[lo] * 4, inner, [hi] * 4])
    return knots, lo, hi


@register_engine("gen_additive_mod", "pymc")
class PymcGamEngine(PymcStandardEngineBase):
    """Bayesian P-spline GAM via PyMC."""

    def fit(self, spec: ModelSpec, molded, original_training_data=None) -> Dict[str, Any]:
        pm, _ = import_pymc()
        import pytensor.tensor as pt

        a = spec.args
        n_basis = int(a.get("adjust_deg_free") or a.get("n_basis") or 10)
        if n_basis < 4:
            raise ValueError("gen_additive_mod (pymc): adjust_deg_free (n_basis) must be >= 4")
        select = bool(a.get("select_features") or False)

        y = outcome_array(molded)
        X = predictor_frame(molded)
        if X.shape[1] == 0:
            raise ValueError("gen_additive_mod (pymc) needs at least one predictor")
        y_loc, y_sd = float(np.mean(y)), float(np.std(y)) or 1.0
        z = (y - y_loc) / y_sd
        x_loc = X.mean().to_numpy()
        x_sd = X.std(ddof=0).replace(0, 1.0).to_numpy()
        Xs = (X.to_numpy() - x_loc) / x_sd

        smooth_info = []
        for j, col in enumerate(X.columns):
            if X[col].nunique() > n_basis:
                knots, lo, hi = _make_knots(Xs[:, j], n_basis)
                B = _bspline_basis(Xs[:, j], knots, lo, hi)
                center = B.mean(axis=0)
                smooth_info.append(
                    {"col": col, "j": j, "knots": knots, "lo": lo, "hi": hi, "center": center}
                )

        smooth_cols = {info["j"] for info in smooth_info}
        lin_idx = np.array([j for j in range(X.shape[1]) if j not in smooth_cols], dtype=int)

        with pm.Model() as model:
            b0 = pm.Normal("Intercept", 0.0, 1.0)
            mu = b0 + pt.zeros(len(z))
            if len(lin_idx):
                beta = pm.Normal("beta", 0.0, 1.0, shape=len(lin_idx))
                mu = mu + pt.dot(Xs[:, lin_idx], beta)
            for k, info in enumerate(smooth_info):
                B = (
                    _bspline_basis(Xs[:, info["j"]], info["knots"], info["lo"], info["hi"])
                    - info["center"]
                )
                K = B.shape[1]
                tau = pm.HalfCauchy(f"tau_{k}", 0.05) if select else pm.HalfNormal(f"tau_{k}", 0.5)
                raw = pm.Normal(f"w_raw_{k}", 0.0, 1.0, shape=K)
                w = pm.Deterministic(f"w_{k}", tau * pt.cumsum(pt.cumsum(raw)) / np.sqrt(K))
                mu = mu + pt.dot(B, w)
            sigma = pm.HalfNormal("sigma", 1.0)
            mu = pm.Deterministic("mu", mu)
            pm.Normal("y_obs", mu=mu, sigma=sigma, observed=z)

        trace = sample_model(model, a)
        diag = diagnostics(trace)
        level = float(a.get("level", 0.95))
        rows: List[Dict[str, Any]] = []
        b0_d = flat_draws(trace, "Intercept")
        beta_d = flat_draws(trace, "beta") if len(lin_idx) else np.zeros((len(b0_d), 0))
        # Intercept on the original scale: y = y_loc + y_sd*(b0 + sum beta_j (x - loc_j)/sd_j + f)
        orig_int = y_loc + y_sd * (b0_d - beta_d @ (x_loc[lin_idx] / x_sd[lin_idx]))
        rows.append(coef_row("Intercept", orig_int, diag, "Intercept", level))
        for k, j in enumerate(lin_idx):
            rows.append(coef_row(X.columns[j], beta_d[:, k] * y_sd / x_sd[j], diag, "beta", level))
        for k, info in enumerate(smooth_info):
            B = (
                _bspline_basis(Xs[:, info["j"]], info["knots"], info["lo"], info["hi"])
                - info["center"]
            )
            f = flat_draws(trace, f"w_{k}") @ B.T * y_sd  # (draws, n)
            rows.append(coef_row(f"s({info['col']})", f.std(axis=1), diag, f"w_raw_{k}", level))
            rows.append(
                coef_row(
                    f"tau_s({info['col']})", flat_draws(trace, f"tau_{k}"), diag, f"tau_{k}", level
                )
            )
        sig = flat_draws(trace, "sigma") * y_sd
        rows.append(coef_row("sigma", sig, diag, "sigma", level))

        fitted = flat_draws(trace, "mu").mean(axis=0) * y_sd + y_loc
        stat_vars = (
            ["Intercept", "sigma"]
            + (["beta"] if len(lin_idx) else [])
            + [f"tau_{k}" for k in range(len(smooth_info))]
        )
        return {
            "model": model,
            "posterior_samples": trace,
            "diagnostics": diag,
            "stat_vars": stat_vars,
            "coef_table": coef_table(rows),
            "feature_names": list(X.columns),
            "x_loc": x_loc,
            "x_sd": x_sd,
            "y_loc": y_loc,
            "y_sd": y_sd,
            "smooth_info": smooth_info,
            "linear_idx": lin_idx,
            "sigma_draws": sig,
            "y_train": y,
            "fitted": fitted,
            "residuals": y - fitted,
            "n_obs": len(y),
            "n_features": X.shape[1],
            "original_training_data": original_training_data,
        }

    def _mu_draws(self, fit: ModelFit, X: pd.DataFrame) -> np.ndarray:
        fd = fit.fit_data
        trace = fd["posterior_samples"]
        X = X.drop(columns=[c for c in X.columns if c == "Intercept"])
        missing = [c for c in fd["feature_names"] if c not in X.columns]
        if missing:
            raise ValueError(f"gen_additive_mod (pymc): new data is missing predictors {missing}")
        Xs = (X[fd["feature_names"]].to_numpy(dtype=float) - fd["x_loc"]) / fd["x_sd"]
        lin_idx = fd["linear_idx"]
        mu = np.repeat(flat_draws(trace, "Intercept")[:, None], len(Xs), axis=1)
        if len(lin_idx):
            mu = mu + flat_draws(trace, "beta") @ Xs[:, lin_idx].T
        for k, info in enumerate(fd["smooth_info"]):
            B = (
                _bspline_basis(Xs[:, info["j"]], info["knots"], info["lo"], info["hi"])
                - info["center"]
            )
            mu = mu + flat_draws(trace, f"w_{k}") @ B.T
        return np.asarray(mu * fd["y_sd"] + fd["y_loc"])
