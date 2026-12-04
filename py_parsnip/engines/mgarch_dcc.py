"""``mgarch`` engine for ``garch_multivariate_reg``: two-stage CCC / DCC multivariate GARCH.

Stage 1 fits a univariate constant-mean GARCH(p, q) to each series with ``arch``;
stage 2 estimates the conditional correlation of the standardized residuals,
either constant (CCC, Bollerslev 1990) or dynamic (DCC, Engle 2002) by maximising
the Gaussian correlation quasi-likelihood with ``scipy.optimize`` — the same
two-stage scheme ``rmgarch::dccfit`` uses.
"""

import warnings
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from py_hardhat import MoldedData
from py_parsnip.engine_registry import register_engine
from py_parsnip.engines.arch_garch import _plan_horizon
from py_parsnip.engines.base_ts_engine import TimeSeriesEngine
from py_parsnip.engines.multivariate_formula import parse_multivariate_endog
from py_parsnip.model_spec import ModelFit, ModelSpec
from py_parsnip.utils.metrics_utils import calculate_engine_metrics

_MIN_OBS = 100
_PRED_TYPES = ("numeric", "conf_int", "correlation", "covariance")


def _import_arch_model():
    try:
        from arch import arch_model
    except ImportError as e:  # pragma: no cover - exercised only without the extra
        raise ImportError(
            "garch_multivariate_reg requires the 'arch' package: " 'pip install -e ".[garch]"'
        ) from e
    return arch_model


def _scale_factor(y: np.ndarray) -> float:
    """Power-of-ten rescale so the optimiser sees a series with std in [1, 1000]."""
    std = float(np.std(y))
    if std <= 0 or not np.isfinite(std):
        raise ValueError("garch_multivariate_reg: every series must have positive variance")
    return 1.0 if 1.0 <= std <= 1000.0 else float(10.0 ** np.ceil(-np.log10(std)))


def _normalize(Q: np.ndarray) -> np.ndarray:
    """Q -> correlation: diag(Q)^{-1/2} Q diag(Q)^{-1/2} (works on stacked matrices)."""
    d = np.sqrt(np.diagonal(Q, axis1=-2, axis2=-1))
    R = Q / (d[..., :, None] * d[..., None, :])
    idx = np.arange(Q.shape[-1])
    R[..., idx, idx] = 1.0
    return np.asarray(R)


def _dcc_q_path(z: np.ndarray, qbar: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Q_t for t = 0..T (Q[T] is the one-step-ahead Q_{T+1}); pre-sample lags use Qbar."""
    T, N = z.shape
    zz = z[:, :, None] * z[:, None, :]
    Q = np.empty((T + 1, N, N))
    intercept = (1.0 - a.sum() - b.sum()) * qbar
    for t in range(T + 1):
        q = intercept.copy()
        for j, aj in enumerate(a):
            s = t - 1 - j
            q += aj * (zz[s] if s >= 0 else qbar)
        for j, bj in enumerate(b):
            s = t - 1 - j
            q += bj * (Q[s] if s >= 0 else qbar)
        Q[t] = q
    return Q


def _corr_loglik(z: np.ndarray, R: np.ndarray) -> float:
    """Gaussian correlation component: -0.5 * sum(log|R_t| + z' R_t^{-1} z - z'z)."""
    if R.ndim == 2:
        R = np.broadcast_to(R, (z.shape[0],) + R.shape)
    sign, logdet = np.linalg.slogdet(R)
    if np.any(sign <= 0):
        return -np.inf
    sol = np.linalg.solve(R, z[:, :, None])[:, :, 0]
    quad = np.einsum("ti,ti->t", z, sol)
    return float(-0.5 * np.sum(logdet + quad - np.einsum("ti,ti->t", z, z)))


def _fit_dcc(z: np.ndarray, qbar: np.ndarray, a_order: int, b_order: int):
    """Maximise the DCC quasi-likelihood over (a, b) with a, b >= 0 and sum < 1."""
    T = z.shape[0]

    def nll(x):
        a, b = x[:a_order], x[a_order:]
        if np.any(x < 0) or x.sum() >= 1.0:
            return 1e10
        R = _normalize(_dcc_q_path(z, qbar, a, b)[:T])
        ll = _corr_loglik(z, R)
        return 1e10 if not np.isfinite(ll) else -ll

    k = a_order + b_order
    starts = []
    for a_tot, b_tot in ((0.05, 0.90), (0.02, 0.95), (0.10, 0.80), (0.01, 0.50)):
        starts.append(np.r_[np.full(a_order, a_tot / a_order), np.full(b_order, b_tot / b_order)])
    cons = ({"type": "ineq", "fun": lambda x: 0.9999 - x.sum()},)
    best = None
    for x0 in starts:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = minimize(
                nll,
                x0,
                method="SLSQP",
                bounds=[(0.0, 0.9999)] * k,
                constraints=cons,
                options={"maxiter": 500, "ftol": 1e-10},
            )
        x = np.clip(res.x, 0.0, None)
        if x.sum() >= 0.9999:
            x = x * 0.9999 / x.sum()
        val = nll(x)
        if best is None or val < best[1]:
            best = (x, val, bool(res.success))
    assert best is not None  # starts is never empty
    x, val, ok = best
    return x[:a_order], x[a_order:], -val, ok


@register_engine("garch_multivariate_reg", "mgarch")
class MgarchDCCEngine(TimeSeriesEngine):
    """Raw-path CCC/DCC multivariate GARCH (constant mean per series, no exogenous regressors).

    Coefficient standard errors are reported for the univariate stage (``arch``'s
    robust errors). DCC ``a``/``b`` and correlation entries carry no standard error:
    naive second-stage errors ignore first-stage estimation uncertainty.

    Prediction rows are placed by date: rows on or before the last training date get the
    fitted mean, filtered variance and conditional correlation ``R_t`` (``.step`` 0);
    later rows are forecast at their own horizon (``.step`` = periods past the training
    end), whatever their order in ``new_data`` and with gaps allowed. Without a date
    column, row k is forecast as step k.
    """

    def fit(self, spec: ModelSpec, molded: MoldedData) -> Dict[str, Any]:
        raise NotImplementedError("garch_multivariate_reg uses fit_raw() instead of fit()")

    def predict(self, fit: ModelFit, molded: MoldedData, type: str) -> pd.DataFrame:
        raise NotImplementedError("garch_multivariate_reg uses predict_raw() instead of predict()")

    # ------------------------------------------------------------------ fit
    def fit_raw(
        self,
        spec: ModelSpec,
        data: pd.DataFrame,
        formula: str,
        date_col: Optional[str] = None,
        **kwargs,
    ):
        arch_model = _import_arch_model()
        y_df, exog, names, exog_vars, dates = parse_multivariate_endog(
            data, formula, date_col, min_outcomes=2
        )
        if exog_vars:
            raise ValueError(
                "garch_multivariate_reg does not support exogenous regressors "
                f"({exog_vars}); use a formula like 'r1 + r2 ~ date'"
            )
        try:
            Y = np.asarray(y_df, dtype=float)
        except (TypeError, ValueError) as e:
            raise ValueError("garch_multivariate_reg outcomes must be numeric") from e
        if not np.all(np.isfinite(Y)):
            raise ValueError(
                "garch_multivariate_reg needs finite outcomes; drop or impute missing rows first"
            )
        T, N = Y.shape
        if T < _MIN_OBS:
            raise ValueError(f"garch_multivariate_reg needs at least {_MIN_OBS} observations")

        a = spec.args
        mtype = a.get("type", "dcc")
        p, q = int(a.get("p", 1)), int(a.get("q", 1))
        a_order, b_order = int(a.get("a_order", 1)), int(a.get("b_order", 1))
        dist = a.get("distribution", "normal")

        results, scales = [], []
        mu = np.empty(N)
        sigma = np.empty((T, N))
        z = np.empty((T, N))
        uni_ll = np.empty(N)
        coef_rows: List[dict] = []
        n_params = 0
        for i, name in enumerate(names):
            s = _scale_factor(Y[:, i])
            am = arch_model(
                Y[:, i] * s, mean="Constant", vol="GARCH", p=p, q=q, dist=dist, rescale=False
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = am.fit(disp="off", show_warning=False)
            results.append(res)
            scales.append(s)
            vol = np.asarray(res.conditional_volatility, dtype=float)
            resid = np.asarray(res.resid, dtype=float)
            mu[i] = float(res.params["mu"]) / s
            sigma[:, i] = vol / s
            z[:, i] = resid / vol
            # density of y = s * density of s*y  ->  loglik_y = loglik_{sy} + T log s
            uni_ll[i] = float(res.loglikelihood) + T * np.log(s)
            n_params += len(res.params)
            for pname in res.params.index:
                f = 1.0 / s if pname == "mu" else (1.0 / s**2 if pname == "omega" else 1.0)
                coef_rows.append(
                    {
                        "variable": f"{name}_{pname}",
                        "coefficient": float(res.params[pname]) * f,
                        "std_error": float(res.std_err[pname]) * f,
                        "t_stat": float(res.tvalues[pname]),
                        "p_value": float(res.pvalues[pname]),
                        "outcome_variable": name,
                    }
                )

        qbar = z.T @ z / T
        rbar = _normalize(qbar.copy())
        pairs = [(i, j) for i in range(N) for j in range(i + 1, N)]
        if mtype == "ccc":
            R_const = np.corrcoef(z.T)
            cond_corr = np.broadcast_to(R_const, (T, N, N)).copy()
            corr_ll = _corr_loglik(z, R_const)
            a_hat = np.zeros(0)
            b_hat = np.zeros(0)
            q_next = None
            converged = True
            for i, j in pairs:
                coef_rows.append(self._joint_row(f"rho[{names[i]},{names[j]}]", R_const[i, j]))
            n_params += len(pairs)
            rbar = R_const
        else:
            a_hat, b_hat, corr_ll, converged = _fit_dcc(z, qbar, a_order, b_order)
            Q = _dcc_q_path(z, qbar, a_hat, b_hat)
            cond_corr = _normalize(Q[:T])
            q_next = Q[T]
            for j, v in enumerate(a_hat, start=1):
                coef_rows.append(self._joint_row(f"dcc_a[{j}]", v))
            for j, v in enumerate(b_hat, start=1):
                coef_rows.append(self._joint_row(f"dcc_b[{j}]", v))
            for i, j in pairs:
                coef_rows.append(self._joint_row(f"rbar[{names[i]},{names[j]}]", rbar[i, j]))
            # a, b plus the targeted unconditional correlations (rmgarch counts them too)
            n_params += a_order + b_order + len(pairs)

        cond_cov = cond_corr * (sigma[:, :, None] * sigma[:, None, :])
        loglik = float(uni_ll.sum() + corr_ll)

        fitted = np.broadcast_to(mu, (T, N)).copy()
        fit_data = {
            "type": mtype,
            "distribution": dist,
            "arch_results": results,
            "scales": scales,
            "outcome_names": names,
            "y_train": Y,
            "fitted": fitted,
            "residuals": Y - fitted,
            "cond_var": sigma**2,
            "std_resid": z,
            "cond_corr": cond_corr,
            "cond_cov": cond_cov,
            "qbar": qbar,
            "rbar": rbar,
            "q_next": q_next,
            "dcc_a": a_hat,
            "dcc_b": b_hat,
            "dcc_converged": converged,
            "mu": mu,
            "loglik": loglik,
            "univariate_loglik": uni_ll,
            "corr_loglik": float(corr_ll),
            "n_params": int(n_params),
            "n_obs": int(T),
            "dates": dates,
            "date_col": date_col,
            "coef_rows": coef_rows,
        }
        blueprint = {"formula": formula, "outcome_names": names, "date_col": date_col}
        return fit_data, blueprint

    @staticmethod
    def _joint_row(variable: str, value: float) -> dict:
        return {
            "variable": variable,
            "coefficient": float(value),
            "std_error": np.nan,
            "t_stat": np.nan,
            "p_value": np.nan,
            "outcome_variable": "joint",
        }

    # -------------------------------------------------------------- forecast
    def _forecast(self, fit: ModelFit, h: int):
        """Per-series mean/variance (h x N) and correlation matrices (h x N x N)."""
        info = fit.fit_data
        N = len(info["outcome_names"])
        mean = np.empty((h, N))
        var = np.empty((h, N))
        for i, (res, s) in enumerate(zip(info["arch_results"], info["scales"])):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fc = res.forecast(horizon=h, reindex=False)
            mean[:, i] = np.asarray(fc.mean.iloc[-1], dtype=float) / s
            var[:, i] = np.asarray(fc.variance.iloc[-1], dtype=float) / s**2
        rbar = info["rbar"]
        if info["type"] == "ccc":
            corr = np.broadcast_to(rbar, (h, N, N)).copy()
        else:
            r1 = _normalize(info["q_next"].copy())
            theta = float(np.sum(info["dcc_a"]) + np.sum(info["dcc_b"]))
            w = theta ** np.arange(h)  # weight on R_{T+1} for step k = 1..h
            corr = (1.0 - w)[:, None, None] * rbar + w[:, None, None] * r1
        return mean, var, corr

    def predict_raw(
        self,
        fit: ModelFit,
        new_data: pd.DataFrame,
        type: str = "numeric",
        alpha: Optional[float] = 0.05,  # type: ignore[override]
    ) -> pd.DataFrame:
        if type not in _PRED_TYPES:
            raise ValueError(f"garch_multivariate_reg supports type in {_PRED_TYPES}, got {type!r}")
        n = len(new_data)
        if n < 1:
            raise ValueError("garch_multivariate_reg needs at least one row to forecast")
        info = fit.fit_data
        names = info["outcome_names"]
        N = len(names)
        date_col = info.get("date_col")
        if date_col == "__index__":
            future_dates = np.asarray(new_data.index)
        elif date_col and date_col in new_data.columns:
            future_dates = np.asarray(new_data[date_col])
        else:
            future_dates = None

        # Rows on or before the training end take the date-matched conditional values
        # (fitted mean, filtered variance, R_t / H_t; NaN for a non-training date, .step 0).
        # Rows after it are forecast at their own horizon (periods past the training
        # end), whatever their order in new_data, with gaps allowed.
        plan = (
            _plan_horizon(future_dates, info["dates"], model="garch_multivariate_reg")
            if future_dates is not None
            else None
        )
        if plan is None:  # no usable dates: row k is forecast step k (legacy)
            in_pos = np.full(n, -1, dtype=int)
            future = np.ones(n, dtype=bool)
            steps = np.arange(1, n + 1)
            H = n
        else:
            in_pos, future, steps, H = plan
        mean = np.full((n, N), np.nan)
        var = np.full((n, N), np.nan)
        corr = np.full((n, N, N), np.nan)
        ins = (~future) & (in_pos >= 0)
        mean[ins] = np.asarray(info["fitted"], dtype=float)[in_pos[ins]]
        var[ins] = np.asarray(info["cond_var"], dtype=float)[in_pos[ins]]
        corr[ins] = np.asarray(info["cond_corr"], dtype=float)[in_pos[ins]]
        if future.any():
            f_mean, f_var, f_corr = self._forecast(fit, H)
            k = steps[future] - 1
            mean[future], var[future], corr[future] = f_mean[k], f_var[k], f_corr[k]
        h = n

        if type in ("correlation", "covariance"):
            sd = np.sqrt(var)
            rows = []
            for k in range(h):
                for i in range(len(names)):
                    for j in range(i, len(names)):
                        if type == "correlation" and i == j:
                            continue
                        value = (
                            corr[k, i, j]
                            if type == "correlation"
                            else (corr[k, i, j] * sd[k, i] * sd[k, j])
                        )
                        row = {".step": int(steps[k]), "series_1": names[i], "series_2": names[j]}
                        if future_dates is not None:
                            row["date"] = future_dates[k]
                        row[f".pred_{type}"] = float(value)
                        rows.append(row)
            return pd.DataFrame(rows)

        frame: Dict[str, np.ndarray] = {}
        for i, name in enumerate(names):
            frame[f".pred_{name}"] = mean[:, i]
            frame[f".pred_{name}_variance"] = var[:, i]
            frame[f".pred_{name}_volatility"] = np.sqrt(var[:, i])
        if type == "conf_int":
            tail = 0.05 if alpha is None else float(alpha)
            if not 0 < tail < 1:
                raise ValueError(f"alpha must be in (0, 1), got {alpha}")
            for i, (name, res) in enumerate(zip(names, info["arch_results"])):
                dist = res.model.distribution
                dparams = res.params[dist.parameter_names()].to_numpy(dtype=float)
                qs = dist.ppf(np.array([tail / 2, 1 - tail / 2]), dparams if len(dparams) else None)
                sd = np.sqrt(var[:, i])
                frame[f".pred_{name}_lower"] = mean[:, i] + float(qs[0]) * sd
                frame[f".pred_{name}_upper"] = mean[:, i] + float(qs[1]) * sd
        result = pd.DataFrame(frame)
        if future_dates is not None:
            result.index = future_dates
        return result

    # --------------------------------------------------------------- outputs
    def extract_outputs(self, fit: ModelFit):
        info = fit.fit_data
        names = info["outcome_names"]
        Y = info["y_train"]
        fitted = info["fitted"]
        resid = info["residuals"]
        cond_var = info["cond_var"]
        dates = info["dates"]
        model_name = fit.model_name if fit.model_name else fit.spec.model_type
        group_name = fit.model_group_name if fit.model_group_name else ""

        frames = []
        metrics: Dict[str, float] = {}
        for i, name in enumerate(names):
            frame = pd.DataFrame(
                {
                    "outcome_variable": name,
                    "date": dates,
                    "actuals": Y[:, i],
                    "fitted": fitted[:, i],
                    "forecast": fitted[:, i],
                    "residuals": resid[:, i],
                    "fitted_variance": cond_var[:, i],
                    "fitted_volatility": np.sqrt(cond_var[:, i]),
                    "split": "train",
                }
            )
            frame["model"] = model_name
            frame["model_group_name"] = group_name
            frame["group"] = "global"
            frames.append(frame)
            for key, value in calculate_engine_metrics(Y[:, i], fitted[:, i], resid[:, i]).items():
                metrics[f"{name}_{key}"] = value
            metrics[f"{name}_log_likelihood"] = float(info["univariate_loglik"][i])
        outputs = pd.concat(frames, ignore_index=True)

        coefficients = pd.DataFrame(info["coef_rows"])
        coefficients["model"] = model_name
        coefficients["model_group_name"] = group_name
        coefficients["group"] = "global"

        ll, k, T = info["loglik"], info["n_params"], info["n_obs"]
        metrics.update(
            {
                "log_likelihood": ll,
                "correlation_log_likelihood": info["corr_loglik"],
                "aic": -2.0 * ll + 2.0 * k,
                "bic": -2.0 * ll + k * np.log(T),
                "n_params": float(k),
                "n_obs": float(T),
                "dcc_persistence": float(np.sum(info["dcc_a"]) + np.sum(info["dcc_b"])),
                "dcc_converged": float(info["dcc_converged"]),
            }
        )
        stats = self._build_stats_df(
            metrics, split="train", model_name=model_name, model_group_name=group_name
        )
        return outputs, coefficients, stats
