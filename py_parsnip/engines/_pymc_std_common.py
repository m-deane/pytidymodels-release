"""Shared base for the standard-path (mold/forge) PyMC engines ``pymc_gam`` and ``pymc_bart``.

Subclasses implement ``fit`` and ``_mu_draws(fit, X) -> (n_draws, n_rows)`` on the
outcome scale; ``fit_data`` must carry ``sigma_draws`` (outcome units, aligned with the
same draws), ``y_train``, ``fitted``, ``residuals``, ``coef_table`` and ``diagnostics``.

Prediction types: ``"numeric"`` (posterior mean), ``"conf_int"`` (credible interval of
the mean function), ``"pred_int"`` (posterior predictive interval, adds Gaussian noise).
``alpha`` (default 0.05) sets the two-sided tail.
"""

from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from py_parsnip.engine_registry import Engine
from py_parsnip.engines._pymc_ts_common import convergence_stats, resolve_alpha
from py_parsnip.model_spec import ModelFit


class PymcStandardEngineBase(Engine):
    """Posterior-draw prediction and three-DataFrame outputs for standard-path PyMC engines."""

    def _mu_draws(self, fit: ModelFit, X: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    def predict(
        self,
        fit: ModelFit,
        molded,
        type: str = "numeric",
        alpha: Optional[Union[float, List[float]]] = None,
    ) -> pd.DataFrame:
        if type not in ("numeric", "conf_int", "pred_int"):
            raise ValueError(
                f"{fit.spec.model_type} (pymc) supports type='numeric', 'conf_int' or "
                f"'pred_int', got '{type}'"
            )
        mu = self._mu_draws(fit, molded.predictors)
        out = pd.DataFrame({".pred": mu.mean(axis=0)})
        if type == "numeric":
            return out
        a = resolve_alpha(alpha)
        if type == "pred_int":
            rng = np.random.default_rng(fit.spec.args.get("random_seed", None) or 0)
            sig = np.asarray(fit.fit_data["sigma_draws"], dtype=float)[: mu.shape[0]]
            mu = mu + sig[:, None] * rng.standard_normal(mu.shape)
        out[".pred_lower"] = np.percentile(mu, 100 * a / 2, axis=0)
        out[".pred_upper"] = np.percentile(mu, 100 * (1 - a / 2), axis=0)
        return out

    def extract_outputs(self, fit: ModelFit):
        fd = fit.fit_data
        name = fit.model_name if fit.model_name else fit.spec.model_type
        gname = fit.model_group_name if fit.model_group_name else ""
        y = np.asarray(fd["y_train"], dtype=float).ravel()
        fitted = np.asarray(fd["fitted"], dtype=float)
        frames = [
            pd.DataFrame(
                {
                    "actuals": y,
                    "fitted": fitted,
                    "forecast": fitted,
                    "residuals": y - fitted,
                    "split": "train",
                }
            )
        ]
        stats: List[Dict[str, Any]] = [
            {"metric": m, "value": v, "split": "train"}
            for m, v in self._calculate_metrics(y, fitted).items()
        ]
        ev = fit.evaluation_data
        if "test_predictions" in ev:
            actual = ev["test_data"][ev["outcome_col"]].to_numpy(dtype=float)
            pred = ev["test_predictions"][".pred"].to_numpy(dtype=float)
            frames.append(
                pd.DataFrame(
                    {
                        "actuals": actual,
                        "fitted": pred,
                        "forecast": pred,
                        "residuals": actual - pred,
                        "split": "test",
                    }
                )
            )
            stats += [
                {"metric": m, "value": v, "split": "test"}
                for m, v in self._calculate_metrics(actual, pred).items()
            ]
        outputs = pd.concat(frames, ignore_index=True)
        coefficients = fd["coef_table"].copy()
        stats += convergence_stats(fd["diagnostics"], fd.get("stat_vars", []))
        stats += [
            {"metric": "n_obs_train", "value": len(y), "split": "train"},
            {"metric": "model_type", "value": fit.spec.model_type, "split": ""},
        ]
        stats_df = pd.DataFrame(stats)
        for df in (outputs, coefficients, stats_df):
            df["model"] = name
            df["model_group_name"] = gname
            df["group"] = "global"
        return outputs, coefficients, stats_df


def outcome_array(molded) -> np.ndarray:
    y = molded.outcomes
    if isinstance(y, pd.DataFrame):
        if y.shape[1] != 1:
            raise ValueError("pymc engines support a single numeric outcome")
        y = y.iloc[:, 0]
    return np.asarray(y, dtype=float).ravel()


def predictor_frame(molded) -> pd.DataFrame:
    """Predictors without the constant ``Intercept`` column (the engines add their own)."""
    X = molded.predictors
    return X.drop(columns=[c for c in X.columns if c == "Intercept"]).astype(float)
