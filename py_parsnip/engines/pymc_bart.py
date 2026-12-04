"""PyMC engine for ``mars``: Bayesian Additive Regression Trees (BART) via ``pymc-bart``.

R ``bayesmodels`` offers a Bayesian MARS (``bayes_mars``/BASS-style reversible-jump over
hinge functions). A faithful reversible-jump MARS sampler is not available in the PyMC
stack, so - as the gap ledger allows - this engine provides the Bayesian nonparametric
regression counterpart, BART (Chipman, George & McCulloch 2010), registered as
``mars(engine="pymc")``:

    y = sum_{k=1..m} g_k(x; T_k, M_k) + eps,   eps ~ Normal(0, sigma)

``num_terms`` maps to the number of trees ``m`` (default 50); ``prod_degree`` and
``prune_method`` have no BART analogue and are ignored with a ``UserWarning``. Trees
are sampled by PGBART, ``sigma`` by NUTS. Predictions use ``pm.set_data`` +
``sample_posterior_predictive`` over the posterior trees, so ``conf_int`` is a credible
interval of the mean function and ``pred_int`` adds observation noise. The coefficient
table reports each predictor's posterior variable-inclusion proportion as ``estimate``.

Requires the ``bayes`` extra including ``pymc-bart``.
"""

from typing import Any, Dict, List
import warnings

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


def _import_pmb():
    try:
        import pymc_bart as pmb
    except ImportError as e:
        raise ImportError(
            "mars(engine='pymc') is BART and needs pymc-bart. Install the Bayesian extra: "
            'pip install -e ".[bayes]"'
        ) from e
    return pmb


@register_engine("mars", "pymc")
class PymcBartEngine(PymcStandardEngineBase):
    """BART regression via pymc-bart (Bayesian counterpart of MARS)."""

    def fit(self, spec: ModelSpec, molded, original_training_data=None) -> Dict[str, Any]:
        pm, _ = import_pymc()
        pmb = _import_pmb()
        a = spec.args
        ignored = [k for k in ("prod_degree", "prune_method") if a.get(k) is not None]
        if ignored:
            warnings.warn(
                f"mars(engine='pymc') is BART; {ignored} have no BART analogue and are ignored.",
                UserWarning,
            )
        m = int(a.get("num_terms") or a.get("m") or 50)
        y = outcome_array(molded)
        X = predictor_frame(molded)
        if X.shape[1] == 0:
            raise ValueError("mars (pymc) needs at least one predictor")
        y_loc, y_sd = float(np.mean(y)), float(np.std(y)) or 1.0
        z = (y - y_loc) / y_sd
        Xv = X.to_numpy(dtype=float)

        with pm.Model() as model:
            X_data = pm.Data("X", Xv)
            mu = pmb.BART("mu", X_data, z, m=m)
            sigma = pm.HalfNormal("sigma", 1.0)
            pm.Normal("y_obs", mu=mu, sigma=sigma, observed=z, shape=mu.shape)

        trace = sample_model(model, a)
        diag = diagnostics(trace)
        level = float(a.get("level", 0.95))
        sig = flat_draws(trace, "sigma") * y_sd
        fitted = flat_draws(trace, "mu").mean(axis=0) * y_sd + y_loc

        rows: List[Dict[str, Any]] = []
        try:
            vi, labels = pmb.get_variable_inclusion(trace, Xv, labels=X.columns)
            for lab, v in zip(labels, np.asarray(vi, dtype=float)):
                rows.append({"term": str(lab), "estimate": float(v)})
        except Exception:  # pragma: no cover - API drift across pymc-bart versions
            pass
        rows.append(coef_row("sigma", sig, diag, "sigma", level))
        return {
            "model": model,
            "posterior_samples": trace,
            "diagnostics": diag,
            "stat_vars": ["sigma"],
            "coef_table": coef_table(rows),
            "feature_names": list(X.columns),
            "y_loc": y_loc,
            "y_sd": y_sd,
            "n_trees": m,
            "sigma_draws": sig,
            "y_train": y,
            "fitted": fitted,
            "residuals": y - fitted,
            "n_obs": len(y),
            "n_features": X.shape[1],
            "original_training_data": original_training_data,
        }

    def _mu_draws(self, fit: ModelFit, X: pd.DataFrame) -> np.ndarray:
        pm, _ = import_pymc()
        _import_pmb()
        fd = fit.fit_data
        X = X.drop(columns=[c for c in X.columns if c == "Intercept"])
        missing = [c for c in fd["feature_names"] if c not in X.columns]
        if missing:
            raise ValueError(f"mars (pymc): new data is missing predictors {missing}")
        Xv = X[fd["feature_names"]].to_numpy(dtype=float)
        with fd["model"]:
            pm.set_data({"X": Xv})
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pp = pm.sample_posterior_predictive(
                    fd["posterior_samples"],
                    var_names=["mu"],
                    random_seed=fit.spec.args.get("random_seed", None),
                    progressbar=False,
                    extend_inferencedata=False,
                )
        arr = np.asarray(pp.posterior_predictive["mu"].values)
        return np.asarray(arr.reshape(-1, arr.shape[-1]) * fd["y_sd"] + fd["y_loc"])
