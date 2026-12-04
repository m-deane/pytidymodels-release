"""
High-level functions for estimating treatment effects.

Provides estimate_ate() and estimate_cate() as convenient entry points
that dispatch to the appropriate meta-learner implementation.
"""

from typing import Optional, List, Any

import numpy as np
import pandas as pd

from py_causal.meta_learners import (
    CausalEstimate,
    TLearner,
    SLearner,
    XLearner,
    RLearner,
    _bootstrap_ate_ci,
)

_METHODS = {"t-learner", "s-learner", "x-learner", "r-learner", "causal_forest"}


def _get_learner(method: str, base_model: Optional[Any] = None):
    """Instantiate the requested meta-learner."""
    if method == "t-learner":
        return TLearner(base_model=base_model)
    elif method == "s-learner":
        return SLearner(base_model=base_model)
    elif method == "x-learner":
        return XLearner(base_model=base_model)
    elif method == "r-learner":
        return RLearner(base_model=base_model)
    elif method == "causal_forest":
        try:
            from econml.dml import CausalForestDML
        except ImportError:
            raise ImportError(
                "Method 'causal_forest' requires the econml package. "
                "Install it with: pip install econml"
            )
        # Wrap econml CausalForestDML in a compatible interface
        return _EconMLWrapper()
    else:
        raise ValueError(f"Unknown method '{method}'. Supported: {sorted(_METHODS)}")


class _EconMLWrapper:
    """Thin wrapper around econml CausalForestDML to match our learner API."""

    def __init__(self):
        from econml.dml import CausalForestDML
        from sklearn.ensemble import GradientBoostingRegressor

        self._model = CausalForestDML(
            model_y=GradientBoostingRegressor(n_estimators=100, max_depth=4, random_state=42),
            model_t=GradientBoostingRegressor(n_estimators=100, max_depth=4, random_state=42),
            n_estimators=200,
            random_state=42,
        )
        self._fitted = False

    def fit(self, data, outcome, treatment, covariates):
        Y = data[outcome].values
        T = data[treatment].values
        X = data[covariates].values
        self._model.fit(Y, T, X=X)
        self._fitted = True
        self._covariates = covariates
        return self

    def predict(self, new_data):
        if not self._fitted:
            raise RuntimeError("Model has not been fitted.")
        X = new_data[self._covariates].values
        return self._model.effect(X).ravel()


def estimate_ate(
    data: pd.DataFrame,
    outcome: str,
    treatment: str,
    covariates: List[str],
    method: str = "t-learner",
    base_model: Optional[Any] = None,
) -> CausalEstimate:
    """Estimate the Average Treatment Effect (ATE).

    Args:
        data: DataFrame with outcome, treatment, and covariate columns.
        outcome: Name of the outcome column.
        treatment: Name of the binary treatment column (0/1).
        covariates: List of covariate column names.
        method: Estimation method. One of "t-learner", "s-learner",
            "x-learner", "causal_forest".
        base_model: sklearn-compatible regressor for meta-learners.
            If None, uses GradientBoostingRegressor.

    Returns:
        CausalEstimate with ate, ate_ci, cate, method, and diagnostics.
    """
    if method not in _METHODS:
        raise ValueError(f"Unknown method '{method}'. Supported: {sorted(_METHODS)}")

    learner = _get_learner(method, base_model)
    learner.fit(data, outcome, treatment, covariates)
    cate = learner.predict(data)

    ate = float(np.mean(cate))
    ate_ci = _bootstrap_ate_ci(cate)

    n_treated = int((data[treatment] == 1).sum())
    n_control = int((data[treatment] == 0).sum())

    diagnostics = {
        "n_obs": len(data),
        "n_treated": n_treated,
        "n_control": n_control,
        "cate_std": float(np.std(cate)),
        "cate_min": float(np.min(cate)),
        "cate_max": float(np.max(cate)),
    }

    return CausalEstimate(
        ate=ate,
        ate_ci=ate_ci,
        cate=cate,
        method=method,
        diagnostics=diagnostics,
    )


def estimate_cate(
    data: pd.DataFrame,
    outcome: str,
    treatment: str,
    covariates: List[str],
    method: str = "t-learner",
    base_model: Optional[Any] = None,
) -> CausalEstimate:
    """Estimate the Conditional Average Treatment Effect (CATE) per observation.

    This is functionally identical to estimate_ate() but emphasizes that the
    primary output is the per-observation CATE array rather than the scalar ATE.

    Args:
        data: DataFrame with outcome, treatment, and covariate columns.
        outcome: Name of the outcome column.
        treatment: Name of the binary treatment column (0/1).
        covariates: List of covariate column names.
        method: Estimation method. One of "t-learner", "s-learner",
            "x-learner", "causal_forest".
        base_model: sklearn-compatible regressor for meta-learners.
            If None, uses GradientBoostingRegressor.

    Returns:
        CausalEstimate with ate, ate_ci, cate, method, and diagnostics.
    """
    return estimate_ate(data, outcome, treatment, covariates, method, base_model)
