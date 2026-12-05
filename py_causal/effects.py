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


def _refit_bootstrap_ate(
    data: pd.DataFrame,
    outcome: str,
    treatment: str,
    covariates: List[str],
    method: str,
    base_model: Optional[Any],
    n_bootstrap: int,
    random_state: Optional[int],
    n_jobs: Optional[int],
) -> np.ndarray:
    """Bootstrap replicates of the ATE with the whole learner refitted.

    Each replicate draws ``n`` rows with replacement, fits a fresh learner of
    the same kind on them and averages its CATE over the same rows, so the
    spread includes the estimation variance of the outcome / propensity /
    CATE models. Resampling the fixed in-sample CATE vector (the previous
    approach) left that variance out and gave an interval that covered the
    true ATE about half the time.

    Draws that miss one treatment arm, or whose fit fails, are dropped.
    """
    from joblib import Parallel, delayed

    n = len(data)
    rng = np.random.default_rng(random_state)
    seeds = rng.integers(0, 2**32 - 1, size=n_bootstrap)
    t_values = data[treatment].to_numpy()

    def _one(seed: int) -> float:
        idx = np.random.default_rng(seed).integers(0, n, size=n)
        if len(np.unique(t_values[idx])) < 2:
            return np.nan
        boot = data.iloc[idx].reset_index(drop=True)
        try:
            learner = _get_learner(method, base_model)
            learner.fit(boot, outcome, treatment, covariates)
            return float(np.mean(learner.predict(boot)))
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            return np.nan

    if n_jobs is None or n_jobs == 1:
        reps = [_one(int(sd)) for sd in seeds]
    else:
        reps = Parallel(n_jobs=n_jobs)(delayed(_one)(int(sd)) for sd in seeds)
    reps = np.asarray(reps, dtype=float)
    return reps[np.isfinite(reps)]


def estimate_ate(
    data: pd.DataFrame,
    outcome: str,
    treatment: str,
    covariates: List[str],
    method: str = "t-learner",
    base_model: Optional[Any] = None,
    n_bootstrap: int = 200,
    alpha: float = 0.05,
    random_state: Optional[int] = 42,
    n_jobs: Optional[int] = 1,
) -> CausalEstimate:
    """Estimate the Average Treatment Effect (ATE).

    The ATE is the mean of the learner's in-sample CATE. Its ``1 - alpha``
    confidence interval comes from a bootstrap that refits the whole learner
    on each resample (``n_bootstrap`` refits, so the CI costs that many fits;
    raise ``n_jobs`` to run them in parallel, or pass ``n_bootstrap=0`` to skip
    the interval, which is then ``(nan, nan)``). The interval is
    ``ate -/+ z * se`` with ``se`` the standard deviation of the refitted
    replicates. It accounts for estimation variance, not for confounding the
    covariates leave out or for the bias a flexible learner carries on a small
    sample; ``aipw_ate`` is the doubly-robust alternative with an
    influence-function standard error.

    Args:
        data: DataFrame with outcome, treatment, and covariate columns.
        outcome: Name of the outcome column.
        treatment: Name of the binary treatment column (0/1).
        covariates: List of covariate column names.
        method: Estimation method. One of "t-learner", "s-learner",
            "x-learner", "causal_forest".
        base_model: sklearn-compatible regressor for meta-learners.
            If None, uses GradientBoostingRegressor.
        n_bootstrap: Number of refitted bootstrap replicates for the CI
            (default 200). 0 skips the interval.
        alpha: Two-sided level of the interval (default 0.05, a 95% CI).
        random_state: Seed for the bootstrap draws (default 42).
        n_jobs: Parallel workers for the bootstrap refits (default 1,
            sequential; -1 uses every core).

    Returns:
        CausalEstimate with ate, ate_ci, cate, method, and diagnostics
        (``ate_se``, ``ci_method``, ``n_bootstrap_used``).
    """
    if method not in _METHODS:
        raise ValueError(f"Unknown method '{method}'. Supported: {sorted(_METHODS)}")

    learner = _get_learner(method, base_model)
    learner.fit(data, outcome, treatment, covariates)
    cate = learner.predict(data)

    ate = float(np.mean(cate))
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1); got {alpha}.")
    n_bootstrap = int(n_bootstrap)
    if n_bootstrap < 0:
        raise ValueError(f"n_bootstrap must be >= 0; got {n_bootstrap}.")
    if n_bootstrap == 0:
        ate_ci = (float("nan"), float("nan"))
        ate_se = float("nan")
        n_used = 0
    else:
        from scipy.stats import norm

        reps = _refit_bootstrap_ate(
            data,
            outcome,
            treatment,
            covariates,
            method,
            base_model,
            n_bootstrap,
            random_state,
            n_jobs,
        )
        n_used = int(len(reps))
        if n_used < 2:
            raise RuntimeError(
                f"Bootstrap CI failed: only {n_used} of {n_bootstrap} refitted "
                "replicates succeeded. Check that both treatment arms are large "
                "enough to fit the learner, or pass n_bootstrap=0."
            )
        ate_se = float(np.std(reps, ddof=1))
        z = float(norm.ppf(1 - alpha / 2))
        ate_ci = (ate - z * ate_se, ate + z * ate_se)

    n_treated = int((data[treatment] == 1).sum())
    n_control = int((data[treatment] == 0).sum())

    diagnostics = {
        "n_obs": len(data),
        "n_treated": n_treated,
        "n_control": n_control,
        "cate_std": float(np.std(cate)),
        "cate_min": float(np.min(cate)),
        "cate_max": float(np.max(cate)),
        "ate_se": ate_se,
        "ci_method": "bootstrap_refit" if n_bootstrap > 0 else "none",
        "n_bootstrap_used": n_used,
        "alpha": float(alpha),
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
    n_bootstrap: int = 200,
    alpha: float = 0.05,
    random_state: Optional[int] = 42,
    n_jobs: Optional[int] = 1,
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
        n_bootstrap, alpha, random_state, n_jobs: As in :func:`estimate_ate`.

    Returns:
        CausalEstimate with ate, ate_ci, cate, method, and diagnostics.
    """
    return estimate_ate(
        data,
        outcome,
        treatment,
        covariates,
        method,
        base_model,
        n_bootstrap=n_bootstrap,
        alpha=alpha,
        random_state=random_state,
        n_jobs=n_jobs,
    )
