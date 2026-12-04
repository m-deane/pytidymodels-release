"""
Augmented Inverse Propensity Weighting (AIPW) — doubly-robust ATE estimation.

The AIPW estimator combines an outcome-regression model (g-computation) with an
inverse-propensity-weighting correction. It is *doubly robust*: the ATE estimate
is consistent if **either** the propensity model **or** the outcome model is
correctly specified (not necessarily both).

For a binary treatment ``T`` and outcome ``Y`` with covariates ``X``, the
per-observation influence (score) function is

    psi_i = mu_1(x_i) - mu_0(x_i)
            + T_i      * (Y_i - mu_1(x_i)) / e(x_i)
            - (1 - T_i) * (Y_i - mu_0(x_i)) / (1 - e(x_i))

where ``e(x) = P(T = 1 | X = x)`` is the propensity score, and ``mu_t(x)`` is the
expected outcome under treatment arm ``t``. The ATE estimate is the sample mean
of ``psi`` and its variance is the empirical variance of ``psi`` divided by ``n``
(the standard influence-function / sandwich variance for the AIPW functional).

Cross-fitting (a.k.a. double machine learning sample splitting) is used by
default so the nuisance models are never evaluated on the rows they were trained
on, removing first-order overfitting bias.

References:
    Robins, Rotnitzky & Zhao (1994) JASA; Bang & Robins (2005) Biometrics;
    Chernozhukov et al. (2018) "Double/debiased machine learning" Econometrics J.
"""

from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class AIPWEstimate:
    """Result of an AIPW (doubly-robust) ATE estimation.

    Attributes:
        ate: Average Treatment Effect (scalar) — the mean of the influence scores.
        std_error: Influence-function (sandwich) standard error of the ATE.
        ate_ci: Normal-approximation confidence interval ``(lower, upper)``.
        z_stat: ATE / std_error.
        p_value: Two-sided p-value against the null ATE = 0.
        influence_values: Per-observation influence scores ``psi`` (length =
            number of *retained* observations after trimming).
        propensity_scores: Estimated propensity scores ``e(x)`` for the rows used
            in the final estimate (after trimming).
        treatment_used: Treatment indicator (0/1) for the same *retained* rows as
            ``propensity_scores`` / ``influence_values`` (i.e. ``T[keep]`` from the
            trimming mask applied inside :func:`aipw_ate`). Row-for-row aligned with
            those two arrays, so it is the correct source of truth for recovering
            per-observation treatment labels after trimming (e.g. for
            :func:`py_causal.diagnostics.overlap_plot`) — reconstructing it from the
            original ``data`` post hoc is unreliable because trimming can drop rows.
        n_trimmed: Number of observations dropped by extreme-propensity trimming.
        n_used: Number of observations retained in the final estimate.
        diagnostics: Dictionary of additional diagnostic information.
    """

    ate: float
    std_error: float
    ate_ci: Tuple[float, float]
    z_stat: float
    p_value: float
    influence_values: np.ndarray
    propensity_scores: np.ndarray
    treatment_used: np.ndarray
    n_trimmed: int
    n_used: int
    diagnostics: dict


def _default_outcome_model():
    """Default outcome regressor (GradientBoostingRegressor)."""
    from sklearn.ensemble import GradientBoostingRegressor

    return GradientBoostingRegressor(
        n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42
    )


def _is_parsnip_spec(model: Any) -> bool:
    """Heuristically detect a py_parsnip ModelSpec.

    A ModelSpec exposes ``model_type`` and ``engine`` attributes and a ``.fit``
    method that accepts a ``formula`` argument. sklearn regressors do not.
    """
    return hasattr(model, "model_type") and hasattr(model, "engine") and hasattr(model, "fit")


class _OutcomeRegressor:
    """Uniform fit/predict adapter over sklearn regressors and parsnip specs.

    Both nuisance arms (mu_0, mu_1) and the cross-fitting loop go through this
    adapter so the rest of the estimator does not care which backend is used.
    """

    def __init__(self, model: Optional[Any], covariates: List[str], outcome: str):
        self._covariates = covariates
        self._outcome = outcome
        if model is None:
            self._is_parsnip = False
            self._template = _default_outcome_model()
        elif _is_parsnip_spec(model):
            self._is_parsnip = True
            self._template = model
        else:
            self._is_parsnip = False
            self._template = model
        self._fitted = None

    def _clone(self):
        if self._is_parsnip:
            # ModelSpec is frozen/immutable and stateless until .fit() returns a
            # ModelFit, so the spec itself can be reused as the template.
            return self._template
        from sklearn.base import clone

        return clone(self._template)

    def fit(self, train: pd.DataFrame) -> "_OutcomeRegressor":
        """Fit the outcome model on a training subset (a single treatment arm)."""
        if self._is_parsnip:
            spec = self._clone()
            formula = f"{self._outcome} ~ " + " + ".join(self._covariates)
            self._fitted = spec.fit(train, formula)
        else:
            est = self._clone()
            X = train[self._covariates].to_numpy(dtype=float)
            y = train[self._outcome].to_numpy(dtype=float)
            est.fit(X, y)
            self._fitted = est
        return self

    def predict(self, new_data: pd.DataFrame) -> np.ndarray:
        """Predict the conditional outcome mean for ``new_data``."""
        if self._fitted is None:
            raise RuntimeError("_OutcomeRegressor has not been fitted.")
        if self._is_parsnip:
            preds = self._fitted.predict(new_data)
            if isinstance(preds, pd.DataFrame):
                if ".pred" in preds.columns:
                    return preds[".pred"].to_numpy(dtype=float)
                return preds.iloc[:, 0].to_numpy(dtype=float)
            return np.asarray(preds, dtype=float).ravel()
        X = new_data[self._covariates].to_numpy(dtype=float)
        return np.asarray(self._fitted.predict(X), dtype=float).ravel()


def _fit_propensity(
    train: pd.DataFrame,
    treatment: str,
    covariates: List[str],
    C: float,
    random_state: int,
):
    """Fit a logistic-regression propensity model on a training subset."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline

    X = train[covariates].to_numpy(dtype=float)
    t = train[treatment].to_numpy(dtype=int)
    # Scaling stabilises logistic regression on raw covariates.
    model = Pipeline(
        [
            ("scale", StandardScaler()),
            ("logit", LogisticRegression(max_iter=1000, C=C, random_state=random_state)),
        ]
    )
    model.fit(X, t)
    return model


def _propensity_predict(model, new_data: pd.DataFrame, covariates: List[str]) -> np.ndarray:
    """Return P(T = 1 | X) from a fitted propensity pipeline."""
    X = new_data[covariates].to_numpy(dtype=float)
    proba = model.predict_proba(X)
    # Guard against single-class folds: index of the positive class.
    classes = model.classes_ if hasattr(model, "classes_") else model[-1].classes_
    pos_idx = int(np.where(np.asarray(classes) == 1)[0][0]) if 1 in classes else 1
    return np.asarray(proba[:, pos_idx], dtype=float)


def aipw_ate(
    data: pd.DataFrame,
    outcome: str,
    treatment: str,
    covariates: List[str],
    outcome_model: Optional[Any] = None,
    propensity_C: float = 1.0,
    trim_lower: float = 0.01,
    trim_upper: float = 0.99,
    cross_fit: bool = True,
    n_folds: int = 5,
    alpha: float = 0.05,
    random_state: int = 42,
) -> AIPWEstimate:
    """Estimate the Average Treatment Effect with the doubly-robust AIPW estimator.

    The estimator fits two nuisance components:

    * a **propensity model** ``e(x) = P(T = 1 | X)`` (logistic regression by
      default, with standardised covariates), and
    * an **outcome model** ``mu_t(x) = E[Y | X, T = t]`` fit separately on the
      treated and control arms. The outcome model can be any sklearn-compatible
      regressor **or** any py_parsnip ``ModelSpec`` (e.g. ``linear_reg()``,
      ``boost_tree()``); pass it via ``outcome_model``.

    Observations whose estimated propensity falls outside
    ``[trim_lower, trim_upper]`` (default ``0.01`` / ``0.99``) are dropped to avoid
    the exploding inverse-propensity weights that destroy AIPW variance near the
    overlap boundary. The number trimmed is reported in the result.

    When ``cross_fit=True`` (the default) the nuisance models are estimated with
    K-fold sample splitting so each row's influence score uses out-of-fold
    nuisance predictions. The ATE is the mean of the per-observation influence
    scores and the standard error is the influence-function (sandwich) estimate
    ``sqrt(var(psi) / n)``.

    Args:
        data: DataFrame with outcome, treatment, and covariate columns.
        outcome: Name of the (continuous) outcome column.
        treatment: Name of the binary treatment column (must be 0/1).
        covariates: List of covariate column names.
        outcome_model: sklearn regressor or py_parsnip ModelSpec for ``mu_t``.
            If ``None``, uses a GradientBoostingRegressor.
        propensity_C: Inverse-regularisation strength for the logistic propensity.
        trim_lower: Lower propensity bound; rows with ``e(x) < trim_lower`` are dropped.
        trim_upper: Upper propensity bound; rows with ``e(x) > trim_upper`` are dropped.
        cross_fit: If True, use K-fold cross-fitting for the nuisance models.
        n_folds: Number of cross-fitting folds (ignored when ``cross_fit=False``).
        alpha: Significance level for the confidence interval (default 0.05 → 95% CI).
        random_state: Seed for fold assignment and the propensity model.

    Returns:
        AIPWEstimate with the ATE, influence-function standard error, CI, z-stat,
        p-value, per-observation influence scores, retained propensity scores, and
        trimming counts.

    Raises:
        ValueError: if the treatment column is not binary 0/1, if covariates are
            missing, or if trimming removes every observation.
    """
    if not 0.0 <= trim_lower < trim_upper <= 1.0:
        raise ValueError(
            f"Require 0 <= trim_lower < trim_upper <= 1; got "
            f"trim_lower={trim_lower}, trim_upper={trim_upper}."
        )
    missing = [c for c in covariates + [outcome, treatment] if c not in data.columns]
    if missing:
        raise ValueError(f"Columns not found in data: {missing}")

    work = data.reset_index(drop=True).copy()
    t_vals = work[treatment].to_numpy()
    unique_t = set(np.unique(t_vals).tolist())
    if not unique_t.issubset({0, 1}):
        raise ValueError(
            f"Treatment column '{treatment}' must be binary 0/1; found values {sorted(unique_t)}."
        )
    if unique_t != {0, 1}:
        raise ValueError(
            f"Treatment column '{treatment}' must contain both 0 and 1; found {sorted(unique_t)}."
        )

    n = len(work)
    T = work[treatment].to_numpy(dtype=int)
    Y = work[outcome].to_numpy(dtype=float)

    mu1 = np.full(n, np.nan)
    mu0 = np.full(n, np.nan)
    e_hat = np.full(n, np.nan)

    if cross_fit:
        from sklearn.model_selection import StratifiedKFold

        effective_folds = max(2, min(n_folds, int(T.sum()), int((1 - T).sum())))
        skf = StratifiedKFold(n_splits=effective_folds, shuffle=True, random_state=random_state)
        for train_idx, test_idx in skf.split(work, T):
            train = work.iloc[train_idx]
            test = work.iloc[test_idx]

            prop = _fit_propensity(train, treatment, covariates, propensity_C, random_state)
            e_hat[test_idx] = _propensity_predict(prop, test, covariates)

            train_t = train[train[treatment] == 1]
            train_c = train[train[treatment] == 0]
            reg1 = _OutcomeRegressor(outcome_model, covariates, outcome).fit(train_t)
            reg0 = _OutcomeRegressor(outcome_model, covariates, outcome).fit(train_c)
            mu1[test_idx] = reg1.predict(test)
            mu0[test_idx] = reg0.predict(test)
    else:
        prop = _fit_propensity(work, treatment, covariates, propensity_C, random_state)
        e_hat[:] = _propensity_predict(prop, work, covariates)

        train_t = work[work[treatment] == 1]
        train_c = work[work[treatment] == 0]
        reg1 = _OutcomeRegressor(outcome_model, covariates, outcome).fit(train_t)
        reg0 = _OutcomeRegressor(outcome_model, covariates, outcome).fit(train_c)
        mu1[:] = reg1.predict(work)
        mu0[:] = reg0.predict(work)

    # Extreme-propensity trimming: drop rows where weights would explode.
    keep = (e_hat >= trim_lower) & (e_hat <= trim_upper)
    n_trimmed = int((~keep).sum())
    n_used = int(keep.sum())
    if n_used == 0:
        raise ValueError(
            f"All {n} observations were trimmed at bounds "
            f"[{trim_lower}, {trim_upper}]; relax the trimming thresholds."
        )

    Tk = T[keep]
    Yk = Y[keep]
    mu1k = mu1[keep]
    mu0k = mu0[keep]
    ek = e_hat[keep]

    # AIPW influence (score) function.
    psi = (mu1k - mu0k) + Tk * (Yk - mu1k) / ek - (1 - Tk) * (Yk - mu0k) / (1 - ek)

    ate = float(np.mean(psi))
    # Influence-function / sandwich variance of the AIPW functional.
    var = float(np.var(psi, ddof=1)) / n_used if n_used > 1 else float("nan")
    std_error = float(np.sqrt(var)) if np.isfinite(var) else float("nan")

    if np.isfinite(std_error) and std_error > 0:
        from scipy.stats import norm

        z = ate / std_error
        z_crit = float(norm.ppf(1 - alpha / 2))
        ci = (ate - z_crit * std_error, ate + z_crit * std_error)
        p_value = float(2 * (1 - norm.cdf(abs(z))))
    else:
        z = float("nan")
        ci = (float("nan"), float("nan"))
        p_value = float("nan")

    diagnostics = {
        "n_obs": n,
        "n_used": n_used,
        "n_trimmed": n_trimmed,
        "n_treated_used": int(Tk.sum()),
        "n_control_used": int((1 - Tk).sum()),
        "propensity_min": float(np.nanmin(e_hat)),
        "propensity_max": float(np.nanmax(e_hat)),
        "cross_fit": bool(cross_fit),
        "trim_lower": float(trim_lower),
        "trim_upper": float(trim_upper),
        "outcome_model": (
            f"parsnip:{outcome_model.model_type}"
            if outcome_model is not None and _is_parsnip_spec(outcome_model)
            else (
                type(outcome_model).__name__
                if outcome_model is not None
                else "GradientBoostingRegressor"
            )
        ),
    }

    return AIPWEstimate(
        ate=ate,
        std_error=std_error,
        ate_ci=(float(ci[0]), float(ci[1])),
        z_stat=float(z),
        p_value=p_value,
        influence_values=psi,
        propensity_scores=ek,
        treatment_used=Tk,
        n_trimmed=n_trimmed,
        n_used=n_used,
        diagnostics=diagnostics,
    )
