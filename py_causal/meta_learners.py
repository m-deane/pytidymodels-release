"""
Meta-learners for heterogeneous treatment effect estimation.

Implements T-Learner, S-Learner, and X-Learner using arbitrary sklearn-compatible
base models. These are pure Python implementations that do not require econml.

References:
    Kunzel et al. (2019) "Metalearners for estimating heterogeneous treatment effects
    using machine learning" PNAS.
"""

from typing import Optional, Any

import numpy as np
import pandas as pd
from dataclasses import dataclass


@dataclass
class CausalEstimate:
    """Result of a causal effect estimation.

    Attributes:
        ate: Average Treatment Effect (scalar).
        ate_ci: ``1 - alpha`` (default 95%) confidence interval for the ATE as
            (lower, upper), from a bootstrap that refits the learner.
        cate: Conditional ATE per observation (array of length n).
        method: Name of the estimation method used.
        diagnostics: Dictionary of additional diagnostic information.
    """

    ate: float
    ate_ci: tuple
    cate: np.ndarray
    method: str
    diagnostics: dict


def _default_base_model():
    """Return a default base model (GradientBoostingRegressor)."""
    from sklearn.ensemble import GradientBoostingRegressor

    return GradientBoostingRegressor(
        n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42
    )


def _validate_binary_treatment(data: pd.DataFrame, treatment: str) -> None:
    """Raise if the treatment column is not binary 0/1 with both levels present.

    Meta-learners split (or otherwise index) rows on ``treatment == 1`` /
    ``treatment == 0``; any row whose value is neither silently contributes
    to no arm and gets excluded from training while still receiving a
    prediction, which fabricates a CATE for data the model never saw. Mirrors
    the check in ``py_causal/aipw.py``.
    """
    t_vals = data[treatment].to_numpy()
    unique_t = set(np.unique(t_vals).tolist())
    if not unique_t.issubset({0, 1}):
        raise ValueError(
            f"Treatment column '{treatment}' must be binary 0/1; found values {sorted(unique_t)}."
        )
    if unique_t != {0, 1}:
        raise ValueError(
            f"Treatment column '{treatment}' must contain both 0 and 1; found {sorted(unique_t)}."
        )


class TLearner:
    """T-Learner: fits separate models for treatment and control groups.

    The treatment effect is estimated as the difference in predictions:
        CATE(x) = mu_1(x) - mu_0(x)

    where mu_1 is the model trained on the treated group and mu_0 on the
    control group.

    Args:
        base_model: An sklearn-compatible regressor. If None, uses
            GradientBoostingRegressor with default hyperparameters.
    """

    def __init__(self, base_model: Optional[Any] = None):
        from sklearn.base import clone

        self._base = base_model if base_model is not None else _default_base_model()
        self._model_0 = clone(self._base)
        self._model_1 = clone(self._base)
        self._fitted = False

    def fit(
        self,
        data: pd.DataFrame,
        outcome: str,
        treatment: str,
        covariates: list,
    ) -> "TLearner":
        """Fit separate models for treatment and control groups.

        Args:
            data: DataFrame containing outcome, treatment, and covariates.
            outcome: Name of the outcome column.
            treatment: Name of the binary treatment column (0/1).
            covariates: List of covariate column names.

        Returns:
            self
        """
        _validate_binary_treatment(data, treatment)

        mask_1 = data[treatment] == 1
        mask_0 = data[treatment] == 0

        X_1 = data.loc[mask_1, covariates].values
        y_1 = data.loc[mask_1, outcome].values
        X_0 = data.loc[mask_0, covariates].values
        y_0 = data.loc[mask_0, outcome].values

        self._model_1.fit(X_1, y_1)
        self._model_0.fit(X_0, y_0)
        self._fitted = True
        self._covariates = covariates
        return self

    def predict(self, new_data: pd.DataFrame) -> np.ndarray:
        """Predict CATE for new observations.

        Args:
            new_data: DataFrame with covariate columns.

        Returns:
            Array of estimated CATE values.
        """
        if not self._fitted:
            raise RuntimeError("TLearner has not been fitted. Call .fit() first.")
        X = new_data[self._covariates].values
        return self._model_1.predict(X) - self._model_0.predict(X)


class SLearner:
    """S-Learner: fits a single model with treatment as an additional feature.

    The treatment effect is estimated by toggling the treatment indicator:
        CATE(x) = mu(x, T=1) - mu(x, T=0)

    Args:
        base_model: An sklearn-compatible regressor. If None, uses
            GradientBoostingRegressor with default hyperparameters.
    """

    def __init__(self, base_model: Optional[Any] = None):
        from sklearn.base import clone

        self._base = base_model if base_model is not None else _default_base_model()
        self._model = clone(self._base)
        self._fitted = False

    def fit(
        self,
        data: pd.DataFrame,
        outcome: str,
        treatment: str,
        covariates: list,
    ) -> "SLearner":
        """Fit a single model with treatment as a feature.

        Args:
            data: DataFrame containing outcome, treatment, and covariates.
            outcome: Name of the outcome column.
            treatment: Name of the binary treatment column (0/1).
            covariates: List of covariate column names.

        Returns:
            self
        """
        _validate_binary_treatment(data, treatment)

        features = covariates + [treatment]
        X = data[features].values
        y = data[outcome].values
        self._model.fit(X, y)
        self._fitted = True
        self._covariates = covariates
        self._treatment = treatment
        return self

    def predict(self, new_data: pd.DataFrame) -> np.ndarray:
        """Predict CATE for new observations.

        Args:
            new_data: DataFrame with covariate columns.

        Returns:
            Array of estimated CATE values.
        """
        if not self._fitted:
            raise RuntimeError("SLearner has not been fitted. Call .fit() first.")
        X_base = new_data[self._covariates].values
        n = X_base.shape[0]

        # Predict with T=1
        X_1 = np.column_stack([X_base, np.ones(n)])
        # Predict with T=0
        X_0 = np.column_stack([X_base, np.zeros(n)])

        return self._model.predict(X_1) - self._model.predict(X_0)


class XLearner:
    """X-Learner: cross-learner for heterogeneous treatment effects.

    Two-stage procedure:
    1. Fit outcome models mu_0, mu_1 on control and treated groups.
    2. Compute imputed treatment effects:
       - For treated: D_1 = Y_1 - mu_0(X_1)
       - For control: D_0 = mu_1(X_0) - Y_0
    3. Fit CATE models on these imputed effects.
    4. Combine with the weight function g(x) = e(x), as in Kunzel et al.
       (2019, PNAS, eq. 3): CATE(x) = g(x)*tau_0(x) + (1-g(x))*tau_1(x).
       tau_0 is fitted on the control units' imputed effects
       mu_1(X_0) - Y_0, which rely on mu_1, the model trained on the treated
       units. Where e(x) is high there are many treated units, so mu_1 (and
       with it tau_0) is the better estimate there and gets weight e(x);
       tau_1 relies on mu_0 and gets weight 1 - e(x). This is also the
       combination econml's XLearner uses.

       The weighting matters most when one arm is small. With a
       well-regularised base model (e.g. a random forest with a minimum leaf
       size) the paper's weighting gave a clearly lower CATE error in
       simulation; an unregularised booster that overfits the small arm can
       reverse that, so regularise the base model when the arms are
       unbalanced.

    Args:
        base_model: An sklearn-compatible regressor. If None, uses
            GradientBoostingRegressor with default hyperparameters.
    """

    def __init__(self, base_model: Optional[Any] = None):
        from sklearn.base import clone

        self._base = base_model if base_model is not None else _default_base_model()
        # Stage 1: outcome models
        self._mu_0 = clone(self._base)
        self._mu_1 = clone(self._base)
        # Stage 2: CATE models
        self._tau_0 = clone(self._base)
        self._tau_1 = clone(self._base)
        self._fitted = False

    def fit(
        self,
        data: pd.DataFrame,
        outcome: str,
        treatment: str,
        covariates: list,
    ) -> "XLearner":
        """Fit the X-Learner.

        Args:
            data: DataFrame containing outcome, treatment, and covariates.
            outcome: Name of the outcome column.
            treatment: Name of the binary treatment column (0/1).
            covariates: List of covariate column names.

        Returns:
            self
        """
        from sklearn.linear_model import LogisticRegression

        _validate_binary_treatment(data, treatment)

        mask_1 = data[treatment] == 1
        mask_0 = data[treatment] == 0

        X_1 = data.loc[mask_1, covariates].values
        y_1 = data.loc[mask_1, outcome].values
        X_0 = data.loc[mask_0, covariates].values
        y_0 = data.loc[mask_0, outcome].values

        # Stage 1: fit outcome models
        self._mu_0.fit(X_0, y_0)
        self._mu_1.fit(X_1, y_1)

        # Stage 2: imputed treatment effects
        d_1 = y_1 - self._mu_0.predict(X_1)  # treated imputed effects
        d_0 = self._mu_1.predict(X_0) - y_0  # control imputed effects

        self._tau_1.fit(X_1, d_1)
        self._tau_0.fit(X_0, d_0)

        # Propensity score model
        X_all = data[covariates].values
        t_all = data[treatment].values
        self._propensity = LogisticRegression(max_iter=1000, random_state=42)
        self._propensity.fit(X_all, t_all)

        self._fitted = True
        self._covariates = covariates
        return self

    def predict(self, new_data: pd.DataFrame) -> np.ndarray:
        """Predict CATE for new observations using propensity-weighted combination.

        Args:
            new_data: DataFrame with covariate columns.

        Returns:
            Array of estimated CATE values.
        """
        if not self._fitted:
            raise RuntimeError("XLearner has not been fitted. Call .fit() first.")
        X = new_data[self._covariates].values

        tau_1_pred = self._tau_1.predict(X)
        tau_0_pred = self._tau_0.predict(X)
        e = self._propensity.predict_proba(X)[:, 1]

        # Kunzel et al. (2019) eq. 3 with g(x) = e(x): tau_0 (built from
        # mu_1, the treated-arm outcome model) gets weight e(x), because it
        # is the better estimate where treated units are plentiful.
        return e * tau_0_pred + (1 - e) * tau_1_pred


class RLearner:
    """R-Learner: Robinson-style orthogonal learner for heterogeneous effects.

    Two-stage procedure (Nie & Wager 2021):
    1. Cross-fit nuisance models for the conditional mean outcome
       ``m(x) = E[Y|X]`` and the propensity ``e(x) = E[W|X]`` using
       out-of-fold predictions (orthogonalisation).
    2. Form residuals ``Y_res = Y - m(x)`` and ``W_res = W - e(x)`` and fit the
       CATE model ``tau(x)`` by minimising the R-loss
       ``sum_i (Y_res_i - tau(x_i) * W_res_i)^2`` — a weighted regression with
       pseudo-outcome ``Y_res / W_res`` and weights ``W_res^2``.

    The Neyman-orthogonal R-loss makes the CATE estimate first-order insensitive
    to errors in the nuisance models, which is the R-learner's defining property.

    Args:
        base_model: An sklearn-compatible regressor for the outcome and CATE
            stages. If None, uses GradientBoostingRegressor.
        n_folds: Number of cross-fitting folds for the nuisance estimates
            (default 2).
        propensity_clip: Propensity scores are clipped to
            ``[propensity_clip, 1 - propensity_clip]`` to avoid exploding
            residual weights (default 0.01).
    """

    def __init__(
        self,
        base_model: Optional[Any] = None,
        n_folds: int = 2,
        propensity_clip: float = 0.01,
    ):
        from sklearn.base import clone

        self._base = base_model if base_model is not None else _default_base_model()
        self._tau = clone(self._base)
        self._n_folds = max(2, int(n_folds))
        self._propensity_clip = float(propensity_clip)
        self._fitted = False

    def fit(
        self,
        data: pd.DataFrame,
        outcome: str,
        treatment: str,
        covariates: list,
    ) -> "RLearner":
        """Fit the R-Learner.

        Args:
            data: DataFrame containing outcome, treatment, and covariates.
            outcome: Name of the outcome column.
            treatment: Name of the binary treatment column (0/1).
            covariates: List of covariate column names.

        Returns:
            self
        """
        from sklearn.base import clone
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import KFold

        _validate_binary_treatment(data, treatment)

        X = data[covariates].values
        y = data[outcome].values.astype(float)
        w = data[treatment].values.astype(float)
        n = len(data)

        # Cross-fitted out-of-fold nuisance predictions (orthogonalisation).
        m_hat = np.empty(n)  # E[Y|X]
        e_hat = np.empty(n)  # E[W|X]
        kf = KFold(n_splits=self._n_folds, shuffle=True, random_state=42)
        for train_idx, oof_idx in kf.split(X):
            m_model = clone(self._base)
            m_model.fit(X[train_idx], y[train_idx])
            m_hat[oof_idx] = m_model.predict(X[oof_idx])

            e_model = LogisticRegression(max_iter=1000, random_state=42)
            # Guard against a fold with a single treatment class.
            if len(np.unique(w[train_idx])) < 2:
                e_hat[oof_idx] = w[train_idx].mean()
            else:
                e_model.fit(X[train_idx], w[train_idx])
                e_hat[oof_idx] = e_model.predict_proba(X[oof_idx])[:, 1]

        e_hat = np.clip(e_hat, self._propensity_clip, 1 - self._propensity_clip)

        # Residuals (Robinson transformation).
        y_res = y - m_hat
        w_res = w - e_hat

        # R-loss weighted regression: pseudo-outcome = y_res / w_res,
        # weights = w_res^2. Guard against w_res ~ 0 (overlap region).
        eps = 1e-8
        safe = np.abs(w_res) > eps
        pseudo = np.zeros(n)
        pseudo[safe] = y_res[safe] / w_res[safe]
        weights = w_res**2

        if not safe.any():
            raise RuntimeError(
                "R-Learner: treatment residuals are degenerate (propensity ~ "
                "treatment); cannot identify a treatment effect. Check overlap."
            )

        self._tau.fit(X, pseudo, sample_weight=weights)
        self._fitted = True
        self._covariates = covariates
        return self

    def predict(self, new_data: pd.DataFrame) -> np.ndarray:
        """Predict CATE for new observations.

        Args:
            new_data: DataFrame with covariate columns.

        Returns:
            Array of estimated CATE values.
        """
        if not self._fitted:
            raise RuntimeError("RLearner has not been fitted. Call .fit() first.")
        X = new_data[self._covariates].values
        return self._tau.predict(X)
