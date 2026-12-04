"""
Scaled PCA — supervised dimension reduction via predictive scaling.

Each predictor is rescaled by its regression coefficient (slope) before
computing PCA, giving higher weight to predictors with stronger linear
relationships to the target.

Reference: Bair et al. (2006). Prediction by Supervised Principal Components.
"""

from dataclasses import dataclass, field, replace
from typing import Optional, Union, List, Callable, Literal, Any
import pandas as pd
import numpy as np


@dataclass
class StepScaledPCA:
    """Scaled PCA — supervised dimension reduction via predictive scaling.

    Before computing PCA, each predictor is rescaled by its regression
    coefficient (slope) from a simple regression on the outcome. This gives
    higher weight to predictors with stronger linear relationships to the
    target, improving forecast accuracy over standard PCA.

    Parameters
    ----------
    outcome : str
        Name of the outcome variable (supervised step)
    columns : list of str or selector, optional
        Columns to transform. Default: all numeric predictors except outcome.
    n_components : int, default=5
        Number of principal components to retain
    scale_method : str, default='ols'
        How to compute scaling weights:
        'ols' -- OLS regression slope
        'ridge' -- Ridge regression slope (alpha=1.0)
        'correlation' -- Pearson correlation coefficient
        'abs_correlation' -- absolute Pearson correlation
    standardize : bool, default=True
        Whether to standardize before scaling and PCA
    prefix : str, default='SPCA'
        Prefix for output column names
    drop_original : bool, default=True
        Whether to drop original columns
    skip : bool, default=False
        Skip this step during prep/bake
    id : str, optional
        Unique identifier for this step
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    columns: Union[None, str, List[str], Callable] = None
    n_components: int = 5
    scale_method: Literal["ols", "ridge", "correlation", "abs_correlation"] = "ols"
    standardize: bool = True
    prefix: str = "SPCA"
    drop_original: bool = True
    skip: bool = False
    id: Optional[str] = None

    # Prepared state (stored after prep)
    _weights: Any = field(default=None, init=False, repr=False)
    _pca_components: Any = field(default=None, init=False, repr=False)
    _pca_mean: Any = field(default=None, init=False, repr=False)
    _explained_variance_ratio: Any = field(default=None, init=False, repr=False)
    _mean: Any = field(default=None, init=False, repr=False)
    _std: Any = field(default=None, init=False, repr=False)
    _original_columns: List[str] = field(default_factory=list, init=False, repr=False)
    _feature_names: List[str] = field(default_factory=list, init=False, repr=False)
    _n_components_actual: int = field(default=0, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        if self.n_components < 1:
            raise ValueError(f"n_components must be >= 1, got {self.n_components}")
        if self.scale_method not in ("ols", "ridge", "correlation", "abs_correlation"):
            raise ValueError(
                f"scale_method must be 'ols', 'ridge', 'correlation', or 'abs_correlation', "
                f"got '{self.scale_method}'"
            )

    def prep(self, data: pd.DataFrame, training: bool = True):
        """
        Prepare Scaled PCA by computing scaling weights and PCA from training data.

        Parameters
        ----------
        data : DataFrame
            Training data containing predictors and outcome
        training : bool
            Whether this is training data

        Returns
        -------
        StepScaledPCA
            Modified step with projection parameters stored
        """
        if self.skip:
            return self
        if not training:
            # H-R1: see StepSIR comment — prep(training=False) on an unprepared
            # step is a contract violation, not a silent no-op.
            if not getattr(self, "_is_prepared", False):
                raise RuntimeError(
                    "prep(training=False) called on unprepared StepScaledPCA — "
                    "call prep(training=True) first."
                )
            return self

        if self.outcome not in data.columns:
            raise ValueError(f"Outcome '{self.outcome}' not found in data columns")

        from py_recipes.selectors import resolve_selector

        # Resolve columns
        if self.columns is None:
            candidate_cols = [
                c
                for c in data.columns
                if c != self.outcome and pd.api.types.is_numeric_dtype(data[c])
            ]
        else:
            candidate_cols = resolve_selector(self.columns, data)
            candidate_cols = [
                c
                for c in candidate_cols
                if c != self.outcome and pd.api.types.is_numeric_dtype(data[c])
            ]

        if len(candidate_cols) == 0:
            raise ValueError("No numeric predictor columns found for Scaled PCA transformation")

        # Get clean data
        subset = data[candidate_cols + [self.outcome]].dropna()
        X = subset[candidate_cols].values.astype(float)
        y = subset[self.outcome].values.astype(float)
        n, p = X.shape

        # Standardize if requested
        if self.standardize:
            col_mean = np.mean(X, axis=0)
            col_std = np.std(X, axis=0, ddof=0)
            col_std[col_std == 0] = 1.0
            X_std = (X - col_mean) / col_std
        else:
            col_mean = np.zeros(p)
            col_std = np.ones(p)
            X_std = X.copy()

        # Compute scaling weights
        weights = self._compute_weights(X_std, y)

        # Scale each predictor by its weight
        X_scaled = X_std * weights

        # M-R4: zero-variance columns get weight 0 above. Keep weights[j]=0
        # as a safety net, but drop those columns from the SVD input so they
        # don't waste a component (full-zero columns contribute zero singular
        # value but still consume a rank slot in the decomposition output).
        active_mask = np.array([w != 0.0 for w in weights], dtype=bool)
        if np.all(~active_mask):
            # All weights are zero — nothing to decompose. Keep behaviour of
            # zeroed components below by letting original SVD run.
            active_mask = np.ones(p, dtype=bool)

        # Compute PCA on scaled data
        n_comp = min(self.n_components, p, n)
        pca_mean = np.mean(X_scaled, axis=0)
        X_centered = X_scaled - pca_mean

        # SVD on the active columns only
        X_active = X_centered[:, active_mask]
        U, S, Vt_active = np.linalg.svd(X_active, full_matrices=False)
        # Cap n_comp to the rank we actually obtained
        n_comp = min(n_comp, Vt_active.shape[0])
        # Re-embed the active-column components back into the full p-width
        # matrix so downstream projection X_centered @ components.T still
        # sees all p columns (inactive columns contribute zero).
        components = np.zeros((n_comp, p))
        components[:, active_mask] = Vt_active[:n_comp]

        # Explained variance ratio
        total_var = np.sum(S**2) / (n - 1)
        if total_var > 0:
            explained_var_ratio = (S[:n_comp] ** 2 / (n - 1)) / total_var
        else:
            explained_var_ratio = np.zeros(n_comp)

        feature_names = [f"{self.prefix}_{i+1}" for i in range(n_comp)]

        # Create prepared instance
        prepared = replace(self)
        prepared._weights = weights
        prepared._pca_components = components
        prepared._pca_mean = pca_mean
        prepared._explained_variance_ratio = explained_var_ratio
        prepared._mean = col_mean
        prepared._std = col_std
        prepared._original_columns = candidate_cols
        prepared._feature_names = feature_names
        prepared._n_components_actual = n_comp
        prepared._is_prepared = True

        return prepared

    def _compute_weights(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Compute scaling weights for each predictor.

        Parameters
        ----------
        X : ndarray, shape (n, p)
            Standardized predictors
        y : ndarray, shape (n,)
            Outcome

        Returns
        -------
        ndarray, shape (p,)
            Scaling weight for each predictor
        """
        n, p = X.shape

        if self.scale_method == "ols":
            # OLS slope for each predictor regressed on outcome
            weights = np.zeros(p)
            for j in range(p):
                x_j = X[:, j]
                var_x = np.var(x_j, ddof=0)
                if var_x > 0:
                    weights[j] = np.cov(x_j, y, ddof=0)[0, 1] / var_x
                else:
                    weights[j] = 0.0
            return weights

        elif self.scale_method == "ridge":
            # Ridge regression slopes
            alpha = 1.0
            XtX = X.T @ X
            Xty = X.T @ y
            try:
                weights = np.linalg.solve(XtX + alpha * np.eye(p), Xty)
            except np.linalg.LinAlgError:
                weights = np.linalg.lstsq(XtX + alpha * np.eye(p), Xty, rcond=None)[0]
            return weights

        elif self.scale_method == "correlation":
            # Pearson correlation
            weights = np.zeros(p)
            y_std = np.std(y, ddof=0)
            if y_std == 0:
                return weights
            for j in range(p):
                x_std = np.std(X[:, j], ddof=0)
                if x_std > 0:
                    weights[j] = np.corrcoef(X[:, j], y)[0, 1]
                else:
                    weights[j] = 0.0
            return weights

        elif self.scale_method == "abs_correlation":
            # Absolute Pearson correlation
            weights = np.zeros(p)
            y_std = np.std(y, ddof=0)
            if y_std == 0:
                return weights
            for j in range(p):
                x_std = np.std(X[:, j], ddof=0)
                if x_std > 0:
                    weights[j] = abs(np.corrcoef(X[:, j], y)[0, 1])
                else:
                    weights[j] = 0.0
            return weights

        else:
            raise ValueError(f"Unknown scale_method: {self.scale_method}")

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply Scaled PCA projection to new data.

        Parameters
        ----------
        data : DataFrame
            Data to transform

        Returns
        -------
        DataFrame
            Transformed data with Scaled PCA component columns
        """
        if self.skip or not self._is_prepared:
            return data.copy()

        result = data.copy()

        # Check that required columns exist
        missing = [c for c in self._original_columns if c not in result.columns]
        if missing:
            raise ValueError(f"Columns missing from data: {missing}")

        X = result[self._original_columns].values.astype(float)

        # Standardize using stored parameters
        X_std = (X - self._mean) / self._std

        # Scale by stored weights
        X_scaled = X_std * self._weights

        # Center by stored PCA mean
        X_centered = X_scaled - self._pca_mean

        # Project onto stored PCA components
        projected = X_centered @ self._pca_components.T

        # Add projected columns
        for i, name in enumerate(self._feature_names):
            result[name] = projected[:, i]

        # Drop original columns if requested
        if self.drop_original:
            result = result.drop(columns=self._original_columns)

        return result

    def get_weights(self) -> dict:
        """
        Get the scaling weights used for each predictor.

        Returns
        -------
        dict
            Mapping from column name to weight value
        """
        if not self._is_prepared:
            raise ValueError("Step must be prepared before accessing weights")
        return dict(zip(self._original_columns, self._weights))

    def get_explained_variance_ratio(self) -> np.ndarray:
        """
        Get the explained variance ratio for each component.

        Returns
        -------
        ndarray
            Explained variance ratio
        """
        if not self._is_prepared:
            raise ValueError("Step must be prepared before accessing explained variance ratio")
        return self._explained_variance_ratio
