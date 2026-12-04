"""
Functional PCA for windowed/panel time series features.

Treats a set of ordered columns (e.g., lag_1 through lag_24) as a single
functional observation and extracts principal component scores that capture
the dominant patterns across the window.
"""

from dataclasses import dataclass, field, replace
from typing import Optional, Union, List, Callable, Any
import pandas as pd
import numpy as np


@dataclass
class StepFPCA:
    """Functional PCA for windowed/panel time series features.

    Treats a set of ordered columns (e.g., lag_1 through lag_24) as
    a single functional observation and extracts principal component
    scores that capture the dominant patterns across the window.

    This is useful for reducing dimensionality of lagged feature sets
    while respecting their temporal ordering and smoothness.

    Parameters
    ----------
    columns : list of str
        Ordered columns representing the functional observation
        (e.g., ['lag_1', 'lag_2', ..., 'lag_24']). Order matters!
    n_components : int, default=3
        Number of functional principal components to retain
    smooth : bool, default=True
        Whether to apply smoothing before FPCA (B-spline basis)
    n_basis : int, default=15
        Number of B-spline basis functions for smoothing (if smooth=True)
    prefix : str, default='FPCA'
        Prefix for output column names
    drop_original : bool, default=True
        Whether to drop original window columns
    skip : bool, default=False
        Skip this step during prep/bake
    id : str, optional
        Unique identifier for this step
    """

    columns: Union[List[str], Callable]
    n_components: int = 3
    smooth: bool = True
    n_basis: int = 15
    smooth_order: int = 3
    prefix: str = "FPCA"
    drop_original: bool = True
    skip: bool = False
    id: Optional[str] = None

    # Prepared state (stored after prep)
    _mean_function: Any = field(default=None, init=False, repr=False)
    _eigenfunctions: Any = field(default=None, init=False, repr=False)
    _basis_matrix: Any = field(default=None, init=False, repr=False)
    _resolved_columns: List[str] = field(default_factory=list, init=False, repr=False)
    _feature_names: List[str] = field(default_factory=list, init=False, repr=False)
    _n_components_actual: int = field(default=0, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        if self.n_components < 1:
            raise ValueError(f"n_components must be >= 1, got {self.n_components}")
        if self.n_basis < 4:
            raise ValueError(f"n_basis must be >= 4, got {self.n_basis}")

    def _resolve_columns(self, data: pd.DataFrame) -> List[str]:
        """Resolve column specification to a list of column names."""
        # Omitted columns (None) default to numeric predictors (outcome excluded);
        # the window columns are functional observations, so the outcome must
        # never be pulled in by the univariate fallback.
        from py_recipes.selectors import resolve_step_columns

        if self.columns is None or callable(self.columns):
            return resolve_step_columns(self.columns, data, allow_univariate_fallback=False)
        if isinstance(self.columns, str):
            return [self.columns]
        return list(self.columns)  # explicit names: missing ones are reported in prep()

    def _build_bspline_basis(self, n_points: int) -> np.ndarray:
        """
        Build a B-spline basis matrix for smoothing.

        Parameters
        ----------
        n_points : int
            Number of evaluation points (window length)

        Returns
        -------
        ndarray, shape (n_points, n_basis)
            B-spline basis matrix
        """
        from scipy.interpolate import BSpline

        k = self.smooth_order  # spline order (cubic by default)
        n_basis = min(self.n_basis, n_points)

        # Create n_basis basis functions over [0, 1]
        n_internal_knots = n_basis - k - 1
        if n_internal_knots < 0:
            # Not enough basis functions for this order; reduce order
            k = min(k, n_basis - 1)
            n_internal_knots = max(n_basis - k - 1, 0)

        # Knot sequence: k+1 repeated at boundaries + internal knots
        internal_knots = np.linspace(0, 1, n_internal_knots + 2)[1:-1]
        knots = np.concatenate([np.zeros(k + 1), internal_knots, np.ones(k + 1)])

        # Evaluation points
        t = np.linspace(0, 1, n_points)

        # Build basis matrix
        n_basis_actual = len(knots) - k - 1
        basis = np.zeros((n_points, n_basis_actual))
        for i in range(n_basis_actual):
            coeffs = np.zeros(n_basis_actual)
            coeffs[i] = 1.0
            spline = BSpline(knots, coeffs, k)
            basis[:, i] = spline(t)

        return basis

    def _smooth_data(self, X: np.ndarray, basis: np.ndarray) -> np.ndarray:
        """
        Smooth each row of X by projecting onto B-spline basis.

        Parameters
        ----------
        X : ndarray, shape (n, window_length)
            Raw functional observations
        basis : ndarray, shape (window_length, n_basis)
            B-spline basis matrix

        Returns
        -------
        ndarray, shape (n, window_length)
            Smoothed functional observations
        """
        # Project onto basis: X_smooth = basis @ (basis^T basis)^{-1} basis^T @ X^T
        # Equivalent to least-squares fit of each row onto basis
        try:
            BtB_inv = np.linalg.inv(basis.T @ basis)
        except np.linalg.LinAlgError:
            BtB_inv = np.linalg.pinv(basis.T @ basis)

        smoother = basis @ BtB_inv @ basis.T  # shape: (window_length, window_length)
        X_smooth = (smoother @ X.T).T  # shape: (n, window_length)
        return X_smooth

    def prep(self, data: pd.DataFrame, training: bool = True):
        """
        Prepare FPCA by computing mean function and eigenfunctions from training data.

        Parameters
        ----------
        data : DataFrame
            Training data containing window columns
        training : bool
            Whether this is training data

        Returns
        -------
        StepFPCA
            Modified step with eigenfunctions stored
        """
        if self.skip:
            return self
        if not training:
            # H-R1: prep(training=False) on an unprepared step is a contract
            # violation — bake would silently no-op and leave the functional
            # PCA projection missing from the pipeline.
            if not getattr(self, "_is_prepared", False):
                raise RuntimeError(
                    "prep(training=False) called on unprepared StepFPCA — "
                    "call prep(training=True) first."
                )
            return self

        resolved_cols = self._resolve_columns(data)

        if len(resolved_cols) < 2:
            raise ValueError(f"FPCA requires at least 2 columns, got {len(resolved_cols)}")

        # Check columns exist
        missing = [c for c in resolved_cols if c not in data.columns]
        if missing:
            raise ValueError(f"Columns missing from data: {missing}")

        # Extract window data matrix
        X = data[resolved_cols].values.astype(float)
        n, window_len = X.shape

        # Handle NaN rows by dropping them for fitting
        valid_mask = ~np.any(np.isnan(X), axis=1)
        X_valid = X[valid_mask]
        n_valid = X_valid.shape[0]

        if n_valid < 2:
            raise ValueError(f"Need at least 2 non-NaN rows for FPCA, got {n_valid}")

        # Optional smoothing
        if self.smooth and window_len >= 4:
            basis = self._build_bspline_basis(window_len)
            X_smooth = self._smooth_data(X_valid, basis)
        else:
            basis = None
            X_smooth = X_valid.copy()

        # Center: subtract mean function
        mean_function = np.mean(X_smooth, axis=0)
        X_centered = X_smooth - mean_function

        # SVD for FPCA
        n_comp = min(self.n_components, window_len, n_valid)
        U, S, Vt = np.linalg.svd(X_centered, full_matrices=False)

        # Eigenfunctions are rows of Vt (each is length window_len)
        eigenfunctions = Vt[:n_comp]  # shape: (n_comp, window_len)

        feature_names = [f"{self.prefix}_{i+1}" for i in range(n_comp)]

        # Create prepared instance
        prepared = replace(self)
        prepared._mean_function = mean_function
        prepared._eigenfunctions = eigenfunctions
        prepared._basis_matrix = basis
        prepared._resolved_columns = resolved_cols
        prepared._feature_names = feature_names
        prepared._n_components_actual = n_comp
        prepared._is_prepared = True

        return prepared

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply FPCA projection to new data.

        Parameters
        ----------
        data : DataFrame
            Data to transform

        Returns
        -------
        DataFrame
            Transformed data with FPCA score columns
        """
        if self.skip or not self._is_prepared:
            return data.copy()

        result = data.copy()

        # Check that required columns exist
        missing = [c for c in self._resolved_columns if c not in result.columns]
        if missing:
            raise ValueError(f"Columns missing from data: {missing}")

        X = result[self._resolved_columns].values.astype(float)

        # M-R6: warn if any rows contain NaN — the projection propagates NaN
        # silently and downstream estimators will choke. User should impute
        # upstream (e.g. via step_impute_mean) or filter NaN rows.
        nan_row_mask = np.any(np.isnan(X), axis=1)
        if np.any(nan_row_mask):
            import warnings as _warnings

            _warnings.warn(
                f"StepFPCA.bake(): {int(nan_row_mask.sum())} row(s) contain "
                f"NaN values; FPCA scores for those rows will be NaN. "
                f"Consider imputing or dropping NaN rows before this step.",
                RuntimeWarning,
                stacklevel=2,
            )

        # Optional smoothing using stored basis
        if self.smooth and self._basis_matrix is not None:
            X_smooth = self._smooth_data(X, self._basis_matrix)
        else:
            X_smooth = X.copy()

        # Center by stored mean function
        X_centered = X_smooth - self._mean_function

        # Project onto stored eigenfunctions
        scores = X_centered @ self._eigenfunctions.T  # shape: (n, n_comp)

        # Add score columns
        for i, name in enumerate(self._feature_names):
            result[name] = scores[:, i]

        # Drop original columns if requested
        if self.drop_original:
            result = result.drop(columns=self._resolved_columns)

        return result

    def get_mean_function(self) -> np.ndarray:
        """
        Get the estimated mean function.

        Returns
        -------
        ndarray
            Mean function values at each window position
        """
        if not self._is_prepared:
            raise ValueError("Step must be prepared before accessing mean function")
        return self._mean_function.copy()

    def get_eigenfunctions(self) -> np.ndarray:
        """
        Get the estimated eigenfunctions.

        Returns
        -------
        ndarray, shape (n_components, window_length)
            Eigenfunction values at each window position
        """
        if not self._is_prepared:
            raise ValueError("Step must be prepared before accessing eigenfunctions")
        return self._eigenfunctions.copy()
