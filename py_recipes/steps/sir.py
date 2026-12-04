"""
Sliced Inverse Regression (SIR) for supervised dimension reduction.

Implements Li (1991) Sliced Inverse Regression for dimension reduction
that retains outcome-relevant variation, unlike PCA which is unsupervised.
"""

from dataclasses import dataclass, field, replace
from typing import Optional, Union, List, Callable, Any
import pandas as pd
import numpy as np


@dataclass
class StepSIR:
    """Sliced Inverse Regression for supervised dimension reduction.

    Projects predictors onto a low-dimensional central subspace that retains
    all information relevant to predicting the outcome. Unlike PCA, this uses
    the outcome to guide the projection, preserving predictive variation
    that PCA might discard.

    Parameters
    ----------
    outcome : str
        Name of the outcome variable (supervised step)
    columns : list of str or selector, optional
        Columns to project. Default: all numeric predictors except outcome.
    n_directions : int, default=2
        Number of central subspace directions to retain
    n_slices : int, default=10
        Number of slices for the inverse regression estimation.
        More slices = finer approximation but requires more data.
    standardize : bool, default=True
        Whether to standardize predictors before computing directions
    prefix : str, default='SIR'
        Prefix for output column names (SIR_1, SIR_2, ...)
    drop_original : bool, default=True
        Whether to drop original predictor columns
    skip : bool, default=False
        Skip this step during prep/bake
    id : str, optional
        Unique identifier for this step
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    columns: Union[None, str, List[str], Callable] = None
    n_directions: int = 2
    n_slices: int = 10
    standardize: bool = True
    prefix: str = "SIR"
    drop_original: bool = True
    skip: bool = False
    id: Optional[str] = None

    # Prepared state (stored after prep)
    _projection_matrix: Any = field(default=None, init=False, repr=False)
    _mean: Any = field(default=None, init=False, repr=False)
    _std: Any = field(default=None, init=False, repr=False)
    _original_columns: List[str] = field(default_factory=list, init=False, repr=False)
    _feature_names: List[str] = field(default_factory=list, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        if self.n_directions < 1:
            raise ValueError(f"n_directions must be >= 1, got {self.n_directions}")
        if self.n_slices < 2:
            raise ValueError(f"n_slices must be >= 2, got {self.n_slices}")

    def prep(self, data: pd.DataFrame, training: bool = True):
        """
        Prepare SIR by computing central subspace directions from training data.

        Parameters
        ----------
        data : DataFrame
            Training data containing predictors and outcome
        training : bool
            Whether this is training data

        Returns
        -------
        StepSIR
            Modified step with projection matrix stored
        """
        if self.skip:
            return self
        if not training:
            # H-R1: prep(training=False) is only safe on an already-prepared step;
            # otherwise bake() would silently no-op and leave the dimensionality
            # reduction missing from the pipeline.
            if not getattr(self, "_is_prepared", False):
                raise RuntimeError(
                    "prep(training=False) called on unprepared StepSIR — "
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
            raise ValueError("No numeric predictor columns found for SIR transformation")

        # Get clean data (remove rows with NaN in predictors or outcome)
        subset = data[candidate_cols + [self.outcome]].dropna()
        X = subset[candidate_cols].values.astype(float)
        y = subset[self.outcome].values.astype(float)
        n, p = X.shape

        # Clamp n_directions to at most p
        n_dirs = min(self.n_directions, p)

        # Standardize if requested
        if self.standardize:
            col_mean = np.mean(X, axis=0)
            col_std = np.std(X, axis=0, ddof=0)
            # Avoid division by zero for constant columns
            col_std[col_std == 0] = 1.0
            X_std = (X - col_mean) / col_std
        else:
            col_mean = np.zeros(p)
            col_std = np.ones(p)
            X_std = X.copy()

        # Compute covariance of standardized X
        Sigma = np.cov(X_std, rowvar=False)
        if Sigma.ndim == 0:
            # Single predictor case
            Sigma = np.array([[Sigma]])

        # Sort by outcome and slice
        order = np.argsort(y)
        X_sorted = X_std[order]

        n_slices_actual = min(self.n_slices, n)
        slice_size = n // n_slices_actual
        remainder = n % n_slices_actual

        # Compute within-slice means and the weighted covariance of slice means
        overall_mean = np.mean(X_std, axis=0)
        Gamma = np.zeros((p, p))

        idx = 0
        for h in range(n_slices_actual):
            # Distribute remainder across first slices
            sz = slice_size + (1 if h < remainder else 0)
            if sz == 0:
                continue
            slice_data = X_sorted[idx : idx + sz]
            idx += sz

            slice_mean = np.mean(slice_data, axis=0)
            diff = (slice_mean - overall_mean).reshape(-1, 1)
            proportion = sz / n
            Gamma += proportion * (diff @ diff.T)

        # Solve generalized eigenvalue problem: Gamma v = lambda Sigma v
        # Equivalent to Sigma^{-1} Gamma v = lambda v
        try:
            from scipy.linalg import eigh

            eigenvalues, eigenvectors = eigh(Gamma, Sigma)
        except np.linalg.LinAlgError:
            # If Sigma is singular, use pseudo-inverse approach
            Sigma_pinv = np.linalg.pinv(Sigma)
            M = Sigma_pinv @ Gamma
            eigenvalues, eigenvectors = np.linalg.eigh(M)

        # Sort by descending eigenvalue
        sort_idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[sort_idx]
        eigenvectors = eigenvectors[:, sort_idx]

        # Take top n_dirs directions
        projection = eigenvectors[:, :n_dirs]

        feature_names = [f"{self.prefix}_{i+1}" for i in range(n_dirs)]

        # Create prepared instance
        prepared = replace(self)
        prepared._projection_matrix = projection
        prepared._mean = col_mean
        prepared._std = col_std
        prepared._original_columns = candidate_cols
        prepared._feature_names = feature_names
        prepared._is_prepared = True

        return prepared

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply SIR projection to new data.

        Parameters
        ----------
        data : DataFrame
            Data to transform

        Returns
        -------
        DataFrame
            Transformed data with SIR component columns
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

        # Project onto SIR directions
        projected = X_std @ self._projection_matrix

        # Add projected columns
        for i, name in enumerate(self._feature_names):
            result[name] = projected[:, i]

        # Drop original columns if requested
        if self.drop_original:
            result = result.drop(columns=self._original_columns)

        return result
