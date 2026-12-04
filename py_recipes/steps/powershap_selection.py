"""
PowerSHAP-based feature selection.

Uses bootstrap SHAP values to identify features that are statistically
significantly more important than random noise features, providing a
principled hypothesis-testing approach to feature selection.
"""

from dataclasses import dataclass, field, replace
from typing import Optional, Union, List, Callable, Any
import pandas as pd
import numpy as np

try:
    from powershap import PowerShap

    POWERSHAP_AVAILABLE = True
except (ImportError, AttributeError, Exception):
    POWERSHAP_AVAILABLE = False


@dataclass
class StepSelectPowershap:
    """
    PowerSHAP feature selection using bootstrap SHAP value hypothesis testing.

    Identifies features whose SHAP values are statistically significantly
    greater than random noise by comparing them against a random feature
    baseline over multiple bootstrap iterations.

    Parameters
    ----------
    outcome : str
        Name of the outcome column (supervised step).
    columns : list of str, str, or selector, optional
        Candidate columns. Default: all numeric predictors.
    model : sklearn-compatible estimator, optional
        Model used to compute SHAP values. If None, auto-selected based on
        task type: tries LGBMClassifier/LGBMRegressor first, then falls back
        to RandomForestClassifier/RandomForestRegressor.
    iterations : int, default=10
        Number of bootstrap iterations. Higher values give more stable
        selection but are slower.
    power_alpha : float, default=0.01
        Significance level for the hypothesis test. Features with a
        p-value below power_alpha are selected.
    role : str, default='predictor'
        Role label for this step (informational).
    skip : bool, default=False
        If True, skip this step during bake().
    id : str, optional
        Unique identifier for this step.

    Examples
    --------
    >>> from py_recipes import recipe
    >>> rec = recipe().step_select_powershap(outcome='target', iterations=10)
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    columns: Union[None, str, List[str], Callable] = None
    model: Any = None
    iterations: int = 10
    power_alpha: float = 0.01
    role: str = "predictor"
    skip: bool = False
    id: Optional[str] = None

    # Prepared state (not part of __init__)
    selected_features_: List[str] = field(default_factory=list, init=False, repr=False)
    _all_candidate_columns: List[str] = field(default_factory=list, init=False, repr=False)
    _non_candidate_columns: List[str] = field(default_factory=list, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        """Validate parameters."""
        if self.iterations < 1:
            raise ValueError(f"iterations must be >= 1, got {self.iterations}")
        if not (0.0 < self.power_alpha < 1.0):
            raise ValueError(f"power_alpha must be in (0, 1), got {self.power_alpha}")

    def _detect_task_type(self, y: pd.Series) -> str:
        """
        Detect whether this is a classification or regression task.

        Heuristic: if y has <= 10 unique values and dtype is int/object/bool,
        treat as classification; otherwise regression.
        """
        n_unique = y.nunique()
        dtype = y.dtype

        is_cat_dtype = (
            pd.api.types.is_integer_dtype(dtype)
            or pd.api.types.is_object_dtype(dtype)
            or pd.api.types.is_bool_dtype(dtype)
        )

        if n_unique <= 10 and is_cat_dtype:
            return "classification"
        return "regression"

    def _get_auto_model(self, task_type: str):
        """
        Select a default model for the given task type.
        Tries LightGBM first; falls back to sklearn RandomForest.
        """
        if task_type == "classification":
            try:
                from lightgbm import LGBMClassifier

                return LGBMClassifier(n_estimators=100, verbosity=-1)
            except ImportError:
                from sklearn.ensemble import RandomForestClassifier

                return RandomForestClassifier(n_estimators=100, random_state=42)
        else:
            try:
                from lightgbm import LGBMRegressor

                return LGBMRegressor(n_estimators=100, verbosity=-1)
            except ImportError:
                from sklearn.ensemble import RandomForestRegressor

                return RandomForestRegressor(n_estimators=100, random_state=42)

    def prep(self, data: pd.DataFrame, training: bool = True) -> "StepSelectPowershap":
        """
        Prepare step by running PowerSHAP feature selection.

        Parameters
        ----------
        data : DataFrame
            Training data.
        training : bool
            Whether this is the training phase.

        Returns
        -------
        StepSelectPowershap
            Prepared step with selected_features_ populated.
        """
        if not POWERSHAP_AVAILABLE:
            raise ImportError("powershap not installed. Install with: pip install powershap")

        if self.skip or not training:
            return self

        if self.outcome not in data.columns:
            raise ValueError(f"Outcome '{self.outcome}' not found in data columns")

        # Resolve candidate columns
        from py_recipes.selectors import resolve_selector

        if self.columns is None:
            candidate_cols = [
                c
                for c in data.columns
                if c != self.outcome and pd.api.types.is_numeric_dtype(data[c])
            ]
        elif isinstance(self.columns, str):
            candidate_cols = [self.columns]
        elif callable(self.columns):
            candidate_cols = resolve_selector(self.columns, data)
            candidate_cols = [
                c
                for c in candidate_cols
                if c != self.outcome and pd.api.types.is_numeric_dtype(data[c])
            ]
        else:
            candidate_cols = [c for c in list(self.columns) if c != self.outcome]

        if len(candidate_cols) == 0:
            raise ValueError("No candidate columns found for PowerSHAP selection")

        # Non-candidate columns — kept regardless during bake
        non_candidate_cols = [
            c for c in data.columns if c not in candidate_cols and c != self.outcome
        ]

        # Drop rows with NaN in relevant columns
        subset_cols = candidate_cols + [self.outcome]
        clean_data = data[subset_cols].dropna()

        if len(clean_data) < 3:
            raise ValueError("Not enough non-NaN observations for PowerSHAP selection")

        X_df = clean_data[candidate_cols].reset_index(drop=True)
        y_series = clean_data[self.outcome].reset_index(drop=True)

        # Detect task type
        task_type = self._detect_task_type(y_series)

        # Choose model
        model = self.model if self.model is not None else self._get_auto_model(task_type)

        # Run PowerSHAP
        selector = PowerShap(
            model=model,
            power_alpha=self.power_alpha,
            power_iterations=self.iterations,
        )
        selector.fit(X_df, y_series)

        # Get selected columns
        transformed = selector.transform(X_df)
        selected_cols = list(transformed.columns)

        # Create prepared instance
        prepared = replace(self)
        prepared.selected_features_ = selected_cols
        prepared._all_candidate_columns = candidate_cols
        prepared._non_candidate_columns = non_candidate_cols
        prepared._is_prepared = True

        return prepared

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply PowerSHAP feature selection to data.

        Keeps only selected features plus non-candidate columns (datetime,
        categorical, outcome, etc.).

        Parameters
        ----------
        data : DataFrame
            Data to transform.

        Returns
        -------
        DataFrame
            Data with only selected features (plus non-candidate columns).
        """
        if self.skip or not self._is_prepared:
            return data.copy()

        keep_cols = []
        for col in data.columns:
            if col in self.selected_features_:
                keep_cols.append(col)
            elif col in self._non_candidate_columns:
                keep_cols.append(col)
            elif col == self.outcome:
                keep_cols.append(col)

        return data[keep_cols].copy()
