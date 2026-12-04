"""
SHAP-based Recursive Feature Elimination with Cross-Validation.

Uses probatus ShapRFECV to iteratively eliminate low-importance features
based on SHAP values computed with cross-validation, providing a principled
and interpretable approach to feature selection.
"""

from dataclasses import dataclass, field, replace
from typing import Optional, Union, List, Callable, Any
import pandas as pd
import numpy as np

try:
    from probatus.feature_elimination import ShapRFECV

    PROBATUS_AVAILABLE = True
except (ImportError, AttributeError, Exception):
    PROBATUS_AVAILABLE = False


@dataclass
class StepSelectShapRFECV:
    """
    SHAP-based Recursive Feature Elimination with Cross-Validation.

    Uses the probatus ShapRFECV algorithm to iteratively eliminate the
    lowest-importance features based on SHAP values computed via cross-
    validation. At each elimination step the model is re-fitted, giving
    more accurate importance estimates than a single-pass approach.

    Parameters
    ----------
    outcome : str
        Name of the outcome column (supervised step).
    columns : list of str, str, or selector, optional
        Candidate columns. Default: all numeric predictors.
    model : sklearn-compatible estimator, optional
        Model used to compute SHAP values. If None, auto-selected based on
        task type: tries LGBMRegressor/LGBMClassifier first, then falls back
        to RandomForestRegressor/RandomForestClassifier with n_estimators=50.
    step : float or int, default=0.2
        Fraction or number of features to remove per iteration.
        If float in (0, 1): fraction of current features removed per step.
        If int >= 1: exact number of features removed per step.
    cv : int, default=5
        Number of cross-validation folds used to evaluate each feature subset.
    scoring : str or None, default=None
        Scoring metric. If None, auto-selected: "r2" for regression,
        "accuracy" for classification.
    n_jobs : int, default=1
        Number of parallel jobs for CV.
    n_features_to_select : int or None, default=None
        Number of features in the final set. If None, uses "best" automatic
        selection (highest CV score).
    role : str, default='predictor'
        Role label for this step (informational).
    skip : bool, default=False
        If True, skip this step during bake().
    id : str, optional
        Unique identifier for this step.

    Examples
    --------
    >>> from py_recipes import recipe
    >>> rec = recipe().step_select_shaprfecv(outcome='target', cv=3, step=0.5)
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    columns: Union[None, str, List[str], Callable] = None
    model: Any = None
    step: Union[float, int] = 0.2
    cv: int = 5
    # Time-series CV windowing (time_series_cv-style); see StepSelectShap.
    cv_initial: Optional[int] = None
    cv_assess: Optional[int] = None
    cv_skip: int = 0
    cv_slice_limit: Optional[int] = None
    cv_window: str = "expanding"
    scoring: Optional[str] = None
    n_jobs: int = 1
    n_features_to_select: Optional[int] = None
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
        if self.cv < 2:
            raise ValueError(f"cv must be >= 2, got {self.cv}")

        if isinstance(self.step, float):
            if not (0.0 < self.step < 1.0):
                raise ValueError(f"When step is float, it must be in (0, 1), got {self.step}")
        elif isinstance(self.step, int):
            if self.step < 1:
                raise ValueError(f"When step is int, it must be >= 1, got {self.step}")
        else:
            raise TypeError(f"step must be float or int, got {type(self.step)}")

        if self.n_features_to_select is not None and self.n_features_to_select < 1:
            raise ValueError(f"n_features_to_select must be >= 1, got {self.n_features_to_select}")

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

        Tries LightGBM first (fast, SHAP TreeExplainer compatible); falls
        back to sklearn RandomForest.
        """
        if task_type == "classification":
            try:
                from lightgbm import LGBMClassifier

                return LGBMClassifier(n_estimators=50, verbosity=-1)
            except ImportError:
                from sklearn.ensemble import RandomForestClassifier

                return RandomForestClassifier(n_estimators=50, random_state=42)
        else:
            try:
                from lightgbm import LGBMRegressor

                return LGBMRegressor(n_estimators=50, verbosity=-1)
            except ImportError:
                from sklearn.ensemble import RandomForestRegressor

                return RandomForestRegressor(n_estimators=50, random_state=42)

    def prep(self, data: pd.DataFrame, training: bool = True) -> "StepSelectShapRFECV":
        """
        Prepare step by running ShapRFECV feature elimination.

        Parameters
        ----------
        data : DataFrame
            Training data.
        training : bool
            Whether this is the training phase.

        Returns
        -------
        StepSelectShapRFECV
            Prepared step with selected_features_ populated.
        """
        if not PROBATUS_AVAILABLE:
            raise ImportError("probatus not installed. Install with: pip install probatus")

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
            raise ValueError("No candidate columns found for ShapRFECV selection")

        # Non-candidate columns — kept regardless during bake
        non_candidate_cols = [
            c for c in data.columns if c not in candidate_cols and c != self.outcome
        ]

        # Drop rows with NaN in relevant columns
        subset_cols = candidate_cols + [self.outcome]
        clean_data = data[subset_cols].dropna()

        if len(clean_data) < self.cv + 1:
            raise ValueError(
                f"Not enough non-NaN observations for ShapRFECV selection "
                f"(need at least cv+1={self.cv + 1}, got {len(clean_data)})"
            )

        X_df = clean_data[candidate_cols].reset_index(drop=True)
        y_series = clean_data[self.outcome].reset_index(drop=True)

        # Detect task type
        task_type = self._detect_task_type(y_series)

        # Choose model
        model = self.model if self.model is not None else self._get_auto_model(task_type)

        # Choose scoring
        if self.scoring is not None:
            scoring = self.scoring
        else:
            scoring = "r2" if task_type == "regression" else "accuracy"

        # Use a forward-chaining (time-series) CV so feature elimination never
        # scores a fold on future observations — py-tidymodels is a time-series
        # library, so a leak-safe expanding-window split is the right default.
        # ``self.cv`` is an int fold count; an explicit splitter object passes
        # through unchanged for callers who want a different scheme.
        if hasattr(self.cv, "split"):
            cv_splitter = self.cv  # caller passed an explicit splitter object
        else:
            from py_recipes.utils.cv_utils import resolve_cv_splitter

            cv_splitter = resolve_cv_splitter(
                cv_type="timeseries",
                n_splits=self.cv,
                step_name="StepSelectShapRFECV",
                initial=getattr(self, "cv_initial", None),
                assess=getattr(self, "cv_assess", None),
                skip=getattr(self, "cv_skip", 0),
                slice_limit=getattr(self, "cv_slice_limit", None),
                cumulative=(getattr(self, "cv_window", "expanding") != "rolling"),
            )
        shap_elim = ShapRFECV(
            model=model,
            step=self.step,
            cv=cv_splitter,
            scoring=scoring,
            n_jobs=self.n_jobs,
        )
        shap_elim.fit_compute(X_df, y_series)

        # Determine number of features to select
        if self.n_features_to_select is None:
            num_features = "best"
        else:
            num_features = min(self.n_features_to_select, len(candidate_cols))

        selected_cols = shap_elim.get_reduced_features_set(num_features=num_features)

        # Create prepared instance via replace() to preserve immutability pattern
        prepared = replace(self)
        prepared.selected_features_ = list(selected_cols)
        prepared._all_candidate_columns = candidate_cols
        prepared._non_candidate_columns = non_candidate_cols
        prepared._is_prepared = True

        return prepared

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply ShapRFECV feature selection to data.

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
