"""
Integration with tsfresh for automated time series feature extraction.

Provides a wrapper around tsfresh's comprehensive feature extraction
capabilities within the py-recipes framework.
"""

import warnings
from dataclasses import dataclass
from typing import List, Optional, Union, Callable
import pandas as pd
import numpy as np

from py_recipes.selectors import (
    resolve_selector,
    resolve_step_columns,
    all_numeric,
    all_numeric_predictors,
)


@dataclass
class StepTsfresh:
    """
    Automated time series feature extraction using tsfresh.

    tsfresh (Time Series FeatuRe Extraction based on Scalable Hypothesis tests)
    automatically extracts hundreds of features from time series data,
    including statistical, temporal, and frequency domain features.

    This step provides access to tsfresh's feature extraction with automatic
    feature selection based on hypothesis testing.

    Parameters
    ----------
    columns : selector, optional
        Columns to extract features from. If None, uses all numeric.
    id_column : str, optional
        Column identifying time series instances (for panel data).
        If None, treats entire dataset as single time series.
    time_column : str, optional
        Column containing time index. If None, uses row index.
    feature_set : str, default='efficient'
        Feature extraction configuration:
        - 'minimal': ~10 basic features per column (fastest)
        - 'efficient': ~100 features per column (balanced)
        - 'comprehensive': ~800 features per column (slowest, most complete)
    select_features : bool, default=True
        Whether to use tsfresh's hypothesis test-based feature selection.
        Removes features not significantly related to outcome.
    outcome : str, optional
        Outcome variable for feature selection. Required if select_features=True.
    fdr_level : float, default=0.05
        False discovery rate for feature selection (Benjamini-Hochberg).
    n_jobs : int, default=1
        Number of parallel jobs for feature extraction.
        -1 uses all available cores.
    disable_progressbar : bool, default=True
        Whether to disable tsfresh progress bar.
    skip : bool, default=False
        Skip this step.
    id : str, optional
        Unique identifier for this step.

    Examples
    --------
    >>> from py_recipes import recipe
    >>> from py_recipes.steps import step_tsfresh
    >>>
    >>> # Basic usage with automatic feature selection
    >>> rec = recipe(data, "target ~ .").step_tsfresh(
    ...     columns=['sensor_1', 'sensor_2'],
    ...     outcome='target',
    ...     feature_set='efficient'
    ... )
    >>>
    >>> # Panel data with multiple time series
    >>> rec = recipe(data, "churn ~ .").step_tsfresh(
    ...     columns=['usage', 'balance'],
    ...     id_column='customer_id',
    ...     time_column='date',
    ...     feature_set='minimal'
    ... )

    Notes
    -----
    tsfresh is an optional dependency. Install with: pip install tsfresh

    Feature sets:
    - minimal: mean, median, min, max, std, variance, length, sum_values,
               abs_energy, mean_abs_change (fast, ~10 features/column)
    - efficient: adds autocorrelation, partial_autocorrelation, fft_coefficient,
                 cwt_coefficients, spkt_welch_density, etc. (~100 features/column)
    - comprehensive: all available features (~800 features/column)

    For large datasets, start with 'minimal' or 'efficient' feature sets.
    The 'comprehensive' set can be very slow and may cause memory issues.
    """

    columns: Union[None, str, List[str], Callable[[pd.DataFrame], List[str]]] = None
    id_column: Optional[str] = None
    time_column: Optional[str] = None
    feature_set: str = "efficient"
    select_features: bool = True
    outcome: Optional[str] = None
    fdr_level: float = 0.05
    n_jobs: int = 1
    disable_progressbar: bool = True
    skip: bool = False
    id: Optional[str] = None

    @property
    def is_supervised(self) -> bool:
        """Whether this configuration requires the outcome during prep.

        R-3 fix (ultra review 2026-06-10): ``select_features=True`` runs
        tsfresh's supervised feature selection against the outcome, so the
        outcome column must be preserved by nested/per-group prep. Plain
        extraction (``select_features=False``) is unsupervised.
        """
        return bool(self.select_features)

    def __post_init__(self):
        if self.feature_set not in ["minimal", "efficient", "comprehensive"]:
            raise ValueError(
                f"feature_set must be 'minimal', 'efficient', or 'comprehensive', "
                f"got '{self.feature_set}'"
            )
        if self.select_features and self.outcome is None:
            raise ValueError(
                "outcome is required when select_features=True. "
                "Either set outcome or set select_features=False."
            )
        if not 0 < self.fdr_level < 1:
            raise ValueError(f"fdr_level must be in (0, 1), got {self.fdr_level}")

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepTsfresh":
        """
        Prepare tsfresh feature extraction.

        Parameters
        ----------
        data : pd.DataFrame
            Training data
        training : bool
            Whether this is training data

        Returns
        -------
        PreparedStepTsfresh
            Prepared step with selected features
        """
        if self.skip:
            return PreparedStepTsfresh(
                columns=[],
                selected_features=[],
                feature_set=self.feature_set,
                id_column=self.id_column,
                time_column=self.time_column,
                n_jobs=self.n_jobs,
                disable_progressbar=self.disable_progressbar,
            )

        # Import tsfresh
        try:
            from tsfresh import extract_features, select_features
            from tsfresh.feature_extraction import (
                MinimalFCParameters,
                EfficientFCParameters,
                ComprehensiveFCParameters,
            )
            from tsfresh.utilities.dataframe_functions import impute
        except ImportError:
            raise ImportError(
                "tsfresh is required for step_tsfresh. " "Install with: pip install tsfresh"
            )

        # Resolve columns
        cols = resolve_step_columns(self.columns, data)

        # Exclude special columns
        exclude_cols = []
        if self.id_column:
            exclude_cols.append(self.id_column)
        if self.time_column:
            exclude_cols.append(self.time_column)
        if self.outcome:
            exclude_cols.append(self.outcome)

        cols = [
            c
            for c in cols
            if c in data.columns
            and c not in exclude_cols
            and pd.api.types.is_numeric_dtype(data[c])
        ]

        if not cols:
            return PreparedStepTsfresh(
                columns=[],
                selected_features=[],
                feature_set=self.feature_set,
                id_column=self.id_column,
                time_column=self.time_column,
                n_jobs=self.n_jobs,
                disable_progressbar=self.disable_progressbar,
            )

        # Prepare data for tsfresh
        tsfresh_data = self._prepare_tsfresh_data(data, cols)

        # Select feature extraction parameters
        if self.feature_set == "minimal":
            fc_parameters = MinimalFCParameters()
        elif self.feature_set == "efficient":
            fc_parameters = EfficientFCParameters()
        else:
            fc_parameters = ComprehensiveFCParameters()

        # Extract features
        try:
            extracted = extract_features(
                tsfresh_data,
                column_id="id",
                column_sort="time" if "time" in tsfresh_data.columns else None,
                default_fc_parameters=fc_parameters,
                n_jobs=self.n_jobs,
                disable_progressbar=self.disable_progressbar,
            )

            # Impute missing values (tsfresh may produce NaN/inf)
            extracted = impute(extracted)

        except Exception as e:
            warnings.warn(f"tsfresh feature extraction failed: {e}")
            return PreparedStepTsfresh(
                columns=cols,
                selected_features=[],
                feature_set=self.feature_set,
                id_column=self.id_column,
                time_column=self.time_column,
                n_jobs=self.n_jobs,
                disable_progressbar=self.disable_progressbar,
            )

        # Feature selection
        if self.select_features and self.outcome and self.outcome in data.columns:
            try:
                # Get outcome values aligned with extracted features
                if self.id_column:
                    y = data.groupby(self.id_column)[self.outcome].last()
                    y = y.loc[extracted.index]
                else:
                    y = data[self.outcome].iloc[-1] if len(data) > 0 else None
                    if y is not None:
                        y = pd.Series([y], index=extracted.index)

                if y is not None and len(y) > 0:
                    selected = select_features(
                        extracted, y, fdr_level=self.fdr_level, n_jobs=self.n_jobs
                    )
                    selected_features = selected.columns.tolist()
                else:
                    selected_features = extracted.columns.tolist()
            except Exception as e:
                warnings.warn(f"tsfresh feature selection failed: {e}")
                selected_features = extracted.columns.tolist()
        else:
            selected_features = extracted.columns.tolist()

        return PreparedStepTsfresh(
            columns=cols,
            selected_features=selected_features,
            feature_set=self.feature_set,
            id_column=self.id_column,
            time_column=self.time_column,
            n_jobs=self.n_jobs,
            disable_progressbar=self.disable_progressbar,
        )

    def _prepare_tsfresh_data(self, data: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
        """Prepare data in tsfresh-compatible format."""
        # tsfresh expects: id, time, value columns (long format)
        # or: id, time, col1, col2, ... (wide format with column_kind)

        if self.id_column and self.id_column in data.columns:
            # Panel data: use existing id column
            result = data[[self.id_column] + cols].copy()
            result = result.rename(columns={self.id_column: "id"})
        else:
            # Single time series: assign single id
            result = data[cols].copy()
            result["id"] = 0

        # Add time column
        if self.time_column and self.time_column in data.columns:
            result["time"] = data[self.time_column].values
        else:
            result["time"] = np.arange(len(result))

        return result


@dataclass
class PreparedStepTsfresh:
    """
    Prepared tsfresh feature extraction step.

    Attributes
    ----------
    columns : List[str]
        Original columns used for extraction
    selected_features : List[str]
        List of selected feature names after hypothesis testing
    feature_set : str
        Feature extraction configuration used
    id_column : str, optional
        ID column name
    time_column : str, optional
        Time column name
    n_jobs : int
        Number of parallel jobs
    disable_progressbar : bool
        Whether progress bar is disabled
    """

    columns: List[str]
    selected_features: List[str]
    feature_set: str
    id_column: Optional[str]
    time_column: Optional[str]
    n_jobs: int
    disable_progressbar: bool

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract tsfresh features from new data.

        Parameters
        ----------
        data : pd.DataFrame
            Data to transform

        Returns
        -------
        pd.DataFrame
            Data with tsfresh features added
        """
        if not self.columns or not self.selected_features:
            return data.copy()

        try:
            from tsfresh import extract_features
            from tsfresh.feature_extraction import (
                MinimalFCParameters,
                EfficientFCParameters,
                ComprehensiveFCParameters,
            )
            from tsfresh.utilities.dataframe_functions import impute
        except ImportError:
            warnings.warn("tsfresh not available, returning data unchanged")
            return data.copy()

        # Prepare data
        tsfresh_data = self._prepare_tsfresh_data(data)

        # Select parameters
        if self.feature_set == "minimal":
            fc_parameters = MinimalFCParameters()
        elif self.feature_set == "efficient":
            fc_parameters = EfficientFCParameters()
        else:
            fc_parameters = ComprehensiveFCParameters()

        try:
            # Extract features
            extracted = extract_features(
                tsfresh_data,
                column_id="id",
                column_sort="time" if "time" in tsfresh_data.columns else None,
                default_fc_parameters=fc_parameters,
                n_jobs=self.n_jobs,
                disable_progressbar=self.disable_progressbar,
            )

            extracted = impute(extracted)

            # Keep only selected features
            available_features = [f for f in self.selected_features if f in extracted.columns]
            if available_features:
                extracted = extracted[available_features]

                # Merge back with original data
                result = data.copy()
                # Since tsfresh aggregates to one row per id, we need to handle this
                if self.id_column and self.id_column in data.columns:
                    # Merge on id
                    extracted = extracted.reset_index().rename(columns={"index": self.id_column})
                    result = result.merge(extracted, on=self.id_column, how="left")
                else:
                    # Single series: broadcast features to all rows
                    for col in extracted.columns:
                        result[col] = extracted[col].iloc[0]

                return result

        except Exception as e:
            warnings.warn(f"tsfresh feature extraction in bake() failed: {e}")

        return data.copy()

    def _prepare_tsfresh_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """Prepare data in tsfresh-compatible format."""
        if self.id_column and self.id_column in data.columns:
            result = data[[self.id_column] + self.columns].copy()
            result = result.rename(columns={self.id_column: "id"})
        else:
            result = data[self.columns].copy()
            result["id"] = 0

        if self.time_column and self.time_column in data.columns:
            result["time"] = data[self.time_column].values
        else:
            result["time"] = np.arange(len(result))

        return result

    def get_selected_features(self) -> List[str]:
        """Return list of selected feature names."""
        return self.selected_features.copy()

    def summary(self) -> str:
        """Return summary of feature extraction."""
        return (
            f"tsfresh feature extraction:\n"
            f"  Feature set: {self.feature_set}\n"
            f"  Input columns: {len(self.columns)}\n"
            f"  Selected features: {len(self.selected_features)}"
        )
