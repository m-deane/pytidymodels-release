"""
Automated time series feature engineering steps.

Provides automatic lag selection using ACF/PACF significance tests.
"""

import warnings
from dataclasses import dataclass
from typing import List, Optional, Dict, Union, Callable
import pandas as pd
import numpy as np

from py_recipes.selectors import (
    resolve_selector,
    resolve_step_columns,
    all_numeric,
    all_numeric_predictors,
)


@dataclass
class StepLagAuto:
    """
    Automatically select and create lag features using ACF/PACF significance.

    Uses autocorrelation (ACF), partial autocorrelation (PACF), or cross-correlation
    (CCF) analysis to identify statistically significant lag values, then creates
    lag features for those lags only.

    This is more principled than manually specifying lags, as it:
    - Identifies lags that have statistically significant relationships
    - Avoids creating unnecessary lag features that add noise
    - Can detect seasonal patterns automatically (lag 7 for weekly, etc.)

    Parameters
    ----------
    columns : selector, optional
        Columns to create auto-lags for. If None, uses all numeric columns.
    outcome : str, optional
        Outcome variable for cross-correlation analysis (CCF method).
        Required when method='ccf'.
    max_lag : int, default=20
        Maximum lag to test for significance.
    alpha : float, default=0.05
        Significance level for ACF/PACF/CCF confidence intervals.
    method : str, default='acf'
        Method for lag selection:
        - 'acf': Autocorrelation function (identifies all significant lags)
        - 'pacf': Partial autocorrelation (identifies direct lag effects)
        - 'ccf': Cross-correlation with outcome (best for predictive models)
    min_lags : int, default=1
        Minimum number of lags to select per feature (ensures at least this many).
    max_lags : int, optional
        Maximum number of lags to select per feature.
    skip : bool, default=False
        Skip this step during prep/bake.
    id : str, optional
        Unique identifier for this step.

    Examples
    --------
    >>> from py_recipes import recipe
    >>> from py_recipes.steps import step_lag_auto
    >>>
    >>> # Auto-select lags using ACF
    >>> rec = recipe(data, "sales ~ .").step_lag_auto(
    ...     columns=['price', 'advertising'],
    ...     max_lag=30,
    ...     alpha=0.05
    ... )
    >>>
    >>> # Use cross-correlation with outcome for predictive lags
    >>> rec = recipe(data, "sales ~ .").step_lag_auto(
    ...     outcome='sales',
    ...     method='ccf',
    ...     max_lag=14
    ... )

    Notes
    -----
    ACF identifies all lags with significant correlation, including indirect effects.
    PACF identifies only direct lag effects, controlling for intermediate lags.
    CCF identifies lags of predictors that correlate with the outcome.

    For forecasting, CCF is often most useful as it directly targets prediction.
    For understanding time series structure, ACF/PACF are more informative.
    """

    columns: Union[None, str, List[str], Callable[[pd.DataFrame], List[str]]] = None
    outcome: Optional[str] = None
    max_lag: int = 20
    alpha: float = 0.05
    method: str = "acf"
    min_lags: int = 1
    max_lags: Optional[int] = None
    skip: bool = False
    id: Optional[str] = None

    @property
    def is_supervised(self) -> bool:
        """Whether this configuration requires the outcome during prep.

        R-3 fix (ultra review 2026-06-10): ``method='ccf'`` computes
        cross-correlations against the outcome, so the outcome column must be
        preserved by nested/per-group prep. ACF/PACF are unsupervised.
        """
        return self.method == "ccf"

    def __post_init__(self):
        if self.method not in ["acf", "pacf", "ccf"]:
            raise ValueError(f"method must be 'acf', 'pacf', or 'ccf', got '{self.method}'")
        if self.method == "ccf" and self.outcome is None:
            raise ValueError("outcome is required when method='ccf'")
        if self.max_lag < 1:
            raise ValueError(f"max_lag must be >= 1, got {self.max_lag}")
        if self.min_lags < 0:
            raise ValueError(f"min_lags must be >= 0, got {self.min_lags}")

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepLagAuto":
        """
        Identify significant lags using ACF/PACF/CCF analysis.

        Parameters
        ----------
        data : pd.DataFrame
            Training data
        training : bool
            Whether this is training data

        Returns
        -------
        PreparedStepLagAuto
            Prepared step with selected lags per column
        """
        if self.skip:
            return PreparedStepLagAuto(selected_lags={}, outcome=self.outcome)

        # Resolve columns
        cols = resolve_step_columns(self.columns, data)

        # Exclude outcome from predictors if specified
        if self.outcome:
            cols = [c for c in cols if c != self.outcome]

        if len(cols) == 0:
            return PreparedStepLagAuto(selected_lags={}, outcome=self.outcome)

        # Select lags for each column
        selected_lags = {}
        for col in cols:
            if col not in data.columns:
                continue

            if self.method == "ccf":
                lags = self._select_lags_ccf(data, col)
            elif self.method == "pacf":
                lags = self._select_lags_pacf(data, col)
            else:  # acf
                lags = self._select_lags_acf(data, col)

            # Apply min/max constraints
            if self.max_lags is not None:
                lags = lags[: self.max_lags]

            if len(lags) < self.min_lags:
                # Fall back to first min_lags lags
                lags = list(range(1, self.min_lags + 1))

            if lags:
                selected_lags[col] = lags

        return PreparedStepLagAuto(selected_lags=selected_lags, outcome=self.outcome)

    def _select_lags_acf(self, data: pd.DataFrame, col: str) -> List[int]:
        """Select lags using autocorrelation function significance."""
        try:
            from statsmodels.tsa.stattools import acf
        except ImportError:
            raise ImportError(
                "statsmodels is required for step_lag_auto. "
                "Install with: pip install statsmodels"
            )

        series = data[col].dropna()
        if len(series) < self.max_lag + 10:
            # Not enough data for reliable ACF
            return list(range(1, min(self.min_lags + 1, len(series) // 2)))

        try:
            acf_values, confint = acf(series, nlags=self.max_lag, alpha=self.alpha, fft=True)
        except Exception as e:
            warnings.warn(f"ACF computation failed, using default lags: {e}")
            return list(range(1, self.min_lags + 1))

        # Select lags where ACF is outside confidence interval
        significant_lags = []
        for lag in range(1, len(acf_values)):
            lower = confint[lag, 0] - acf_values[lag]
            upper = confint[lag, 1] - acf_values[lag]
            # If 0 is not in the confidence interval, lag is significant
            if acf_values[lag] < confint[lag, 0] or acf_values[lag] > confint[lag, 1]:
                significant_lags.append(lag)

        return significant_lags

    def _select_lags_pacf(self, data: pd.DataFrame, col: str) -> List[int]:
        """Select lags using partial autocorrelation function significance."""
        try:
            from statsmodels.tsa.stattools import pacf
        except ImportError:
            raise ImportError(
                "statsmodels is required for step_lag_auto. "
                "Install with: pip install statsmodels"
            )

        series = data[col].dropna()
        if len(series) < self.max_lag + 10:
            return list(range(1, min(self.min_lags + 1, len(series) // 2)))

        try:
            pacf_values, confint = pacf(
                series,
                nlags=min(self.max_lag, len(series) // 2 - 1),
                alpha=self.alpha,
                method="ywm",
            )
        except Exception as e:
            warnings.warn(f"PACF computation failed, using default lags: {e}")
            return list(range(1, self.min_lags + 1))

        # Select lags where PACF is outside confidence interval
        significant_lags = []
        for lag in range(1, len(pacf_values)):
            if pacf_values[lag] < confint[lag, 0] or pacf_values[lag] > confint[lag, 1]:
                significant_lags.append(lag)

        return significant_lags

    def _select_lags_ccf(self, data: pd.DataFrame, col: str) -> List[int]:
        """Select lags using cross-correlation with outcome."""
        try:
            from statsmodels.tsa.stattools import ccf
        except ImportError:
            raise ImportError(
                "statsmodels is required for step_lag_auto. "
                "Install with: pip install statsmodels"
            )

        if self.outcome not in data.columns:
            return list(range(1, self.min_lags + 1))

        y = data[self.outcome].dropna()
        x = data[col].dropna()

        # Align series
        common_idx = y.index.intersection(x.index)
        if len(common_idx) < self.max_lag + 10:
            return list(range(1, min(self.min_lags + 1, len(common_idx) // 2)))

        y = y.loc[common_idx]
        x = x.loc[common_idx]

        try:
            # Cross-correlation: how x at lag t correlates with y at time 0
            ccf_values = ccf(y, x, adjusted=False)
        except Exception as e:
            warnings.warn(f"CCF computation failed, using default lags: {e}")
            return list(range(1, self.min_lags + 1))

        # Confidence interval: approximately 1.96 / sqrt(n) for 95%
        n = len(y)
        z_score = {0.01: 2.576, 0.05: 1.96, 0.10: 1.645}.get(self.alpha, 1.96)
        conf_int = z_score / np.sqrt(n)

        # Select positive lags (predictor at lag t predicts outcome at time 0)
        significant_lags = []
        for lag in range(1, min(self.max_lag + 1, len(ccf_values))):
            if abs(ccf_values[lag]) > conf_int:
                significant_lags.append(lag)

        return significant_lags


@dataclass
class PreparedStepLagAuto:
    """
    Prepared automatic lag selection step.

    Attributes
    ----------
    selected_lags : Dict[str, List[int]]
        Dictionary mapping column names to their selected lag values.
    outcome : str, optional
        Outcome column name (preserved in output).
    """

    selected_lags: Dict[str, List[int]]
    outcome: Optional[str] = None

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Create lag features for selected columns and lags.

        Parameters
        ----------
        data : pd.DataFrame
            Data to transform

        Returns
        -------
        pd.DataFrame
            Data with lag features added
        """
        if not self.selected_lags:
            return data.copy()

        # Build all lag columns at once
        lag_cols = {}
        for col, lags in self.selected_lags.items():
            if col not in data.columns:
                continue
            for lag in lags:
                lag_col_name = f"{col}_lag_{lag}"
                lag_cols[lag_col_name] = data[col].shift(lag)

        if lag_cols:
            lag_df = pd.DataFrame(lag_cols, index=data.index)
            return pd.concat([data, lag_df], axis=1)

        return data.copy()

    def get_selected_lags(self) -> Dict[str, List[int]]:
        """Return the selected lags for each column."""
        return self.selected_lags.copy()

    def summary(self) -> str:
        """Return a summary of selected lags."""
        if not self.selected_lags:
            return "No lags selected."

        lines = ["Selected lags by column:"]
        for col, lags in sorted(self.selected_lags.items()):
            lines.append(f"  {col}: {lags}")
        return "\n".join(lines)
