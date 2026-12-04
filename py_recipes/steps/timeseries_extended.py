"""
Extended time series preprocessing steps with pytimetk wrappers

Provides advanced time series features including holiday detection and Fourier terms.
"""

import warnings
from dataclasses import dataclass
from typing import List, Optional, Union, Callable, ClassVar, FrozenSet
import pandas as pd
import numpy as np

from py_recipes.selectors import (
    resolve_selector,
    resolve_step_columns,
    all_numeric,
    all_numeric_predictors,
)
from py_recipes.steps._panel_mixin import grouped_transform, resolve_step_columns_excluding_group
from py_recipes.steps.timeseries import _warn_if_unsorted


@dataclass
class StepHoliday:
    """
    Add holiday indicator features.

    Creates binary indicators for holidays using pytimetk's holiday detection.
    Useful for capturing holiday effects in time series models.

    Attributes:
        date_column: Column containing dates. Can be a string or list of strings (first element is used).
        country: Country code for holidays (e.g., 'US', 'UK', 'CA')
        holidays: List of specific holidays to include (None = all major holidays)
        prefix: Prefix for created columns (default: 'holiday_')
    """

    date_column: Union[str, List[str]]
    country: str = "US"
    holidays: Optional[List[str]] = None
    prefix: str = "holiday_"

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepHoliday":
        """
        Prepare holiday features.

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepHoliday ready to create features
        """
        # Normalize date_column to string
        if isinstance(self.date_column, list):
            if len(self.date_column) == 0:
                raise ValueError("date_column list cannot be empty")
            date_col = self.date_column[0]  # Take first element
        else:
            date_col = self.date_column

        if date_col not in data.columns:
            return PreparedStepHoliday(
                date_column=date_col,
                country=self.country,
                holidays=self.holidays or [],
                prefix=self.prefix,
                feature_names=[],
            )

        # Define default holidays if not specified
        if self.holidays is None:
            # Common US holidays
            default_holidays = [
                "New Year's Day",
                "Martin Luther King Jr. Day",
                "Presidents' Day",
                "Memorial Day",
                "Independence Day",
                "Labor Day",
                "Columbus Day",
                "Veterans Day",
                "Thanksgiving",
                "Christmas Day",
            ]
            holidays_to_use = default_holidays
        else:
            holidays_to_use = self.holidays

        # Generate feature names
        feature_names = []
        for h in holidays_to_use:
            clean_name = h.lower().replace(" ", "_").replace("'", "")
            feature_names.append(f"{self.prefix}{clean_name}")

        return PreparedStepHoliday(
            date_column=date_col,
            country=self.country,
            holidays=holidays_to_use,
            prefix=self.prefix,
            feature_names=feature_names,
        )


@dataclass
class PreparedStepHoliday:
    """
    Fitted holiday feature creator.

    Attributes:
        date_column: Date column name
        country: Country code
        holidays: List of holidays to detect
        prefix: Column name prefix
        feature_names: Names of created features
    """

    date_column: str
    country: str
    holidays: List[str]
    prefix: str
    feature_names: List[str]

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Add holiday indicator features.

        Args:
            data: Data to transform

        Returns:
            DataFrame with holiday features added
        """
        result = data.copy()

        if self.date_column not in result.columns or len(self.feature_names) == 0:
            return result

        # Try to use pytimetk if available
        try:
            import pytimetk as tk

            # Convert to datetime if needed
            if not pd.api.types.is_datetime64_any_dtype(result[self.date_column]):
                dates = pd.to_datetime(result[self.date_column])
            else:
                dates = result[self.date_column]

            # Create holiday features using pytimetk
            for i, holiday_name in enumerate(self.holidays):
                feature_name = self.feature_names[i]

                # Use pytimetk's augment_holiday_signature if available
                # Otherwise, create simple holiday indicators
                try:
                    # Create a temporary dataframe with the date column
                    temp_df = pd.DataFrame({self.date_column: dates})

                    # Use pytimetk to detect holidays
                    holiday_df = tk.augment_holiday_signature(
                        temp_df, date_column=self.date_column, country_name=self.country
                    )

                    # Extract the specific holiday indicator if it exists
                    # pytimetk creates columns like 'holiday_name'
                    holiday_cols = [
                        col
                        for col in holiday_df.columns
                        if holiday_name.lower().replace(" ", "_") in col.lower()
                    ]

                    if holiday_cols:
                        result[feature_name] = holiday_df[holiday_cols[0]].astype(int)
                    else:
                        # If specific holiday not found, create zeros
                        result[feature_name] = 0

                except Exception as e:
                    warnings.warn(
                        f"Holiday detection failed for '{holiday_name}', using fallback: {e}"
                    )
                    # Fallback: create simple holiday indicators
                    result[feature_name] = self._simple_holiday_indicator(
                        dates, holiday_name, self.country
                    )

        except ImportError:
            # pytimetk not available, use simple holiday detection
            if not pd.api.types.is_datetime64_any_dtype(result[self.date_column]):
                dates = pd.to_datetime(result[self.date_column])
            else:
                dates = result[self.date_column]

            for i, holiday_name in enumerate(self.holidays):
                feature_name = self.feature_names[i]
                result[feature_name] = self._simple_holiday_indicator(
                    dates, holiday_name, self.country
                )

        return result

    def _simple_holiday_indicator(
        self, dates: pd.Series, holiday_name: str, country: str
    ) -> pd.Series:
        """
        Simple holiday indicator without pytimetk.

        Args:
            dates: Series of dates
            holiday_name: Name of holiday
            country: Country code

        Returns:
            Binary series indicating holiday
        """
        # Simple implementation for common US holidays
        month = dates.dt.month
        day = dates.dt.day

        indicator = pd.Series(0, index=dates.index)

        if country == "US":
            if "New Year" in holiday_name:
                indicator = ((month == 1) & (day == 1)).astype(int)
            elif "Independence" in holiday_name or "July 4" in holiday_name:
                indicator = ((month == 7) & (day == 4)).astype(int)
            elif "Christmas" in holiday_name:
                indicator = ((month == 12) & (day == 25)).astype(int)
            elif "Thanksgiving" in holiday_name:
                # 4th Thursday of November (approximation)
                indicator = (
                    (month == 11)
                    & (dates.dt.day >= 22)
                    & (dates.dt.day <= 28)
                    & (dates.dt.dayofweek == 3)
                ).astype(int)
            elif "Memorial" in holiday_name:
                # Last Monday of May (approximation)
                indicator = (
                    (month == 5) & (dates.dt.day >= 25) & (dates.dt.dayofweek == 0)
                ).astype(int)
            elif "Labor" in holiday_name:
                # First Monday of September (approximation)
                indicator = ((month == 9) & (dates.dt.day <= 7) & (dates.dt.dayofweek == 0)).astype(
                    int
                )

        return indicator


@dataclass
class StepFourier:
    """
    Add Fourier features for seasonality.

    Creates sine and cosine features at different frequencies to capture
    seasonal patterns in time series data.

    Attributes:
        date_column: Column containing dates or numeric time index. Can be a string or list of strings (first element is used).
        period: Period of seasonality (e.g., 365 for yearly, 12 for monthly)
        K: Number of Fourier term pairs to include (default: 5)
        prefix: Prefix for created columns (default: 'fourier_')
    """

    date_column: Union[str, List[str]]
    period: float
    K: int = 5
    prefix: str = "fourier_"

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepFourier":
        """
        Prepare Fourier features.

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepFourier ready to create features
        """
        # Normalize date_column to string
        if isinstance(self.date_column, list):
            if len(self.date_column) == 0:
                raise ValueError("date_column list cannot be empty")
            date_col = self.date_column[0]  # Take first element
        else:
            date_col = self.date_column

        if date_col not in data.columns:
            return PreparedStepFourier(
                date_column=date_col,
                period=self.period,
                K=self.K,
                prefix=self.prefix,
                feature_names=[],
                reference_date=None,
            )

        # Store reference date from training data for consistent Fourier features
        reference_date = None
        if pd.api.types.is_datetime64_any_dtype(data[date_col]):
            reference_date = data[date_col].min()
        elif not pd.api.types.is_numeric_dtype(data[date_col]):
            try:
                dates = pd.to_datetime(data[date_col])
                reference_date = dates.min()
            except Exception:
                pass

        # Generate feature names
        # Format: {prefix}p{period}_k{k}_sin / cos
        # Example: fourier_p12_k1_sin, fourier_p12_k1_cos
        feature_names = []
        period_label = (
            str(int(self.period)) if self.period == int(self.period) else f"{self.period:.1f}"
        )
        for k in range(1, self.K + 1):
            feature_names.append(f"{self.prefix}p{period_label}_k{k}_sin")
            feature_names.append(f"{self.prefix}p{period_label}_k{k}_cos")

        return PreparedStepFourier(
            date_column=date_col,
            period=self.period,
            K=self.K,
            prefix=self.prefix,
            feature_names=feature_names,
            reference_date=reference_date,
        )


@dataclass
class PreparedStepFourier:
    """
    Fitted Fourier feature creator.

    Attributes:
        date_column: Date or time column name
        period: Seasonality period
        K: Number of Fourier pairs
        prefix: Column name prefix
        feature_names: Names of created features
        reference_date: Reference date from training data for consistent features
    """

    date_column: str
    period: float
    K: int
    prefix: str
    feature_names: List[str]
    reference_date: object = None  # pd.Timestamp or None

    def _get_time_index(self, data: pd.DataFrame) -> pd.Series:
        """
        Compute numeric time index relative to the stored reference date.

        Uses the training data's minimum date as the reference point so that
        Fourier features for the same calendar date are identical in train
        and test sets.
        """
        col = self.date_column

        if pd.api.types.is_datetime64_any_dtype(data[col]):
            ref = self.reference_date if self.reference_date is not None else data[col].min()
            time_idx = (data[col] - ref).dt.total_seconds() / (24 * 3600)
        elif pd.api.types.is_numeric_dtype(data[col]):
            time_idx = data[col]
        else:
            dates = pd.to_datetime(data[col])
            ref = self.reference_date if self.reference_date is not None else dates.min()
            time_idx = (dates - ref).dt.total_seconds() / (24 * 3600)

        return time_idx

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Add Fourier features.

        Args:
            data: Data to transform

        Returns:
            DataFrame with Fourier features added
        """
        result = data.copy()

        # F-021: feature_names is non-empty only when self.date_column was
        # present at prep() time. If it was recorded then but is missing now,
        # silently returning zero Fourier features causes a strict-prep /
        # silent-bake asymmetry and train/serve skew -- fail loudly instead.
        if len(self.feature_names) > 0 and self.date_column not in result.columns:
            raise ValueError(
                f"Column '{self.date_column}' not found in data at bake time. "
                f"step_fourier was prepared with this column present; it must "
                f"also be present when applying the recipe to new data."
            )

        # If the column was never recorded at prep (feature_names empty), there
        # is nothing to add -- preserve the original no-op for that case.
        if self.date_column not in result.columns or len(self.feature_names) == 0:
            return result

        time_idx = self._get_time_index(result)

        # Create Fourier features manually (always use manual for consistency)
        period_label = (
            str(int(self.period)) if self.period == int(self.period) else f"{self.period:.1f}"
        )
        for k in range(1, self.K + 1):
            sin_name = f"{self.prefix}p{period_label}_k{k}_sin"
            cos_name = f"{self.prefix}p{period_label}_k{k}_cos"
            result[sin_name] = self._create_fourier_term(time_idx, k, "sin")
            result[cos_name] = self._create_fourier_term(time_idx, k, "cos")

        return result

    def _create_fourier_term(self, time_idx: pd.Series, k: int, term_type: str) -> pd.Series:
        """
        Create Fourier term manually.

        Args:
            time_idx: Numeric time index
            k: Fourier order
            term_type: 'sin' or 'cos'

        Returns:
            Fourier feature series
        """
        freq = 2 * np.pi * k / self.period

        if term_type == "sin":
            return np.sin(freq * time_idx)
        else:
            return np.cos(freq * time_idx)


@dataclass
class StepTimeseriesSignature:
    """
    Extract comprehensive time-based features from dates.

    Creates a wide range of time-based features including:
    - Hour, minute, second
    - Day, day of week, day of year
    - Week, month, quarter, year
    - Weekend/weekday indicators
    - Month/quarter start/end indicators

    Attributes:
        date_column: Column containing dates. Can be a string or list of strings (first element is used).
        features: List of features to extract (None = all)
        prefix: Prefix for created columns (default: '')
    """

    date_column: Union[str, List[str]]
    features: Optional[List[str]] = None
    prefix: str = ""

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepTimeseriesSignature":
        """
        Prepare timeseries signature extraction.

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepTimeseriesSignature ready to extract features
        """
        # Normalize date_column to string
        if isinstance(self.date_column, list):
            if len(self.date_column) == 0:
                raise ValueError("date_column list cannot be empty")
            date_col = self.date_column[0]  # Take first element
        else:
            date_col = self.date_column

        if date_col not in data.columns:
            return PreparedStepTimeseriesSignature(
                date_column=date_col,
                features=self.features or [],
                prefix=self.prefix,
                feature_names=[],
            )

        # Default feature set
        if self.features is None:
            available_features = [
                "year",
                "month",
                "day",
                "hour",
                "minute",
                "second",
                "quarter",
                "day_of_week",
                "day_of_year",
                "week_of_year",
                "is_weekend",
                "is_month_start",
                "is_month_end",
                "is_quarter_start",
                "is_quarter_end",
                "is_year_start",
                "is_year_end",
            ]
        else:
            available_features = self.features

        # Generate feature names
        feature_names = [f"{self.prefix}{feat}" for feat in available_features]

        return PreparedStepTimeseriesSignature(
            date_column=date_col,
            features=available_features,
            prefix=self.prefix,
            feature_names=feature_names,
        )


@dataclass
class PreparedStepTimeseriesSignature:
    """
    Fitted timeseries signature extractor.

    Attributes:
        date_column: Date column name
        features: Features to extract
        prefix: Column name prefix
        feature_names: Names of created features
    """

    date_column: str
    features: List[str]
    prefix: str
    feature_names: List[str]

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract timeseries signature features.

        Args:
            data: Data to transform

        Returns:
            DataFrame with time features added
        """
        result = data.copy()

        if self.date_column not in result.columns or len(self.features) == 0:
            return result

        # Convert to datetime
        if not pd.api.types.is_datetime64_any_dtype(result[self.date_column]):
            dates = pd.to_datetime(result[self.date_column])
        else:
            dates = result[self.date_column]

        # Use manual extraction directly (pytimetk can hang on some systems)
        for i, feature in enumerate(self.features):
            feature_name = self.feature_names[i]
            result[feature_name] = self._extract_feature(dates, feature)

        return result

    def _extract_feature(self, dates: pd.Series, feature: str) -> pd.Series:
        """
        Manually extract a time feature.

        Args:
            dates: Series of dates
            feature: Feature name to extract

        Returns:
            Extracted feature series
        """
        if feature == "year":
            return dates.dt.year
        elif feature == "month":
            return dates.dt.month
        elif feature == "day":
            return dates.dt.day
        elif feature == "hour":
            return dates.dt.hour
        elif feature == "minute":
            return dates.dt.minute
        elif feature == "second":
            return dates.dt.second
        elif feature == "quarter":
            return dates.dt.quarter
        elif feature == "day_of_week":
            return dates.dt.dayofweek
        elif feature == "day_of_year":
            return dates.dt.dayofyear
        elif feature == "week_of_year":
            return dates.dt.isocalendar().week
        elif feature == "is_weekend":
            return (dates.dt.dayofweek >= 5).astype(int)
        elif feature == "is_month_start":
            return dates.dt.is_month_start.astype(int)
        elif feature == "is_month_end":
            return dates.dt.is_month_end.astype(int)
        elif feature == "is_quarter_start":
            return dates.dt.is_quarter_start.astype(int)
        elif feature == "is_quarter_end":
            return dates.dt.is_quarter_end.astype(int)
        elif feature == "is_year_start":
            return dates.dt.is_year_start.astype(int)
        elif feature == "is_year_end":
            return dates.dt.is_year_end.astype(int)
        else:
            # Default: zeros
            return pd.Series(0, index=dates.index)


@dataclass
class StepLead:
    """
    Create lead (future) features.

    WARNING: step_lead() uses future values which causes data leakage in most
    forecasting scenarios. Only use when computing targets for supervised learning
    (e.g., creating a "next-step" target column), and ensure proper train/test
    splitting so that lead values from the test set never leak into training.

    Creates features that look ahead in time, useful for prediction tasks
    where future information is being predicted.

    Attributes:
        columns: Columns to create leads for (selector function, column names, or None for all_numeric_predictors())
        leads: List of lead periods (e.g., [1, 2, 7] for 1-step, 2-step, 7-step ahead)
        prefix: Prefix for created columns (default: 'lead_')
        group_by: Optional panel/group identifier column(s). When given, leads
            are computed within each group so the look-ahead resets at each
            series boundary (no cross-series leakage on stacked panel data).
            Default None reproduces the original behavior exactly.
    """

    columns: Union[None, str, List[str], Callable[[pd.DataFrame], List[str]]] = None
    leads: List[int] = None
    prefix: str = "lead_"
    group_by: Optional[Union[str, List[str]]] = None

    def __post_init__(self):
        if self.leads is None:
            self.leads = [1]

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepLead":
        """
        Prepare lead feature creation.

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepLead ready to create features
        """
        _warn_if_unsorted(data, "step_lead", self.group_by)

        # Use resolve_selector for consistent column selection
        cols = resolve_step_columns(self.columns, data)

        # Generate feature names
        feature_names = []
        for col in cols:
            for lead in self.leads:
                feature_names.append(f"{self.prefix}{col}_lead_{lead}")

        return PreparedStepLead(
            columns=cols,
            leads=self.leads,
            prefix=self.prefix,
            feature_names=feature_names,
            group_by=self.group_by,
        )


@dataclass
class PreparedStepLead:
    """
    Fitted lead feature creator.

    Attributes:
        columns: Columns to lead
        leads: Lead periods
        prefix: Column name prefix
        feature_names: Names of created features
        group_by: Panel/group identifier column(s), or None for single series
    """

    columns: List[str]
    leads: List[int]
    prefix: str
    feature_names: List[str]
    group_by: Optional[Union[str, List[str]]] = None

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Create lead features.

        Args:
            data: Data to transform

        Returns:
            DataFrame with lead features added
        """
        # F-021: fail loudly instead of silently skipping a column that was
        # present at prep() but is missing at bake/forge time.
        missing = [c for c in self.columns if c not in data.columns]
        if missing:
            raise ValueError(
                f"Column(s) {missing} not found in data at bake time. "
                f"step_lead was prepared with these columns present; they "
                f"must also be present when applying the recipe to new data."
            )

        result = data.copy()

        for col in self.columns:
            if col not in result.columns:
                continue

            for lead in self.leads:
                feature_name = f"{self.prefix}{col}_lead_{lead}"
                # Use pandas shift directly (negative shift = look ahead)
                result[feature_name] = grouped_transform(
                    result, col, lambda s, _lead=lead: s.shift(-_lead), self.group_by
                )

        return result


@dataclass
class StepEwm:
    """
    Create exponentially weighted moving (EWM) features.

    Computes exponentially weighted statistics, giving more weight to recent
    observations. Useful for capturing trends and momentum.

    Attributes:
        columns: Columns to compute EWM for (selector function, column names, or None for all_numeric_predictors())
        span: Span for exponential weighting (smaller = more weight on recent)
        statistics: Statistics to compute ('mean', 'std', 'var')
        prefix: Prefix for created columns (default: 'ewm_')
        exclude_current: If True, shift EWM values by 1 to prevent data leakage (default: True)
        group_by: Optional panel/group identifier column(s). When given, EWM
            statistics are computed within each group so the weighting resets at
            each series boundary (no cross-series leakage on stacked panel
            data). The exclude_current shift(1) is applied within each group.
            Default None reproduces the original behavior exactly.
    """

    columns: Union[None, str, List[str], Callable[[pd.DataFrame], List[str]]] = None
    span: int = 10
    statistics: List[str] = None
    prefix: str = "ewm_"
    exclude_current: bool = True
    group_by: Optional[Union[str, List[str]]] = None

    def __post_init__(self):
        if self.statistics is None:
            self.statistics = ["mean"]

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepEwm":
        """
        Prepare EWM feature creation.

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepEwm ready to create features
        """
        _warn_if_unsorted(data, "step_ewm", self.group_by)

        # F-020: validate requested stats up front. Without this, an unknown
        # stat (e.g. a typo in a tuning grid) silently fell through to the
        # ewm.mean() default in _compute_ewm() and was emitted under a
        # MISLABELED column name (e.g. "ewm_x_median_10" holding a mean).
        # Fail fast at prep() instead of returning a wrong value.
        invalid_stats = [s for s in self.statistics if s not in PreparedStepEwm.SUPPORTED_STATS]
        if invalid_stats:
            raise ValueError(
                f"Unsupported EWM stat(s): {invalid_stats}. "
                f"Supported stats: {sorted(PreparedStepEwm.SUPPORTED_STATS)}"
            )

        # Use resolve_selector for consistent column selection. Excludes the
        # group_by identifier column(s) from the DEFAULT selection -- they
        # identify series, they are not signals to compute EWM stats on.
        cols = resolve_step_columns_excluding_group(self.columns, data, self.group_by)

        # Generate feature names
        feature_names = []
        for col in cols:
            for stat in self.statistics:
                feature_names.append(f"{self.prefix}{col}_{stat}_{self.span}")

        return PreparedStepEwm(
            columns=cols,
            span=self.span,
            statistics=self.statistics,
            prefix=self.prefix,
            feature_names=feature_names,
            exclude_current=self.exclude_current,
            group_by=self.group_by,
        )


@dataclass
class PreparedStepEwm:
    """
    Fitted EWM feature creator.

    Attributes:
        columns: Columns to compute EWM for
        span: EWM span
        statistics: Statistics to compute
        prefix: Column name prefix
        feature_names: Names of created features
        exclude_current: If True, shift EWM values by 1 to prevent data leakage
        group_by: Panel/group identifier column(s), or None for single series
    """

    # F-020: single source of truth for the EWM statistics _compute_ewm can
    # produce. StepEwm.prep() validates against this set so an unknown stat
    # raises instead of silently emitting a mean under a mislabeled column.
    SUPPORTED_STATS: ClassVar[FrozenSet[str]] = frozenset({"mean", "std", "var"})

    columns: List[str]
    span: int
    statistics: List[str]
    prefix: str
    feature_names: List[str]
    exclude_current: bool = True
    group_by: Optional[Union[str, List[str]]] = None

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Create EWM features.

        Args:
            data: Data to transform

        Returns:
            DataFrame with EWM features added
        """
        # F-021: fail loudly instead of silently skipping a column that was
        # present at prep() but is missing at bake/forge time.
        missing = [c for c in self.columns if c not in data.columns]
        if missing:
            raise ValueError(
                f"Column(s) {missing} not found in data at bake time. "
                f"step_ewm was prepared with these columns present; they "
                f"must also be present when applying the recipe to new data."
            )

        result = data.copy()

        def _make_op(stat):
            """Build a per-series EWM op so weighting (and the exclude_current
            shift) resets per group when group_by is set."""

            def _op(series: pd.Series) -> pd.Series:
                ewm_values = self._compute_ewm(series, stat)
                # Shift by 1 to prevent leakage (exclude current observation)
                if self.exclude_current:
                    ewm_values = ewm_values.shift(1)
                return ewm_values

            return _op

        for col in self.columns:
            if col not in result.columns:
                continue

            for stat in self.statistics:
                feature_name = f"{self.prefix}{col}_{stat}_{self.span}"
                result[feature_name] = grouped_transform(result, col, _make_op(stat), self.group_by)

        return result

    def _compute_ewm(self, series: pd.Series, stat: str) -> pd.Series:
        """
        Manually compute EWM statistic.

        Args:
            series: Series to compute EWM for
            stat: Statistic to compute

        Returns:
            EWM feature series
        """
        ewm = series.ewm(span=self.span)

        if stat == "mean":
            return ewm.mean()
        elif stat == "std":
            return ewm.std()
        elif stat == "var":
            return ewm.var()
        else:
            # F-020: never silently fall back to mean under a mislabeled name.
            # StepEwm.prep() already guards this; raise here too as
            # defense-in-depth for directly-constructed PreparedStepEwm.
            raise ValueError(
                f"Unsupported EWM stat: {stat!r}. "
                f"Supported stats: {sorted(self.SUPPORTED_STATS)}"
            )


@dataclass
class StepExpanding:
    """
    Create expanding window features.

    Computes cumulative statistics from the start of the series to each point.
    Useful for computing running totals, cumulative averages, etc.

    Attributes:
        columns: Columns to compute expanding stats for (selector function, column names, or None for all_numeric_predictors())
        statistics: Statistics to compute ('mean', 'std', 'sum', 'min', 'max')
        prefix: Prefix for created columns (default: 'expanding_')
        min_periods: Minimum periods required (default: 1)
        exclude_current: If True (default), exclude current observation from calculation
            to prevent data leakage. Equivalent to closed='left' in rolling windows.
        group_by: Optional panel/group identifier column(s). When given,
            expanding statistics are computed within each group so the running
            window resets at each series boundary (no cross-series leakage on
            stacked panel data). The exclude_current shift(1) is applied within
            each group. Default None reproduces the original behavior exactly.
    """

    columns: Union[None, str, List[str], Callable[[pd.DataFrame], List[str]]] = None
    statistics: List[str] = None
    prefix: str = "expanding_"
    min_periods: int = 1
    exclude_current: bool = True
    group_by: Optional[Union[str, List[str]]] = None

    def __post_init__(self):
        if self.statistics is None:
            self.statistics = ["mean"]

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepExpanding":
        """
        Prepare expanding window feature creation.

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepExpanding ready to create features
        """
        _warn_if_unsorted(data, "step_expanding", self.group_by)

        # F-020 (see StepRolling/StepEwm): validate up front so a typo fails
        # fast at prep() rather than silently computing the MEAN under the
        # requested (wrong) column name -- the bake() branch below has no
        # else-case error, it just falls back to mean().
        invalid_stats = [
            s for s in self.statistics if s not in PreparedStepExpanding.SUPPORTED_STATS
        ]
        if invalid_stats:
            raise ValueError(
                f"Unsupported expanding stat(s): {invalid_stats}. "
                f"Supported stats: {sorted(PreparedStepExpanding.SUPPORTED_STATS)}"
            )

        # Use resolve_selector for consistent column selection. Excludes the
        # group_by identifier column(s) from the DEFAULT selection -- they
        # identify series, they are not signals to compute expanding stats on.
        cols = resolve_step_columns_excluding_group(self.columns, data, self.group_by)

        # Generate feature names
        feature_names = []
        for col in cols:
            for stat in self.statistics:
                feature_names.append(f"{self.prefix}{col}_{stat}")

        return PreparedStepExpanding(
            columns=cols,
            statistics=self.statistics,
            prefix=self.prefix,
            min_periods=self.min_periods,
            exclude_current=self.exclude_current,
            feature_names=feature_names,
            group_by=self.group_by,
        )


@dataclass
class PreparedStepExpanding:
    """
    Fitted expanding window feature creator.

    Attributes:
        columns: Columns to compute expanding stats for
        statistics: Statistics to compute
        prefix: Column name prefix
        min_periods: Minimum periods
        exclude_current: If True, exclude current observation from calculation
        feature_names: Names of created features
        group_by: Panel/group identifier column(s), or None for single series
    """

    columns: List[str]
    statistics: List[str]
    prefix: str
    min_periods: int
    exclude_current: bool
    feature_names: List[str]
    group_by: Optional[Union[str, List[str]]] = None

    SUPPORTED_STATS: ClassVar[FrozenSet[str]] = frozenset(
        {"mean", "std", "var", "sum", "min", "max"}
    )

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Create expanding window features.

        Args:
            data: Data to transform

        Returns:
            DataFrame with expanding features added
        """
        # F-021: fail loudly instead of silently skipping a column that was
        # present at prep() but is missing at bake/forge time.
        missing = [c for c in self.columns if c not in data.columns]
        if missing:
            raise ValueError(
                f"Column(s) {missing} not found in data at bake time. "
                f"step_expanding was prepared with these columns present; "
                f"they must also be present when applying the recipe to new data."
            )

        result = data.copy()

        for col in self.columns:
            if col not in result.columns:
                continue

            for stat in self.statistics:
                feature_name = f"{self.prefix}{col}_{stat}"
                # Use pandas expanding directly (more reliable than pytimetk for this)
                result[feature_name] = grouped_transform(
                    result,
                    col,
                    lambda s, _stat=stat: self._compute_expanding(s, _stat),
                    self.group_by,
                )

        return result

    def _compute_expanding(self, series: pd.Series, stat: str) -> pd.Series:
        """
        Manually compute expanding statistic.

        Args:
            series: Series to compute expanding stats for
            stat: Statistic to compute

        Returns:
            Expanding feature series
        """
        expanding = series.expanding(min_periods=self.min_periods)

        if stat == "mean":
            result = expanding.mean()
        elif stat == "std":
            result = expanding.std()
        elif stat == "var":
            result = expanding.var()
        elif stat == "sum":
            result = expanding.sum()
        elif stat == "min":
            result = expanding.min()
        elif stat == "max":
            result = expanding.max()
        else:
            # F-020: never silently fall back to mean under a mislabeled name.
            # prep() already guards this; raise here too as defense-in-depth
            # for a directly-constructed PreparedStepExpanding.
            raise ValueError(
                f"Unsupported expanding stat: {stat!r}. "
                f"Supported stats: {sorted(self.SUPPORTED_STATS)}"
            )

        # If exclude_current=True, shift by 1 so current observation is not included
        # This prevents data leakage (similar to closed='left' in rolling windows)
        if self.exclude_current:
            result = result.shift(1)

        return result
