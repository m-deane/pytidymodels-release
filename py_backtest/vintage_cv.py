"""
Vintage cross-validation with data vintages for backtesting.

Provides VintageCV class for creating multiple train/test folds with
vintage-aware data selection that simulates production forecasting conditions.
"""

import warnings
from typing import Callable, List, Optional, Union

import pandas as pd
import numpy as np

from py_rsample.period_parser import parse_period
from py_backtest.vintage_split import (
    VintageRSplit,
    VintageSplit,
    validate_future_predictors,
    validate_known_in_advance,
)
from py_backtest.vintage_utils import (
    validate_vintage_data,
    _normalize_group_by,
    _resolve_date_column,
    _resolve_renamed_arg,
)


class VintageCV:
    """
    Vintage cross-validation with point-in-time data.

    Creates multiple chronological train/test splits for backtesting with
    data vintages. Each fold uses only data available at that point in time,
    simulating production forecasting conditions where data gets revised.

    Attributes:
        data: Original vintage DataFrame
        as_of_col: Name of vintage date column
        date_col: Name of observation date column
        initial: Initial training period size
        assess: Assessment (test) period size
        skip: Gap between consecutive folds
        lag: Gap between train and test (forecast horizon)
        expanding: Whether to use an expanding window (True) or rolling window (False)
        vintage_selection: Strategy for selecting vintages
        future_predictors: Treatment of test keys with no revision published by
            the forecast date: ``"unavailable"`` (default), ``"first_release"``,
            ``"persistence"`` or a callable ``fill(train_frame, test_keys)``.
            Strict mode (``"unavailable"``) blanks every column outside the key,
            as-of and outcome columns, including calendar features and a group
            label when ``group_by`` is unset. See ``__init__`` for the details.
        splits: List of VintageRSplit objects

    Example:
        >>> vintage_cv = VintageCV(
        ...     data=margins_with_vintages,
        ...     as_of_col="as_of_date",
        ...     date_column="date",
        ...     initial="2 years",
        ...     assess="3 months",
        ...     skip="1 month",
        ...     lag="1 week",
        ...     vintage_selection="latest"
        ... )
        >>> for split in vintage_cv:
        ...     train = split.training()  # Uses vintage data
        ...     test = split.testing()    # Uses final data
    """

    def __init__(
        self,
        data: pd.DataFrame,
        as_of_col: str,
        date_column: Optional[str] = None,
        initial: Union[str, int, pd.Timedelta] = None,
        assess: Union[str, int, pd.Timedelta] = None,
        skip: Union[str, int, pd.Timedelta] = 0,
        lag: Union[str, int, pd.Timedelta] = 0,
        vintage_selection: str = "latest",
        slice_limit: int = None,
        expanding: bool = False,
        outcome_col: Optional[str] = None,
        group_col: Optional[Union[str, List[str]]] = None,
        *,
        date_col: Optional[str] = None,
        group_by: Optional[Union[str, List[str]]] = None,
        future_predictors: Union[str, Callable] = "unavailable",
        known_in_advance: Optional[Union[str, List[str]]] = None,
        step: Optional[Union[str, int, pd.Timedelta]] = None,
    ):
        """
        Initialize vintage cross-validation.

        Args:
            data: DataFrame with vintage data (must have as_of_col and date_column)
            as_of_col: Name of vintage date column (when snapshot was taken)
            date_column: Name of observation date column (what data refers to).
                Canonical kwarg.
            initial: Initial training period size
                - int: Number of unique observation dates
                - str: Period like "2 years"
                - Timedelta: pandas Timedelta
            assess: Assessment (test) period size
            skip: Gap between consecutive folds (default 0 = no gap)
            lag: Gap between train and test (forecast horizon)
            vintage_selection: Strategy for selecting vintage
                - "latest": Use most recent vintage available at forecast time
                - "exact": Use exact vintage date match
            slice_limit: Maximum number of folds to create (default None = all folds)
            expanding: If True, use an expanding training window — the window start
                stays fixed at index 0 and only the end advances each fold, matching
                the semantics of ``py_rsample.time_series_cv(cumulative=True)``.
                If False (default), use a rolling window where both start and end
                advance by the fold stride (``step``, or ``skip + assess`` when
                ``step`` is ``None``) each fold.
            outcome_col: Name of the outcome/target column. When provided, each
                fold's ``testing()`` returns the outcome from the FINAL (realized)
                revision while all predictor columns come from the point-in-time
                (as-of) vintage, preventing point-in-time predictor leakage
                (R-011). When ``None`` (default), ``testing()`` falls back to the
                historical final-revision behaviour for backward compatibility.
            group_col: Optional panel/series identifier column(s) (e.g. "region",
                or ["region", "product"]). Vintage panel/multi-series data has
                multiple groups sharing the same observation dates AND as_of
                dates. Without ``group_col``, every date-based vintage-selection
                groupby in ``training()``/``testing()`` groups by date alone and
                would collapse all other groups down to whichever one wins the
                (possibly tied) idxmax/idxmin per date. That case raises
                ``ValueError`` (the message names ``group_col``). Pass
                ``group_col`` so each fold's vintage selection is computed per
                (group, date) instead. A single series with several revisions
                of the same date (distinct as-of values) is not a panel and
                does not raise.
            date_col: Deprecated alias for ``date_column``. Emits
                :class:`DeprecationWarning` when used.
            group_by: Deprecated alias for ``group_col``. Emits
                :class:`DeprecationWarning` when used.
            future_predictors: how each fold's ``testing()`` treats test keys
                (group + date) with no revision published by the forecast
                date. Four settings:

                - ``"unavailable"`` (default): strictly point-in-time. Every
                  column outside the key, as-of and outcome columns is set to
                  NaN, including calendar features (e.g. ``month``) and a
                  group label when ``group_by`` is unset.
                - ``"first_release"``: fills them with their first release,
                  which is published after the forecast date (NOT
                  point-in-time). Each fold's ``testing()`` emits a
                  ``FutureWarning`` when that fallback fires (once per
                  ``VintageCV``).
                - ``"persistence"``: each blanked column takes the last
                  non-null value in the fold's training frame, per
                  ``group_by`` group when set (whole frame when unset).
                - a callable ``fill(train_frame, test_keys)``: receives the
                  fold's ``training()`` frame and a DataFrame of only the
                  blanked keys' key columns, and returns those keys with any
                  subset of the blanked columns. Output with extra, missing
                  or duplicated keys, the outcome or as-of column, or a column
                  not in the data raises ``ValueError``.

                Fill modes touch only keys strict mode blanks; keys with a
                revision published by the forecast date are never overwritten,
                and the test target, as-of column and post-vintage revisions
                are never passed to a callable. ``"persistence"`` and callable
                fills require ``outcome_col`` (``ValueError`` otherwise), so the
                test target can never be overwritten by a fill.

                Migration (planned 1.2.0, applied here without
                a package version bump): the default flipped from
                ``"first_release"`` to ``"unavailable"``. Pass
                ``future_predictors="first_release"`` to keep the previous
                behaviour.
            known_in_advance: predictor columns whose future values are known
                at forecast time (calendar features such as ``month``, holiday
                flags, scheduled inputs). Every fold leaves them out of the
                blanking/filling above, so test keys keep their first-release
                value. Default ``None`` (nothing exempt). See
                :class:`~py_backtest.vintage_split.VintageSplit`.
            step: keyword-only origin stride, the number of unique observation
                dates by which the training end advances between consecutive
                folds. Accepts an int, a period string such as ``"1 month"``, or a
                ``pd.Timedelta``, parsed exactly like ``assess`` and ``skip``.
                Default ``None`` keeps the legacy stride ``skip + assess``, so
                existing calls produce the same folds. With ``expanding=False``
                the window start and end both advance by ``step``; with
                ``expanding=True`` only the end advances. ``slice_limit`` still
                truncates after the folds are built. ``step`` replaces ``skip``
                as the stride control, so a nonzero ``skip`` together with
                ``step`` raises ``ValueError``. This is VintageCV's own stride,
                not a thinning of slices after ``skip``. When ``step < assess``
                the test windows of neighbouring folds overlap and the fold
                scores are correlated; fold-level paired tests such as
                ``BacktestResults.test_model_significance`` then become
                anti-conservative, so prefer the per-prediction
                ``BacktestResults.diebold_mariano_test`` (Diebold-Mariano with
                the Harvey-Leybourne-Newbold correction). The resolved stride is
                stored on ``self.step``.

        Raises:
            ValueError: If parameters are invalid (including a resolved
                ``step`` below 1, or ``step`` combined with a nonzero ``skip``),
                data structure is wrong, a
                ``group_col`` column is not present in ``data``, or the frame is
                a panel (multiple rows share an observation date and as-of
                vintage) and ``group_col`` is missing.
            TypeError: If both ``date_column`` and ``date_col`` (or both
                ``group_col`` and ``group_by``) are supplied, or if no date
                column is supplied.
        """
        # NB-F1: accept `date_col` as a deprecated alias for `date_column`, and
        # `group_by` as a deprecated alias for `group_col`.
        date_column = _resolve_date_column("VintageCV()", date_column, date_col, required=False)
        group_by = _resolve_renamed_arg("VintageCV()", "group_col", group_col, "group_by", group_by)
        if date_column is None:
            raise TypeError("VintageCV() missing required argument: 'date_column'")
        if initial is None:
            raise TypeError("VintageCV() missing required argument: 'initial'")
        if assess is None:
            raise TypeError("VintageCV() missing required argument: 'assess'")

        # Bind to the historical attribute name (`date_col`) so the rest of the
        # class body (and any downstream integrators that read cv.date_col) is
        # unaffected. External callers should use the `.date_col` attribute as
        # before, or the equivalent `.date_column` alias (see property below).
        date_col = date_column  # local var for rest of this method
        self.data = data
        self.as_of_col = as_of_col
        self.date_col = date_col
        self.vintage_selection = vintage_selection
        self.slice_limit = slice_limit
        self.expanding = expanding
        self.outcome_col = outcome_col
        self.group_by = group_by
        self.future_predictors = validate_future_predictors(future_predictors, outcome_col)
        # Predictor columns exempt from blanking/filling in every fold (see
        # VintageSplit.known_in_advance); validated once here.
        self.known_in_advance = validate_known_in_advance(
            known_in_advance,
            date_column=self.date_col,
            as_of_col=as_of_col,
            outcome_col=outcome_col,
            group_col=group_by,
            data_columns=data.columns,
        )
        # One-shot flag shared by every fold: the first_release FutureWarning
        # fires once per VintageCV, not once per fold.
        self._fr_warn_state = {"warned": False}

        # Validate vintage data structure
        validate_vintage_data(data, as_of_col, date_column=date_col)

        # Validate group_by columns exist (catches typos before every fold's
        # training()/testing() silently falls back to date-only grouping).
        _group_cols = _normalize_group_by(group_by)
        if _group_cols:
            missing = [c for c in _group_cols if c not in data.columns]
            if missing:
                raise ValueError(
                    f"group_col column(s) {missing} not found in data. "
                    f"Available columns: {list(data.columns)}"
                )
        elif (
            as_of_col in data.columns
            and data.groupby([date_col, as_of_col], sort=False).size().gt(1).any()
        ):
            # Revisions of a single series share a date across as_of values;
            # that is normal vintage history. Multiple rows with the SAME
            # (date, as_of) pair mean a panel that would collapse without group_by.
            raise ValueError(
                "VintageCV: data has multiple rows for the same observation "
                "date and as-of vintage, and group_col (formerly group_by) is missing. Vintage "
                "selection would collapse the panel to one row per date "
                "(whichever group wins idxmax/idxmin). Pass group_col= for "
                "panel / multi-series data."
            )

        # Validate outcome_col exists. A misspelled name would otherwise be
        # accepted and silently drop the outcome overlay in testing().
        if outcome_col is not None and outcome_col not in data.columns:
            raise ValueError(
                f"outcome_col {outcome_col!r} not found in data. "
                f"Available columns: {list(data.columns)}"
            )

        # Get unique observation dates for period parsing
        unique_dates = data[date_col].drop_duplicates().sort_values().reset_index(drop=True)
        date_data = pd.DataFrame({date_col: unique_dates})

        # Parse periods to counts of unique observation dates
        self.initial = parse_period(initial, date_data, date_col)
        self.assess = parse_period(assess, date_data, date_col)
        self.skip = parse_period(skip, date_data, date_col)
        self.lag = parse_period(lag, date_data, date_col)

        # Validate parameters
        if self.initial < 1:
            raise ValueError(f"initial must be at least 1, got {self.initial}")
        if self.assess < 1:
            raise ValueError(f"assess must be at least 1, got {self.assess}")
        if self.skip < 0:
            raise ValueError(f"skip must be non-negative, got {self.skip}")
        if self.lag < 0:
            raise ValueError(f"lag must be non-negative, got {self.lag}")
        if step is None:
            self.step = self.skip + self.assess
        else:
            self.step = parse_period(step, date_data, date_col)
            if self.step < 1:
                raise ValueError(f"step must be at least 1, got {self.step}")
            if self.skip != 0:
                raise ValueError(
                    f"step={step!r} and skip={skip!r} cannot both be set: step is the "
                    "fold stride and replaces skip. Pass step alone (skip must be 0)."
                )

        # Store unique dates for split creation
        self.unique_dates = unique_dates.values

        # Create splits
        self.splits = self._create_splits()

    def _create_splits(self) -> List[VintageRSplit]:
        """
        Create all vintage-aware train/test splits.

        Returns:
            List of VintageRSplit objects
        """
        n_dates = len(self.unique_dates)
        splits = []

        # Starting position for first training set end
        train_end_idx = self.initial

        # When expanding=True the window start is pinned at 0; when False
        # (rolling) both start and end advance together each fold.
        train_start_idx = 0  # always 0 for expanding; advances for rolling

        # Counter for split IDs
        fold_num = 1

        while True:
            # Calculate test start and end indices
            test_start_idx = train_end_idx + self.lag
            test_end_idx = test_start_idx + self.assess

            # Check if we have enough data for the test set
            if test_end_idx > n_dates:
                break

            # Get actual dates for this fold
            training_start = self.unique_dates[train_start_idx]
            training_end = self.unique_dates[train_end_idx - 1]
            test_start = self.unique_dates[test_start_idx]
            test_end = self.unique_dates[test_end_idx - 1]

            # Vintage date is the training end date (last date we have data for)
            # This simulates forecasting on training_end, using data available at that time
            vintage_date = pd.Timestamp(training_end)

            # Create dummy indices (actual data selection happens in VintageRSplit)
            # We use empty arrays since VintageRSplit uses date ranges instead
            train_indices = np.array([])
            test_indices = np.array([])

            # Create vintage split
            split = VintageSplit(
                data=self.data,
                in_id=train_indices,
                out_id=test_indices,
                id=f"Vintage{fold_num:03d}",
                vintage_date=vintage_date,
                training_start=pd.Timestamp(training_start),
                training_end=pd.Timestamp(training_end),
                test_start=pd.Timestamp(test_start),
                test_end=pd.Timestamp(test_end),
                as_of_col=self.as_of_col,
                date_col=self.date_col,
                vintage_selection=self.vintage_selection,
                outcome_col=self.outcome_col,
                group_by=self.group_by,
                future_predictors=self.future_predictors,
                known_in_advance=self.known_in_advance,
                _warn_state=self._fr_warn_state,
            )

            splits.append(VintageRSplit(split))

            # Move to next fold.
            # Expanding window: keep train_start_idx at 0, only advance the end.
            # Rolling window: advance both start and end by the same stride.
            train_end_idx += self.step
            if not self.expanding:
                train_start_idx += self.step
            fold_num += 1

        if len(splits) == 0:
            min_required = self.initial + self.lag + self.assess
            raise ValueError(
                f"Not enough data to create any splits. "
                f"Need at least {min_required} unique observation dates, "
                f"have {n_dates} unique dates"
            )

        # Limit number of splits if requested
        if self.slice_limit is not None:
            splits = splits[: self.slice_limit]

        return splits

    @property
    def date_column(self):
        """Canonical alias for :attr:`date_col` (matches the constructor param)."""
        return self.date_col

    @date_column.setter
    def date_column(self, value):
        self.date_col = value

    @property
    def group_col(self):
        """Canonical alias for :attr:`group_by` (matches the constructor param)."""
        return self.group_by

    @group_col.setter
    def group_col(self, value):
        self.group_by = value

    def __iter__(self):
        """Iterate over splits"""
        return iter(self.splits)

    def __len__(self):
        """Number of splits"""
        return len(self.splits)

    def __getitem__(self, index):
        """Get split by index"""
        return self.splits[index]

    def __repr__(self):
        """String representation"""
        window = "expanding" if self.expanding else "rolling"
        return (
            f"VintageCV({len(self.splits)} splits, "
            f"initial={self.initial} dates, assess={self.assess} dates, "
            f"lag={self.lag} dates, step={self.step} dates, window={window}, "
            f"vintage_selection='{self.vintage_selection}')"
        )


def vintage_cv(
    data: pd.DataFrame,
    as_of_col: str,
    date_column: Optional[str] = None,
    initial: Union[str, int, pd.Timedelta] = None,
    assess: Union[str, int, pd.Timedelta] = None,
    skip: Union[str, int, pd.Timedelta] = 0,
    lag: Union[str, int, pd.Timedelta] = 0,
    vintage_selection: str = "latest",
    slice_limit: int = None,
    expanding: bool = False,
    outcome_col: Optional[str] = None,
    group_col: Optional[Union[str, List[str]]] = None,
    future_predictors: Union[str, Callable] = "unavailable",
    known_in_advance: Optional[Union[str, List[str]]] = None,
    *,
    date_col: Optional[str] = None,
    group_by: Optional[Union[str, List[str]]] = None,
    step: Optional[Union[str, int, pd.Timedelta]] = None,
) -> VintageCV:
    """
    Create vintage cross-validation splits for backtesting.

    Convenience function that creates VintageCV object with vintage-aware
    train/test splits for point-in-time backtesting.

    Args:
        data: DataFrame with vintage data
        as_of_col: Name of vintage date column
        date_column: Name of observation date column
        initial: Initial training period size
        assess: Assessment (test) period size
        skip: Gap between consecutive folds (default 0)
        lag: Gap between train and test (forecast horizon)
        vintage_selection: Strategy for selecting vintage ("latest" or "exact")
        slice_limit: Maximum number of folds (default None = all folds)
        expanding: If True, use an expanding training window (start fixed at 0);
            if False (default), use a rolling window.  Mirrors the semantics of
            ``py_rsample.time_series_cv(cumulative=...)``.
        outcome_col: Name of the outcome/target column. When provided, each
            fold's ``testing()`` returns the outcome from the final (realized)
            revision while predictors come from the point-in-time vintage,
            preventing point-in-time predictor leakage (R-011).
        group_col: Optional panel/series identifier column(s). Pass this for
            panel/multi-series vintage data (multiple groups sharing the same
            observation dates and as_of dates) so each fold's vintage selection
            is computed per (group, date) instead of collapsing every group
            down to one row per date.
        future_predictors: ``"unavailable"`` (default, strict point-in-time),
            ``"first_release"``, ``"persistence"`` or a callable
            ``fill(train_frame, test_keys)`` (see :class:`VintageCV`). The default
            flipped from ``"first_release"`` (planned 1.2.0 migration).
        known_in_advance: predictor columns whose future values are known at
            forecast time (calendar features, holiday flags, scheduled
            inputs); exempt from blanking/filling (see :class:`VintageCV`).
        date_col: Deprecated alias for ``date_column`` (keyword-only). Emits
            :class:`DeprecationWarning` when used.
        group_by: Deprecated alias for ``group_col`` (keyword-only). Emits
            :class:`DeprecationWarning` when used.
        step: keyword-only origin stride in unique observation dates (int, period
            string or ``pd.Timedelta``). Default ``None`` keeps ``skip + assess``;
            ``step=1`` gives one fold per observation date. Cannot be combined with a
            nonzero ``skip``. See :class:`VintageCV` for the overlap caveat.

    Returns:
        VintageCV object (iterable of VintageRSplit objects)

    Examples:
        >>> # Create vintage CV with 2-year initial, 3-month assessment
        >>> cv = vintage_cv(
        ...     data=margins_with_vintages,
        ...     as_of_col="as_of_date",
        ...     date_column="date",
        ...     initial="2 years",
        ...     assess="3 months",
        ...     lag="1 week"
        ... )
        >>> for split in cv:
        ...     train = split.training()  # Uses vintage data
        ...     test = split.testing()    # Uses final data
        ...     info = split.get_vintage_info()

        >>> # Integer-based with expanding window
        >>> cv = vintage_cv(
        ...     data=vintage_df,
        ...     as_of_col="as_of_date",
        ...     date_column="date",
        ...     initial=100,  # 100 unique dates
        ...     assess=20,    # 20 unique dates
        ...     skip=10,      # Skip 10 dates between folds
        ...     expanding=True,
        ... )
    """
    # Resolve the deprecated aliases here (stacklevel points at the user's call) and
    # forward only the canonical names, so VintageCV never warns a second time (M-2).
    date_column = _resolve_date_column("vintage_cv()", date_column, date_col, required=True)
    group_col = _resolve_renamed_arg("vintage_cv()", "group_col", group_col, "group_by", group_by)
    return VintageCV(
        data=data,
        as_of_col=as_of_col,
        date_column=date_column,
        initial=initial,
        assess=assess,
        skip=skip,
        lag=lag,
        vintage_selection=vintage_selection,
        slice_limit=slice_limit,
        expanding=expanding,
        outcome_col=outcome_col,
        group_col=group_col,
        future_predictors=future_predictors,
        known_in_advance=known_in_advance,
        step=step,
    )
