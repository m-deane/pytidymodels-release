"""
Vintage-aware split classes for backtesting.

Extends py_rsample Split to handle data vintages for point-in-time backtesting.
"""

from dataclasses import dataclass, field
import warnings
from typing import Callable, List, Optional, Union
import numpy as np
import pandas as pd

from py_rsample.split import Split, RSplit
from py_backtest.vintage_utils import (
    select_vintage,
    _normalize_group_by,
    _resolve_date_column,
    _resolve_renamed_arg,
)

# Accepted string values for VintageSplit/VintageCV future_predictors. A
# callable is also accepted (see validate_future_predictors).
FUTURE_PREDICTOR_POLICIES = ("unavailable", "first_release", "persistence")


def validate_future_predictors(value, outcome_col=None):
    """Return ``value`` if it is a valid ``future_predictors`` setting, else raise ValueError.

    ``"persistence"`` and callable fills need ``outcome_col``: without it the
    target column cannot be told apart from a predictor, so the fill would
    overwrite the test target and scoring would use made-up truth.

    Valid settings are the strings ``"unavailable"``, ``"first_release"`` and
    ``"persistence"``, or a callable ``fill(train_frame, test_keys)``.
    """
    if callable(value) or value == "persistence":
        if outcome_col is None:
            raise ValueError(
                'future_predictors="persistence" or a callable requires '
                "outcome_col, so the test target is never overwritten by the fill"
            )
        return value
    if isinstance(value, str) and value in FUTURE_PREDICTOR_POLICIES:
        return value
    raise ValueError(
        'future_predictors must be one of "unavailable", "first_release", '
        '"persistence", or a callable fill(train_frame, test_keys); '
        f"got {value!r}"
    )


def validate_known_in_advance(
    value,
    *,
    date_column=None,
    as_of_col,
    outcome_col=None,
    group_col=None,
    data_columns=None,
    date_col=None,
    group_by=None,
):
    """Return ``value`` normalised to a tuple of column names, else raise ValueError.

    ``known_in_advance`` names predictor columns whose future values are known
    at forecast time (calendar features such as ``month``, holiday flags,
    scheduled or contractual inputs). ``None`` or an empty list means none.
    A bare string is treated as a single column name. The date, as-of,
    outcome and ``group_col`` columns cannot be listed (they are never blanked
    or filled anyway, and the outcome must never be treated as known), and
    every name must be a column of the data when ``data_columns`` is given.
    ``date_col`` and ``group_by`` are deprecated aliases for ``date_column``
    and ``group_col``.
    """
    date_column = _resolve_date_column(
        "validate_known_in_advance()", date_column, date_col, required=True
    )
    group_col = _resolve_renamed_arg(
        "validate_known_in_advance()", "group_col", group_col, "group_by", group_by
    )
    if value is None:
        return ()
    if isinstance(value, str):
        value = [value]
    try:
        cols = tuple(value)
    except TypeError:
        raise ValueError(
            f"known_in_advance must be a column name or a list of column names; got {value!r}"
        ) from None
    if not all(isinstance(c, str) for c in cols):
        raise ValueError(f"known_in_advance must contain column names (str); got {list(cols)!r}")
    if len(set(cols)) != len(cols):
        raise ValueError(f"known_in_advance has duplicated columns: {list(cols)!r}")
    reserved = {
        date_column: "date column",
        as_of_col: "as-of column",
    }
    if outcome_col is not None:
        reserved[outcome_col] = "outcome column"
    for g in _normalize_group_by(group_col) or []:
        reserved[g] = "group_col column"
    bad = [f"{c!r} ({reserved[c]})" for c in cols if c in reserved]
    if bad:
        raise ValueError("known_in_advance must list predictor columns only; got " + ", ".join(bad))
    if data_columns is not None:
        unknown = [c for c in cols if c not in data_columns]
        if unknown:
            raise ValueError(f"known_in_advance columns not in the data: {unknown}")
    return cols


@dataclass(frozen=True)
class VintageSplit(Split):
    """
    Vintage-aware split containing train/test indices with vintage metadata.

    Extends Split to add vintage-specific attributes and methods for
    point-in-time backtesting.

    Attributes:
        data: Original vintage DataFrame
        in_id: Training indices (numpy array)
        out_id: Testing indices (numpy array)
        id: Split identifier string (e.g., "Vintage001")
        vintage_date: Date of data vintage used for training
        training_start: First date in training period
        training_end: Last date in training period
        test_start: First date in test period
        test_end: Last date in test period
        as_of_col: Name of vintage date column
        date_col: Name of observation date column
        vintage_selection: Strategy for selecting vintage ("latest", "exact")
        group_by: Optional panel/series identifier column(s). When set, every
            date-based groupby used to pick a vintage (training's latest-vintage
            selection, testing's final-revision and point-in-time selection)
            groups by (group_by columns + date) instead of by date alone, so
            multi-series panel data does not get collapsed to one row per date.
        future_predictors: How testing() fills predictors for a test key
            (group + date) that has no revision published at or before
            ``vintage_date``. Four settings:

            - ``"unavailable"`` (default): strictly point-in-time. Every
              column outside the key columns, the as-of column and the
              outcome column is set to NaN, including calendar features
              (e.g. a ``month`` column) and a group label when ``group_by``
              is unset. Models must use lagged or vintage-available features.
            - ``"first_release"``: uses the key's first release, which is
              usually published AFTER the forecast date, so it assumes those
              predictors are known in advance (e.g. planned or scenario
              inputs). Emits a ``FutureWarning`` when that fallback fills
              test keys.
            - ``"persistence"``: each blanked column takes the last non-null
              value of that column in this split's ``training()`` frame, per
              ``group_by`` group when ``group_by`` is set (whole frame when
              unset, which also fills a blanked single-series group label).
            - a callable ``fill(train_frame, test_keys)``: ``train_frame`` is
              what ``training()`` returns; ``test_keys`` is a fresh DataFrame
              holding only the key columns (``group_by`` columns plus the date
              column) of the keys that would be blanked. It returns a
              DataFrame with exactly those keys and any subset of the blanked
              columns; columns it leaves out stay NaN. A returned frame with
              extra, missing or duplicated keys, or with the outcome column,
              the as-of column or a column not in the data, raises
              ``ValueError``.

            The fill modes touch only the keys strict mode would blank;
            keys with a revision published by ``vintage_date`` keep their
            published values. The test target, the as-of column and any
            revision published after ``vintage_date`` are never passed to a
            callable. ``"persistence"`` and callable fills require
            ``outcome_col`` (``ValueError`` otherwise), so the test target
            can never be overwritten by a fill.

            Migration (planned 1.2.0, applied without a package version bump):
            the default flipped from ``"first_release"`` to ``"unavailable"``.
            Pass ``future_predictors="first_release"`` to keep the previous
            behaviour.
        known_in_advance: Optional list of predictor column names whose
            future values are known at forecast time -- calendar or
            deterministic features (``month``, ``day_of_week``, holiday
            flags), scheduled or contractual inputs. These columns are exempt
            from the blanking and filling that ``future_predictors`` applies
            to unpublished test keys: each such key keeps the column's value
            from the key's earliest release (its real, recorded value).
            Without this, ``"unavailable"`` sets e.g. ``month`` to NaN and
            ``"persistence"`` copies the training-end month onto every test
            row. Default ``None`` (nothing exempt), so the strict
            point-in-time default is unchanged. Nothing is exempted
            automatically (no dtype guessing): list the columns explicitly,
            and only list columns that genuinely are known in advance, since
            their first release is published after ``vintage_date``. Keys
            with a revision published by ``vintage_date`` are unaffected.
            The date, as-of, outcome and ``group_by`` columns cannot be
            listed (``ValueError``), nor can columns absent from the data. A
            ``future_predictors`` callable never receives these columns to
            fill and must not return them (``ValueError``). Has no effect
            with ``"first_release"``, which already keeps every column's
            first release.

    Example:
        >>> split = VintageSplit(
        ...     data=vintage_df,
        ...     in_id=np.array([0, 1, 2]),
        ...     out_id=np.array([3, 4]),
        ...     id="Vintage001",
        ...     vintage_date=pd.Timestamp("2023-01-15"),
        ...     training_start=pd.Timestamp("2021-01-01"),
        ...     training_end=pd.Timestamp("2023-01-01"),
        ...     test_start=pd.Timestamp("2023-01-08"),
        ...     test_end=pd.Timestamp("2023-04-01"),
        ...     as_of_col="as_of_date",
        ...     date_col="date",
        ...     vintage_selection="latest"
        ... )
    """

    vintage_date: pd.Timestamp
    training_start: pd.Timestamp
    training_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    as_of_col: str
    date_col: str
    vintage_selection: str
    # Name of the outcome/target column. When set, testing() takes the outcome
    # from the FINAL (realized) revision while predictors come from the
    # point-in-time vintage (fixes point-in-time leak R-011). Optional with a
    # default so existing positional/keyword construction stays compatible.
    outcome_col: str = None
    # Optional panel/series identifier column(s) -- see class docstring.
    group_by: Optional[Union[str, List[str]]] = None
    # "unavailable" (default), "first_release", "persistence" or a callable
    # -- see class docstring.
    future_predictors: Union[str, Callable] = "unavailable"
    # Predictor columns exempt from blanking/filling (see class docstring).
    # Normalised to a tuple in __post_init__.
    known_in_advance: Optional[Union[str, List[str]]] = None
    # Shared once-flag for the first_release FutureWarning. VintageCV passes
    # one dict to all its folds so the warning fires once per CV; a
    # standalone split (None) warns on every testing() call.
    _warn_state: Optional[dict] = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        validate_future_predictors(self.future_predictors, self.outcome_col)
        cols = validate_known_in_advance(
            self.known_in_advance,
            date_column=self.date_col,
            as_of_col=self.as_of_col,
            outcome_col=self.outcome_col,
            group_col=self.group_by,
            data_columns=self.data.columns if self.data is not None else None,
        )
        object.__setattr__(self, "known_in_advance", cols)


class VintageRSplit(RSplit):
    """
    Vintage-aware RSplit for extracting training/testing data with correct vintages.

    Extends RSplit to handle vintage selection when accessing training/testing data.
    Training data uses the vintage available at vintage_date, while testing data
    uses the final/latest vintage (for evaluation against actual outcomes).

    Attributes:
        split: Underlying VintageSplit object

    Methods:
        training(): Get training DataFrame using correct vintage
        testing(): Get testing DataFrame using final vintage
        get_vintage_info(): Get metadata about this fold's vintage

    Example:
        >>> rsplit = VintageRSplit(vintage_split)
        >>> train_df = rsplit.training()  # Uses vintage_date vintage
        >>> test_df = rsplit.testing()    # Uses final vintage
        >>> info = rsplit.get_vintage_info()
    """

    def __init__(self, split: VintageSplit):
        """
        Initialize VintageRSplit from a VintageSplit.

        Args:
            split: VintageSplit object containing data and vintage metadata
        """
        if not isinstance(split, VintageSplit):
            raise TypeError(f"VintageRSplit requires VintageSplit object, got {type(split)}")
        super().__init__(split)

    @property
    def split(self) -> VintageSplit:
        """Get the underlying VintageSplit object"""
        return self._split

    def training(self) -> pd.DataFrame:
        """
        Get training data using correct vintage.

        Returns training data where:
        - Observation dates in [training_start, training_end]
        - Using vintage available at vintage_date (simulates point-in-time data)

        Returns:
            DataFrame with training observations using historical vintage
        """
        vsplit = self._split

        # Get data for training period
        training_period_data = vsplit.data[
            (vsplit.data[vsplit.date_col] >= vsplit.training_start)
            & (vsplit.data[vsplit.date_col] <= vsplit.training_end)
        ]

        # Select appropriate vintage for each observation
        # (simulates data available at vintage_date)
        vintage_data = select_vintage(
            data=training_period_data,
            as_of_col=vsplit.as_of_col,
            date_column=vsplit.date_col,
            vintage_date=vsplit.vintage_date,
            vintage_selection=vsplit.vintage_selection,
            group_col=vsplit.group_by,
        )

        # Drop as_of_col (not needed for modeling)
        result = vintage_data.drop(columns=[vsplit.as_of_col]).reset_index(drop=True)

        return result

    def testing(self) -> pd.DataFrame:
        """
        Get testing data for evaluation (point-in-time correct).

        Returns test data where, for each observation date in the test window:

        - PREDICTOR columns come from the POINT-IN-TIME (as-of) vintage --
          i.e. the value as it was actually available at the forecast date.
          For a future test observation that has no revision published at or
          before ``vintage_date`` (the usual case), ``future_predictors``
          decides: ``"unavailable"`` (default) sets those predictors to NaN;
          ``"first_release"`` uses the FIRST (earliest) release;
          ``"persistence"`` / a callable fill the blanked columns from the
          training frame. Columns named in ``known_in_advance`` are never
          blanked or filled: they keep the key's first-release value.
          Other predictors are NEVER sourced from a later, post-forecast
          revision.
        - The OUTCOME/target column (``outcome_col``) comes from the FINAL
          (most recent as_of_date) revision, so that scoring still compares
          predictions against the realized truth.

        This fixes the point-in-time data leak (R-011): previously the WHOLE
        final-revision row -- including predictors -- was returned, feeding
        information into prediction/scoring that was not available at the
        point-in-time forecast.

        Returns:
            DataFrame with one row per test observation date: predictors as-of
            the forecast date, outcome from the latest (realized) revision.
        """
        vsplit = self._split
        key_cols = self._key_cols()

        # Get data for test period
        # reset_index: the label-based .loc selections below need unique labels.
        test_period_data = vsplit.data[
            (vsplit.data[vsplit.date_col] >= vsplit.test_start)
            & (vsplit.data[vsplit.date_col] <= vsplit.test_end)
        ].reset_index(drop=True)

        if test_period_data.empty:
            return test_period_data.drop(columns=[vsplit.as_of_col]).reset_index(drop=True)

        # --- Outcome (truth): FINAL revision (most recent as_of_date per
        # (group, date) key -- see _key_cols()). Scoring evaluates against
        # realized outcomes, so the outcome column legitimately uses the final
        # vintage. Grouping by key_cols (not date alone) keeps panel/multi-series
        # data from collapsing to one row per date.
        final_idx = test_period_data.groupby(key_cols)[vsplit.as_of_col].idxmax()
        final_vintage_data = test_period_data.loc[final_idx].reset_index(drop=True)

        # --- Predictors: POINT-IN-TIME vintage. Take the latest revision
        # available at or before vintage_date; if none exists for a (future)
        # test date, future_predictors decides: "unavailable" (default) blanks
        # those predictors, "first_release" uses the date's earliest release
        # (published AFTER vintage_date, so not point-in-time; warns).
        pit_rows = self._point_in_time_test_predictors(test_period_data)

        outcome_col = getattr(vsplit, "outcome_col", None)

        # No point-in-time view: fall back to the final-revision rows.
        # When a view exists, predictors stay on it. The realized outcome is
        # overlaid only when outcome_col is set.
        if pit_rows is None or pit_rows.empty:
            return final_vintage_data.drop(columns=[vsplit.as_of_col]).reset_index(drop=True)

        result = pit_rows.copy()

        # Overlay ONLY the outcome column from the final (realized) revision,
        # matched by (group, observation date) key. A left merge on key_cols
        # (rather than a Series.map keyed on date alone) is what keeps this
        # correct when group_by is set: two different groups sharing the same
        # date must each get their OWN group's final-revision outcome, not
        # whichever group's row happened to win a date-only lookup.
        if outcome_col is not None and outcome_col in final_vintage_data.columns:
            truth_df = final_vintage_data[key_cols + [outcome_col]].rename(
                columns={outcome_col: "__vintage_truth__"}
            )
            result = result.merge(truth_df, on=key_cols, how="left")
            result[outcome_col] = result["__vintage_truth__"].to_numpy()
            result = result.drop(columns=["__vintage_truth__"])

        # Drop as_of_col (not needed for modeling)
        result = result.drop(columns=[vsplit.as_of_col]).reset_index(drop=True)

        return result

    def _key_cols(self) -> list:
        """(group_by columns + date_col), the grouping key for vintage selection.

        A single code path for both plain and panel/multi-series data: when
        ``group_by`` is unset this is just ``[date_col]``, reproducing the
        pre-group_by grouping exactly; when set, it prevents a date-only
        groupby from collapsing multiple series that share observation dates
        (and as_of dates) down to one row per date.
        """
        vsplit = self._split
        group_cols = _normalize_group_by(vsplit.group_by) or []
        return group_cols + [vsplit.date_col]

    def _point_in_time_test_predictors(self, test_period_data: pd.DataFrame) -> pd.DataFrame:
        """Return one row per test (group, date) key with point-in-time (as-of) values.

        For each observation date (and group, if ``group_by`` is set) in
        ``test_period_data`` choose the latest revision whose ``as_of_date`` is
        at or before ``vintage_date`` (the forecast date). When a (future) test
        key has no such revision -- the common case, since the data is not yet
        published at forecast time -- the behaviour depends on
        ``future_predictors``:

        - ``"unavailable"`` (default): keep the key but set its predictors to
          NaN (strict point-in-time).
        - ``"first_release"``: fill the key with its FIRST (earliest) release.
          That release is published AFTER ``vintage_date``, so this fallback
          is NOT point-in-time: it assumes those predictor values were known
          in advance. A ``FutureWarning`` is emitted when it fires.
        - ``"persistence"`` or a callable: the key is blanked as in strict
          mode, then the blanked columns are filled from this split's
          ``training()`` frame (see :meth:`_fill_blanked`). Only keys in the
          blanked set are touched.

        In every mode, columns named in ``known_in_advance`` are left out of
        the blanked set, so they keep the key's first-release value.

        ``as_of_col`` must hold the true publication time of each revision;
        otherwise neither mode can guarantee point-in-time inputs.
        """
        vsplit = self._split
        key_cols = self._key_cols()

        # Latest revision available at or before the forecast (vintage) date.
        available = test_period_data[test_period_data[vsplit.as_of_col] <= vsplit.vintage_date]
        if not available.empty:
            avail_idx = available.groupby(key_cols)[vsplit.as_of_col].idxmax()
            avail_rows = available.loc[avail_idx]
            covered = pd.MultiIndex.from_frame(avail_rows[key_cols])
        else:
            avail_rows = test_period_data.iloc[0:0]
            covered = pd.MultiIndex.from_frame(test_period_data.iloc[0:0][key_cols])

        # First (earliest) release per key for any test key not yet covered.
        # Comparing full (group, date) keys -- not date alone -- means a date
        # that is covered for one group no longer wrongly marks a DIFFERENT
        # group's row (same date, no as-of-date revision yet) as covered too.
        test_keys = pd.MultiIndex.from_frame(test_period_data[key_cols])
        uncovered = test_period_data[~test_keys.isin(covered)]
        if not uncovered.empty:
            first_idx = uncovered.groupby(key_cols)[vsplit.as_of_col].idxmin()
            first_rows = uncovered.loc[first_idx]
        else:
            first_rows = test_period_data.iloc[0:0]

        mode = getattr(vsplit, "future_predictors", "unavailable")
        warn_state = getattr(vsplit, "_warn_state", None)
        if (
            mode == "first_release"
            and not first_rows.empty
            and not (warn_state is not None and warn_state.get("warned"))
        ):
            # Record under the caller's filters: the once-per-CV flag is only
            # consumed when the warning was actually delivered, so a fold whose
            # warning an 'ignore' filter swallowed does not silence later folds.
            with warnings.catch_warnings(record=True) as emitted:
                warnings.warn(
                    f"{len(first_rows)} test keys filled with first releases published "
                    'after vintage_date; pass future_predictors="unavailable" for strict '
                    "point-in-time (the default)",
                    FutureWarning,
                    stacklevel=3,
                )
            if emitted:
                if warn_state is not None:
                    warn_state["warned"] = True
                for w in emitted:
                    warnings.warn_explicit(
                        w.message, w.category, w.filename, w.lineno, source=w.source
                    )

        if mode != "first_release" and not first_rows.empty:
            # Strict point-in-time: nothing about these dates was published by
            # the forecast date, so blank every predictor (keys, as_of and the
            # outcome -- overlaid from the final revision later -- are kept).
            keep = set(key_cols) | {vsplit.as_of_col, getattr(vsplit, "outcome_col", None)}
            # Columns declared known in advance (calendar/deterministic or
            # scheduled inputs) keep their real first-release value instead of
            # being blanked (strict) or persistence/callable filled.
            keep |= set(getattr(vsplit, "known_in_advance", None) or ())
            blank = [c for c in first_rows.columns if c not in keep]
            first_rows = first_rows.copy()
            first_rows[blank] = np.nan
            if mode != "unavailable":
                first_rows = self._fill_blanked(first_rows, mode, key_cols, blank)

        pit = pd.concat([avail_rows, first_rows], ignore_index=True)
        if pit.empty:
            return pit
        return pit.sort_values(key_cols).reset_index(drop=True)

    def _fill_blanked(
        self, blanked: pd.DataFrame, fill, key_cols: list, blank: list
    ) -> pd.DataFrame:
        """Fill the strict-mode-blanked rows from this split's training frame.

        ``fill`` is ``"persistence"`` or a callable ``fill(train_frame, test_keys)``.
        ``train_frame`` is ``self.training()`` (computed once here); ``test_keys``
        is a fresh copy of ``blanked[key_cols]``. Neither carries the outcome of
        a test date, the as-of column or a post-vintage revision.
        """
        train_frame = self.training()
        test_keys = blanked[key_cols].reset_index(drop=True)

        if isinstance(fill, str):  # "persistence"
            returned = self._persistence_values(train_frame, test_keys, key_cols, blank)
        else:
            returned = fill(train_frame, test_keys.copy())
            self._validate_fill_output(returned, test_keys, key_cols)

        value_cols = [c for c in returned.columns if c not in key_cols]
        out = blanked.drop(columns=value_cols).merge(
            returned[key_cols + value_cols], on=key_cols, how="left", validate="one_to_one"
        )
        # Restore original column order; columns not returned stay NaN.
        return out[list(blanked.columns)]

    def _persistence_values(self, train_frame, test_keys, key_cols, blank) -> pd.DataFrame:
        """Last non-null training value of each blanked column, per group when set."""
        vsplit = self._split
        group_cols = _normalize_group_by(vsplit.group_by) or []
        cols = [c for c in blank if c in train_frame.columns]
        ordered = train_frame.sort_values(vsplit.date_col, kind="stable")
        if group_cols:
            last = ordered.groupby(group_cols, sort=False)[cols].last().reset_index()
            return test_keys.merge(last, on=group_cols, how="left")
        out = test_keys.copy()
        for c in cols:
            non_null = ordered[c].dropna()
            out[c] = non_null.iloc[-1] if len(non_null) else np.nan
        return out

    def _validate_fill_output(self, returned, test_keys, key_cols) -> None:
        """Raise ValueError unless a callable's output is a safe fill for ``test_keys``."""
        vsplit = self._split
        if not isinstance(returned, pd.DataFrame):
            raise ValueError(
                "future_predictors callable must return a DataFrame, "
                f"got {type(returned).__name__}"
            )
        missing_cols = [c for c in key_cols if c not in returned.columns]
        if missing_cols:
            raise ValueError(
                f"future_predictors callable output is missing key columns {missing_cols}"
            )
        forbidden = {vsplit.as_of_col, getattr(vsplit, "outcome_col", None)} - {None}
        bad = [c for c in returned.columns if c in forbidden]
        if bad:
            raise ValueError(
                f"future_predictors callable output must not contain {bad} "
                "(the outcome and as-of columns are never filled)"
            )
        known = [
            c for c in returned.columns if c in (getattr(vsplit, "known_in_advance", None) or ())
        ]
        if known:
            raise ValueError(
                f"future_predictors callable output must not contain {known} "
                "(known_in_advance columns keep their recorded values and are never filled)"
            )
        unknown = [c for c in returned.columns if c not in vsplit.data.columns]
        if unknown:
            raise ValueError(
                f"future_predictors callable output has columns not in the data: {unknown}"
            )
        got = pd.MultiIndex.from_frame(returned[key_cols])
        want = pd.MultiIndex.from_frame(test_keys[key_cols])
        if got.has_duplicates:
            raise ValueError("future_predictors callable output has duplicated keys")
        if len(got) != len(want) or not got.isin(want).all() or not want.isin(got).all():
            raise ValueError(
                "future_predictors callable output must have exactly the keys in "
                f"test_keys ({len(want)} expected, {len(got)} returned; extra or "
                "missing keys are not allowed)"
            )

    def get_vintage_info(self) -> dict:
        """
        Get metadata about this fold's vintage.

        Returns:
            Dictionary with:
            - vintage_date: Date of vintage used
            - training_start: First training date
            - training_end: Last training date
            - test_start: First test date
            - test_end: Last test date
            - n_train_obs: Number of training observations
            - n_test_obs: Number of test observations
            - lead_time: Gap between training end and test start (Timedelta)
            - test_window_span: Span of the test window from test_start to test_end (Timedelta)
            - forecast_horizon: Same as lead_time, kept for backward compatibility

        Example:
            >>> info = rsplit.get_vintage_info()
            >>> print(info)
            {
                'vintage_date': Timestamp('2023-01-15'),
                'training_start': Timestamp('2021-01-01'),
                'training_end': Timestamp('2023-01-01'),
                'test_start': Timestamp('2023-01-08'),
                'test_end': Timestamp('2023-04-01'),
                'n_train_obs': 730,
                'n_test_obs': 90,
                'lead_time': Timedelta('7 days'),
                'test_window_span': Timedelta('83 days'),
                'forecast_horizon': Timedelta('7 days')
            }
        """
        vsplit = self._split

        # Get actual data to count observations
        train_data = self.training()
        test_data = self.testing()

        lead_time = vsplit.test_start - vsplit.training_end
        test_window_span = vsplit.test_end - vsplit.test_start

        return {
            "vintage_date": vsplit.vintage_date,
            "training_start": vsplit.training_start,
            "training_end": vsplit.training_end,
            "test_start": vsplit.test_start,
            "test_end": vsplit.test_end,
            "n_train_obs": len(train_data),
            "n_test_obs": len(test_data),
            "lead_time": lead_time,
            "test_window_span": test_window_span,
            "forecast_horizon": lead_time,  # Kept for backward compatibility
        }

    def __len__(self) -> int:
        """Number of training rows (date-range selection), not ``len(in_id)``.

        A VintageSplit selects rows by date range, so ``in_id``/``out_id`` are
        not populated per row and the base RSplit count would be 0.
        """
        return len(self.training())

    def __repr__(self) -> str:
        """String representation"""
        vsplit = self._split
        return (
            f"VintageRSplit(id={vsplit.id}, "
            f"vintage_date={vsplit.vintage_date.date()}, "
            f"train={vsplit.training_start.date()} to {vsplit.training_end.date()}, "
            f"test={vsplit.test_start.date()} to {vsplit.test_end.date()})"
        )


def _audit_row(check: str, ok: bool, n: int, n_bad: int, detail: str) -> dict:
    return {"check": check, "ok": bool(ok), "n": int(n), "n_bad": int(n_bad), "detail": detail}


def _dates_outside(frame: pd.DataFrame, date_col: str, start, end) -> tuple:
    if frame.empty or date_col not in frame.columns:
        return 0, 0
    dates = pd.to_datetime(frame[date_col])
    bad = (dates < pd.Timestamp(start)) | (dates > pd.Timestamp(end))
    return len(frame), int(bad.sum())


def audit_point_in_time(split) -> pd.DataFrame:
    """Report point-in-time checks for one vintage fold.

    ``split`` is a :class:`VintageRSplit` from a :class:`~py_backtest.vintage_cv.VintageCV`.
    The frame has one row per check: ``check``, ``ok``, ``n``, ``n_bad``, ``detail``.
    ``ok`` is False when training used a publication after the vintage date, when
    train or test dates fall outside their window, when ``outcome_col`` is unset
    (``testing()`` then has no realized outcome to overlay), or when an
    unpublished test key carries a predictor value. ``future_predictors="unavailable"``
    is the mode that leaves those predictors blank. ``known_in_advance`` columns
    are left out of that count.

    ``py_skills_ai.hooks.pit_leak`` checks an event dict. This function checks a fold.
    """
    if not isinstance(split, VintageRSplit):
        raise TypeError(
            "audit_point_in_time() expects a VintageRSplit from a VintageCV fold, "
            f"got {type(split).__name__}"
        )
    vsplit = split.split
    date_col = vsplit.date_col
    as_of_col = vsplit.as_of_col
    rows = []

    training_period = vsplit.data[
        (vsplit.data[date_col] >= vsplit.training_start)
        & (vsplit.data[date_col] <= vsplit.training_end)
    ]
    selected = select_vintage(
        data=training_period,
        as_of_col=as_of_col,
        date_column=date_col,
        vintage_date=vsplit.vintage_date,
        vintage_selection=vsplit.vintage_selection,
        group_col=vsplit.group_by,
    )
    if selected.empty:
        n_late = 0
    else:
        published = pd.to_datetime(selected[as_of_col])
        n_late = int((published > pd.Timestamp(vsplit.vintage_date)).sum())
    rows.append(
        _audit_row(
            "train_as_of_on_or_before_vintage",
            n_late == 0,
            len(selected),
            n_late,
            "each training row is a publication at or before the vintage date",
        )
    )

    train = split.training()
    test = split.testing()
    n_train, n_train_bad = _dates_outside(
        train, date_col, vsplit.training_start, vsplit.training_end
    )
    rows.append(
        _audit_row(
            "train_dates_in_window",
            n_train_bad == 0,
            n_train,
            n_train_bad,
            "training dates sit inside the training window",
        )
    )
    n_test, n_test_bad = _dates_outside(test, date_col, vsplit.test_start, vsplit.test_end)
    rows.append(
        _audit_row(
            "test_dates_in_window",
            n_test_bad == 0,
            n_test,
            n_test_bad,
            "test dates sit inside the test window",
        )
    )

    outcome = getattr(vsplit, "outcome_col", None)
    if outcome is None:
        rows.append(
            _audit_row(
                "outcome_col_set",
                False,
                len(test),
                len(test),
                "outcome_col is unset, so testing() does not overlay a realized outcome",
            )
        )
    else:
        rows.append(
            _audit_row(
                "outcome_col_set",
                True,
                len(test),
                0,
                "outcome_col is set, so only the outcome comes from the final revision",
            )
        )

    key_cols = (_normalize_group_by(vsplit.group_by) or []) + [date_col]
    test_period = vsplit.data[
        (vsplit.data[date_col] >= vsplit.test_start) & (vsplit.data[date_col] <= vsplit.test_end)
    ]
    mode = getattr(vsplit, "future_predictors", "unavailable")
    mode_label = mode if isinstance(mode, str) else "callable"
    known = set(getattr(vsplit, "known_in_advance", None) or ())
    protected = set(key_cols) | {outcome} | known
    predictors = [c for c in test.columns if c not in protected and c != as_of_col]

    n_unpublished = 0
    n_filled = 0
    if not test.empty and predictors and not test_period.empty:
        vintage_date = pd.Timestamp(vsplit.vintage_date)
        available = test_period[pd.to_datetime(test_period[as_of_col]) <= vintage_date]
        if available.empty:
            unpublished = np.ones(len(test), dtype=bool)
        else:
            covered = pd.MultiIndex.from_frame(available[key_cols].drop_duplicates())
            keys = pd.MultiIndex.from_frame(test[key_cols])
            unpublished = ~keys.isin(covered)
        n_unpublished = int(np.sum(unpublished))
        if n_unpublished:
            block = test.loc[unpublished, predictors]
            n_filled = int(block.notna().any(axis=1).sum())
    if mode_label == "unavailable":
        detail = "unpublished test predictors are blank"
    else:
        detail = (
            f"future_predictors is {mode_label!r}, so an unpublished test key "
            "may carry a predictor value"
        )
    rows.append(
        _audit_row(
            "unpublished_predictors_blank",
            n_filled == 0,
            n_unpublished,
            n_filled,
            detail,
        )
    )
    return pd.DataFrame(rows, columns=["check", "ok", "n", "n_bad", "detail"])
