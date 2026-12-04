"""NB-F1 regression tests for `create_vintage_data` date_column alias.

Covers the transition from the legacy `date_col=` kwarg to the
project-canonical `date_column=` kwarg (CLAUDE.md §API Parameter
Conventions). Accepts both kwargs, emits a DeprecationWarning for
`date_col=`, and errors out when neither or both are provided.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from py_backtest.vintage_utils import (
    create_vintage_data,
    get_latest_vintage_data,
    select_vintage,
    validate_vintage_data,
)
from py_backtest.vintage_cv import VintageCV


def _small_df() -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", periods=12, freq="MS")
    return pd.DataFrame({"date": dates, "y": np.arange(12, dtype=float)})


class TestDateColumnAlias:
    def test_date_column_kwarg_works_without_warning(self):
        """The canonical `date_column=` works and emits no DeprecationWarning."""
        df = _small_df()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = create_vintage_data(
                final_data=df, date_column="date", n_revisions=2, revision_std=0.0
            )
        dep = [w for w in caught if issubclass(w.category, DeprecationWarning)]
        assert not dep, f"Unexpected DeprecationWarning(s): {[str(w.message) for w in dep]}"
        # Functional sanity: output has the expected structure
        assert "as_of_date" in result.columns
        assert "date" in result.columns
        assert len(result) == len(df) * 2

    def test_date_col_kwarg_still_works_with_deprecation_warning(self):
        """Legacy `date_col=` keeps working but emits a DeprecationWarning."""
        df = _small_df()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = create_vintage_data(
                final_data=df, date_col="date", n_revisions=2, revision_std=0.0
            )
        dep = [w for w in caught if issubclass(w.category, DeprecationWarning)]
        assert dep, "Expected a DeprecationWarning for `date_col=`"
        assert any("date_column" in str(w.message) for w in dep)
        assert len(result) == len(df) * 2

    def test_both_omitted_raises(self):
        df = _small_df()
        with pytest.raises(TypeError, match="date_column"):
            create_vintage_data(final_data=df, n_revisions=2, revision_std=0.0)

    def test_both_supplied_raises(self):
        df = _small_df()
        with pytest.raises(TypeError, match="both"):
            create_vintage_data(
                final_data=df,
                date_column="date",
                date_col="date",
                n_revisions=2,
                revision_std=0.0,
            )

    def test_date_col_positional_still_works(self):
        """Positional (legacy) usage should not break: create_vintage_data(df, "date")."""
        df = _small_df()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = create_vintage_data(df, "date", n_revisions=2, revision_std=0.0)
        # Positional use of the historic `date_col` param is still supported; the
        # alias shim should treat the first string as date_column without warning
        # (it's unambiguous — there's no way to know intent from positional args).
        assert len(result) == len(df) * 2


def _vintage_df():
    df = _small_df()
    return create_vintage_data(final_data=df, date_column="date", n_revisions=3, revision_std=0.0)


class TestValidateVintageDataAlias:
    def test_date_column_kwarg_works(self):
        vdf = _vintage_df()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            validate_vintage_data(vdf, as_of_col="as_of_date", date_column="date")
        dep = [w for w in caught if issubclass(w.category, DeprecationWarning)]
        assert not dep

    def test_date_col_kwarg_emits_deprecation_warning(self):
        vdf = _vintage_df()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            validate_vintage_data(vdf, as_of_col="as_of_date", date_col="date")
        dep = [w for w in caught if issubclass(w.category, DeprecationWarning)]
        assert dep

    def test_positional_date_col_still_works(self):
        """Legacy positional call: validate_vintage_data(df, 'as_of_date', 'date')."""
        vdf = _vintage_df()
        validate_vintage_data(vdf, "as_of_date", "date")

    def test_both_supplied_raises(self):
        vdf = _vintage_df()
        with pytest.raises(TypeError, match="both"):
            validate_vintage_data(vdf, as_of_col="as_of_date", date_column="date", date_col="date")


class TestVintageCVAlias:
    def test_date_column_kwarg_works(self):
        vdf = _vintage_df()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cv = VintageCV(
                data=vdf,
                as_of_col="as_of_date",
                date_column="date",
                initial=4,
                assess=2,
                skip=1,
                vintage_selection="latest",
            )
        dep = [w for w in caught if issubclass(w.category, DeprecationWarning)]
        assert not dep
        assert cv.date_col == "date"
        assert len(cv.splits) >= 1

    def test_date_col_kwarg_emits_deprecation_warning(self):
        vdf = _vintage_df()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cv = VintageCV(
                data=vdf,
                as_of_col="as_of_date",
                date_col="date",
                initial=4,
                assess=2,
                skip=1,
                vintage_selection="latest",
            )
        dep = [w for w in caught if issubclass(w.category, DeprecationWarning)]
        assert dep
        assert cv.date_col == "date"

    def test_both_supplied_raises(self):
        vdf = _vintage_df()
        with pytest.raises(TypeError, match="both"):
            VintageCV(
                data=vdf,
                as_of_col="as_of_date",
                date_column="date",
                date_col="date",
                initial=4,
                assess=2,
            )

    def test_date_column_property_aliases_date_col(self):
        """The `.date_column` property (promised in the __init__ comment) exists
        and round-trips with `.date_col` (read + write)."""
        vdf = _vintage_df()
        cv = VintageCV(
            data=vdf,
            as_of_col="as_of_date",
            date_column="date",
            initial=4,
            assess=2,
        )
        # read alias
        assert cv.date_column == cv.date_col == "date"
        # setter keeps the two in sync
        cv.date_column = "other"
        assert cv.date_col == "other"


class TestSelectVintageAlias:
    def test_date_column_kwarg_works(self):
        vdf = _vintage_df()
        vintage_date = vdf["as_of_date"].max()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = select_vintage(
                vdf,
                as_of_col="as_of_date",
                date_column="date",
                vintage_date=vintage_date,
            )
        dep = [w for w in caught if issubclass(w.category, DeprecationWarning)]
        assert not dep
        assert len(res) > 0

    def test_date_col_kwarg_emits_deprecation(self):
        vdf = _vintage_df()
        vintage_date = vdf["as_of_date"].max()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            select_vintage(
                vdf,
                as_of_col="as_of_date",
                date_col="date",
                vintage_date=vintage_date,
            )
        dep = [w for w in caught if issubclass(w.category, DeprecationWarning)]
        assert dep

    def test_both_supplied_raises(self):
        vdf = _vintage_df()
        vintage_date = vdf["as_of_date"].max()
        with pytest.raises(TypeError, match="both"):
            select_vintage(
                vdf,
                as_of_col="as_of_date",
                date_column="date",
                date_col="date",
                vintage_date=vintage_date,
            )


class TestGetLatestVintageDataAlias:
    def test_default_date_column_works(self):
        vdf = _vintage_df()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = get_latest_vintage_data(vdf)
        dep = [w for w in caught if issubclass(w.category, DeprecationWarning)]
        assert not dep
        assert len(res) > 0

    def test_date_column_kwarg_works(self):
        vdf = _vintage_df()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = get_latest_vintage_data(vdf, as_of_col="as_of_date", date_column="date")
        dep = [w for w in caught if issubclass(w.category, DeprecationWarning)]
        assert not dep
        assert len(res) > 0

    def test_date_col_kwarg_emits_deprecation(self):
        vdf = _vintage_df()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            get_latest_vintage_data(vdf, as_of_col="as_of_date", date_col="date")
        dep = [w for w in caught if issubclass(w.category, DeprecationWarning)]
        assert dep

    def test_both_supplied_raises(self):
        vdf = _vintage_df()
        with pytest.raises(TypeError, match="both"):
            get_latest_vintage_data(
                vdf, as_of_col="as_of_date", date_column="date", date_col="date"
            )


class TestVintageCvConvenienceNoSpuriousWarning:
    """M-2 regression (ultra review 2026-06-10, report 02).

    The public ``vintage_cv()`` convenience function used to forward to
    ``VintageCV(..., date_col=date_col)`` -- the deprecated alias -- so every
    call emitted a DeprecationWarning the caller could not act on (the
    function's own parameter IS ``date_col``), and the canonical API was
    unusable under ``-W error::DeprecationWarning``.
    """

    def test_vintage_cv_emits_no_deprecation_warning(self):
        from py_backtest.vintage_cv import vintage_cv

        vdf = _vintage_df()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cv = vintage_cv(
                data=vdf,
                as_of_col="as_of_date",
                date_column="date",
                initial=6,
                assess=2,
            )
        dep = [w for w in caught if issubclass(w.category, DeprecationWarning)]
        assert not dep, (
            f"vintage_cv() emitted spurious DeprecationWarning(s): "
            f"{[str(w.message) for w in dep]}"
        )
        # Functional sanity: the CV object still works.
        splits = list(cv)
        assert len(splits) > 0
        assert cv.date_col == "date"

    def test_vintage_cv_usable_under_error_deprecation_filter(self):
        from py_backtest.vintage_cv import vintage_cv

        vdf = _vintage_df()
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            cv = vintage_cv(
                data=vdf,
                as_of_col="as_of_date",
                date_column="date",
                initial=6,
                assess=2,
            )
        assert len(list(cv)) > 0
