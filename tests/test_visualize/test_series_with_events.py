"""
Tests for plot_series_with_events() in py_visualize/panel.py.

Covers:
- Real time series with holiday/promo event overlays
- Boolean, numeric (0/1), and string/object event columns are all handled
- Multiple event columns each get their own trace
- Rows with falsy/null events are correctly excluded from the overlay
- Single string event_columns is normalized to a list
- Validation errors for missing columns, non-numeric value_col, empty event_columns
"""

import numpy as np
import pandas as pd
import pytest

from py_visualize import plot_series_with_events

# ---------------------------------------------------------------------------
# Shared fixture — real series with mixed-dtype event columns
# ---------------------------------------------------------------------------


@pytest.fixture
def series_with_events():
    rng = np.random.default_rng(3)
    dates = pd.date_range("2021-01-01", periods=90, freq="D")
    sales = 200 + rng.normal(scale=5.0, size=90).cumsum()

    df = pd.DataFrame({"date": dates, "sales": sales})

    # String/object holiday column: NaN elsewhere, name on event rows
    df["holiday"] = None
    holiday_rows = [10, 40, 75]
    holiday_names = ["NewYear", "Easter", "LaborDay"]
    df.loc[holiday_rows, "holiday"] = holiday_names

    # Numeric 0/1 promo flag
    df["promo"] = 0
    promo_rows = [5, 20, 50, 60]
    df.loc[promo_rows, "promo"] = 1

    # Boolean flag with some True values
    df["is_weekend_event"] = False
    bool_rows = [15, 45]
    df.loc[bool_rows, "is_weekend_event"] = True

    return df, holiday_rows, promo_rows, bool_rows


# ---------------------------------------------------------------------------
# Basic rendering
# ---------------------------------------------------------------------------


class TestPlotSeriesWithEventsBasic:
    def test_returns_figure(self, series_with_events):
        df, *_ = series_with_events
        fig = plot_series_with_events(df, "date", "sales", event_columns=["holiday"])
        assert fig is not None

    def test_base_line_trace_present(self, series_with_events):
        df, *_ = series_with_events
        fig = plot_series_with_events(df, "date", "sales", event_columns=["holiday"])
        assert fig.data[0].mode == "lines"
        assert fig.data[0].name == "sales"
        assert len(fig.data[0].x) == len(df)

    def test_single_string_event_columns_normalized(self, series_with_events):
        df, holiday_rows, *_ = series_with_events
        fig = plot_series_with_events(df, "date", "sales", event_columns="holiday")
        assert len(fig.data) == 2
        assert fig.data[1].name == "holiday"
        assert len(fig.data[1].x) == len(holiday_rows)

    def test_custom_title(self, series_with_events):
        df, *_ = series_with_events
        fig = plot_series_with_events(
            df, "date", "sales", event_columns=["holiday"], title="Sales Events"
        )
        assert "Sales Events" in str(fig.layout.title.text)


# ---------------------------------------------------------------------------
# Event dtype handling: object/string, numeric 0/1, boolean
# ---------------------------------------------------------------------------


class TestPlotSeriesWithEventsDtypes:
    def test_string_event_column_marker_count(self, series_with_events):
        df, holiday_rows, *_ = series_with_events
        fig = plot_series_with_events(df, "date", "sales", event_columns=["holiday"])
        assert len(fig.data[1].x) == len(holiday_rows)

    def test_numeric_event_column_marker_count(self, series_with_events):
        df, _, promo_rows, _ = series_with_events
        fig = plot_series_with_events(df, "date", "sales", event_columns=["promo"])
        assert len(fig.data[1].x) == len(promo_rows)

    def test_boolean_event_column_marker_count(self, series_with_events):
        df, _, _, bool_rows = series_with_events
        fig = plot_series_with_events(df, "date", "sales", event_columns=["is_weekend_event"])
        assert len(fig.data[1].x) == len(bool_rows)

    def test_multiple_event_columns_each_get_a_trace(self, series_with_events):
        df, holiday_rows, promo_rows, bool_rows = series_with_events
        fig = plot_series_with_events(
            df, "date", "sales", event_columns=["holiday", "promo", "is_weekend_event"]
        )
        # 1 base line trace + 3 event traces
        assert len(fig.data) == 4
        names = [t.name for t in fig.data]
        assert names == ["sales", "holiday", "promo", "is_weekend_event"]
        assert len(fig.data[1].x) == len(holiday_rows)
        assert len(fig.data[2].x) == len(promo_rows)
        assert len(fig.data[3].x) == len(bool_rows)

    def test_event_markers_use_diamond_symbol_by_default(self, series_with_events):
        df, *_ = series_with_events
        fig = plot_series_with_events(df, "date", "sales", event_columns=["holiday"])
        assert fig.data[1].marker.symbol == "diamond"

    def test_custom_marker_symbol(self, series_with_events):
        df, *_ = series_with_events
        fig = plot_series_with_events(
            df, "date", "sales", event_columns=["holiday"], marker_symbol="star"
        )
        assert fig.data[1].marker.symbol == "star"

    def test_holiday_names_carried_as_customdata(self, series_with_events):
        df, holiday_rows, *_ = series_with_events
        fig = plot_series_with_events(df, "date", "sales", event_columns=["holiday"])
        plotted_names = sorted(str(v[0]) for v in fig.data[1].customdata)
        assert plotted_names == sorted(["NewYear", "Easter", "LaborDay"])


# ---------------------------------------------------------------------------
# Object-dtype boolean columns (plain Python list with None -> dtype=object)
# ---------------------------------------------------------------------------


class TestPlotSeriesWithEventsObjectDtypeBoolean:
    def test_object_dtype_boolean_column_excludes_false_rows(self):
        # A plain Python list assigned to a DataFrame column, mixing bool
        # and None, becomes pandas dtype=object -- not dtype=bool and not
        # the nullable "boolean" extension dtype. This must still be
        # treated with boolean truthiness (True=event, False=no event),
        # not text truthiness where str(False) == "False" is non-empty.
        df = pd.DataFrame(
            {
                "date": pd.date_range("2021-01-01", periods=5, freq="D"),
                "sales": [1.0, 2.0, 3.0, 4.0, 5.0],
                "flag": [True, False, None, True, False],
            }
        )
        assert df["flag"].dtype == object

        fig = plot_series_with_events(df, "date", "sales", event_columns=["flag"])

        assert len(fig.data) == 2
        plotted_dates = pd.to_datetime(list(fig.data[1].x))
        expected_dates = pd.to_datetime(["2021-01-01", "2021-01-04"])
        assert sorted(plotted_dates) == sorted(expected_dates)

    def test_object_dtype_all_false_produces_no_marker_trace(self):
        df = pd.DataFrame(
            {
                "date": pd.date_range("2021-01-01", periods=4, freq="D"),
                "sales": [1.0, 2.0, 3.0, 4.0],
                "flag": [False, False, None, False],
            }
        )
        assert df["flag"].dtype == object

        fig = plot_series_with_events(df, "date", "sales", event_columns=["flag"])

        assert len(fig.data) == 1

    def test_object_dtype_mixed_bool_and_string_excludes_false_sentinels(self):
        # A holiday/event column encoded as False for "no event" and a
        # string event name otherwise -- dtype=object, but mixing bool and
        # str (not purely bool), so the "all non-null values are bool"
        # guard alone must not be the only path that treats False as
        # falsy: str(False) == "False" is a non-empty string and must not
        # be plotted as an event.
        df = pd.DataFrame(
            {
                "date": pd.date_range("2021-01-01", periods=6, freq="D"),
                "sales": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                "holiday": [False, False, "Christmas", False, "NewYear", False],
            }
        )
        assert df["holiday"].dtype == object

        fig = plot_series_with_events(df, "date", "sales", event_columns=["holiday"])

        assert len(fig.data) == 2
        assert len(fig.data[1].x) == 2
        plotted_dates = pd.to_datetime(list(fig.data[1].x))
        expected_dates = pd.to_datetime(["2021-01-03", "2021-01-05"])
        assert sorted(plotted_dates) == sorted(expected_dates)
        plotted_names = sorted(str(v[0]) for v in fig.data[1].customdata)
        assert plotted_names == sorted(["Christmas", "NewYear"])
        assert "False" not in plotted_names


# ---------------------------------------------------------------------------
# Event column with no truthy rows
# ---------------------------------------------------------------------------


class TestPlotSeriesWithEventsNoMatches:
    def test_all_null_event_column_produces_no_marker_trace(self, series_with_events):
        df, *_ = series_with_events
        df = df.copy()
        df["empty_event"] = None
        fig = plot_series_with_events(df, "date", "sales", event_columns=["empty_event"])
        # Only the base series line trace, since no rows are events
        assert len(fig.data) == 1

    def test_all_zero_numeric_event_column_produces_no_marker_trace(self, series_with_events):
        df, *_ = series_with_events
        df = df.copy()
        df["never_promo"] = 0
        fig = plot_series_with_events(df, "date", "sales", event_columns=["never_promo"])
        assert len(fig.data) == 1


# ---------------------------------------------------------------------------
# Validation errors
# ---------------------------------------------------------------------------


class TestPlotSeriesWithEventsValidation:
    def test_missing_date_col_raises(self, series_with_events):
        df, *_ = series_with_events
        with pytest.raises(ValueError, match="no_such"):
            plot_series_with_events(df, "no_such", "sales", event_columns=["holiday"])

    def test_missing_value_col_raises(self, series_with_events):
        df, *_ = series_with_events
        with pytest.raises(ValueError, match="no_such"):
            plot_series_with_events(df, "date", "no_such", event_columns=["holiday"])

    def test_missing_event_col_raises(self, series_with_events):
        df, *_ = series_with_events
        with pytest.raises(ValueError, match="no_such_event"):
            plot_series_with_events(df, "date", "sales", event_columns=["no_such_event"])

    def test_empty_event_columns_raises(self, series_with_events):
        df, *_ = series_with_events
        with pytest.raises(ValueError, match="at least one"):
            plot_series_with_events(df, "date", "sales", event_columns=[])

    def test_non_numeric_value_col_raises(self, series_with_events):
        df, *_ = series_with_events
        df = df.copy()
        df["text_col"] = "x"
        with pytest.raises(ValueError, match="numeric"):
            plot_series_with_events(df, "date", "text_col", event_columns=["holiday"])
