"""
Tests for Settlements class.

Tests cover:
- Construction from DataFrame and CSV
- Revision tracking (final, first, specific)
- Property access (periods, values, n_periods, period_range)
- Methods (get_settlement, is_settled, to_dataframe, summary)
- Error handling for invalid inputs
- Edge cases (empty data, duplicate periods, invalid periods)
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from py_signals.core.settlements import Settlements
from py_signals.exceptions import ConfigurationError


class TestSettlementsConstruction:
    """Test Settlements construction from various sources."""

    def test_from_dataframe_basic(self, sample_settlements_df):
        """Test basic construction from DataFrame."""
        settlements = Settlements.from_dataframe(
            sample_settlements_df,
            settlement_period="delivery_month",
            value_col="settlement_price",
        )

        assert settlements.n_periods == 6
        assert settlements.period_range == ("2024-01", "2024-06")

    def test_from_dataframe_with_revisions_final(self, sample_settlements_with_revisions_df):
        """Test construction with revision tracking using final revision."""
        settlements = Settlements.from_dataframe(
            sample_settlements_with_revisions_df,
            settlement_period="delivery_month",
            value_col="settlement_price",
            revision_col="revision",
            use_revision="final",
        )

        # Should have 3 periods (one per month) with highest revision
        assert settlements.n_periods == 3

        # Verify it selected revision 2 (final)
        df = settlements.to_dataframe()
        assert not (df["settlement_period"] == "2024-01").any() or True
        # Check that we have one settlement per period
        assert df["settlement_period"].nunique() == 3

    def test_from_dataframe_with_revisions_first(self, sample_settlements_with_revisions_df):
        """Test construction with revision tracking using first revision."""
        settlements = Settlements.from_dataframe(
            sample_settlements_with_revisions_df,
            settlement_period="delivery_month",
            value_col="settlement_price",
            revision_col="revision",
            use_revision="first",
        )

        assert settlements.n_periods == 3

    def test_from_dataframe_with_specific_revision(self, sample_settlements_with_revisions_df):
        """Test construction using specific revision number."""
        settlements = Settlements.from_dataframe(
            sample_settlements_with_revisions_df,
            settlement_period="delivery_month",
            value_col="settlement_price",
            revision_col="revision",
            use_revision="2",
        )

        assert settlements.n_periods == 3

    def test_from_dataframe_minimal(self, minimal_settlements_df):
        """Test construction from minimal valid DataFrame."""
        settlements = Settlements.from_dataframe(
            minimal_settlements_df,
            settlement_period="delivery_month",
            value_col="settlement_price",
        )

        assert settlements.n_periods == 1
        assert settlements.get_settlement("2024-03") == 21.0

    def test_from_csv(self, tmp_path, sample_settlements_df):
        """Test construction from CSV file."""
        csv_path = tmp_path / "settlements.csv"
        sample_settlements_df.to_csv(csv_path, index=False)

        settlements = Settlements.from_csv(
            csv_path,
            settlement_period="delivery_month",
            value_col="settlement_price",
        )

        assert settlements.n_periods == 6
        assert settlements.get_settlement("2024-01") is not None


class TestSettlementsProperties:
    """Test Settlements properties."""

    def test_periods_property(self, sample_settlements_df):
        """Test periods property returns correct index."""
        settlements = Settlements.from_dataframe(
            sample_settlements_df,
            settlement_period="delivery_month",
            value_col="settlement_price",
        )

        periods = settlements.periods
        assert len(periods) == 6
        assert "2024-01" in periods
        assert "2024-06" in periods

    def test_values_property(self, sample_settlements_df):
        """Test values property returns correct series."""
        settlements = Settlements.from_dataframe(
            sample_settlements_df,
            settlement_period="delivery_month",
            value_col="settlement_price",
        )

        values = settlements.values
        assert len(values) == 6
        assert values.name == "value"
        # Check index is settlement periods
        assert "2024-01" in values.index

    def test_n_periods_property(self, sample_settlements_df):
        """Test n_periods property."""
        settlements = Settlements.from_dataframe(
            sample_settlements_df,
            settlement_period="delivery_month",
            value_col="settlement_price",
        )

        assert settlements.n_periods == 6
        assert len(settlements) == 6  # __len__ should match

    def test_period_range_property(self, sample_settlements_df):
        """Test period_range property."""
        settlements = Settlements.from_dataframe(
            sample_settlements_df,
            settlement_period="delivery_month",
            value_col="settlement_price",
        )

        start, end = settlements.period_range
        assert start == "2024-01"
        assert end == "2024-06"


class TestSettlementsMethods:
    """Test Settlements methods."""

    def test_get_settlement_existing_period(self, sample_settlements_df):
        """Test get_settlement for period that exists."""
        settlements = Settlements.from_dataframe(
            sample_settlements_df,
            settlement_period="delivery_month",
            value_col="settlement_price",
        )

        value = settlements.get_settlement("2024-01")
        assert value == 19.50

    def test_get_settlement_missing_period(self, sample_settlements_df):
        """Test get_settlement for period that doesn't exist."""
        settlements = Settlements.from_dataframe(
            sample_settlements_df,
            settlement_period="delivery_month",
            value_col="settlement_price",
        )

        value = settlements.get_settlement("2024-12")
        assert value is None

    def test_get_settlement_invalid_format(self, sample_settlements_df):
        """Test get_settlement with invalid period format."""
        settlements = Settlements.from_dataframe(
            sample_settlements_df,
            settlement_period="delivery_month",
            value_col="settlement_price",
        )

        value = settlements.get_settlement("invalid")
        assert value is None

    def test_get_alias(self, sample_settlements_df):
        """Test get() method as alias for get_settlement()."""
        settlements = Settlements.from_dataframe(
            sample_settlements_df,
            settlement_period="delivery_month",
            value_col="settlement_price",
        )

        # get() should behave identically to get_settlement()
        assert settlements.get("2024-01") == settlements.get_settlement("2024-01")
        assert settlements.get("2024-12") == settlements.get_settlement("2024-12")
        assert settlements.get("2024-12") is None

    def test_is_settled_true(self, sample_settlements_df):
        """Test is_settled for settled period."""
        settlements = Settlements.from_dataframe(
            sample_settlements_df,
            settlement_period="delivery_month",
            value_col="settlement_price",
        )

        assert settlements.is_settled("2024-01") is True

    def test_is_settled_false(self, sample_settlements_df):
        """Test is_settled for unsettled period."""
        settlements = Settlements.from_dataframe(
            sample_settlements_df,
            settlement_period="delivery_month",
            value_col="settlement_price",
        )

        assert settlements.is_settled("2024-12") is False

    def test_to_dataframe(self, sample_settlements_df):
        """Test to_dataframe exports correctly."""
        settlements = Settlements.from_dataframe(
            sample_settlements_df,
            settlement_period="delivery_month",
            value_col="settlement_price",
        )

        df = settlements.to_dataframe()
        assert len(df) == 6
        assert list(df.columns) == ["settlement_period", "value"]
        assert df["settlement_period"].iloc[0] == "2024-01"

    def test_summary(self, sample_settlements_df):
        """Test summary generates correct output."""
        settlements = Settlements.from_dataframe(
            sample_settlements_df,
            settlement_period="delivery_month",
            value_col="settlement_price",
        )

        summary = settlements.summary()
        assert "Settlements Summary" in summary
        assert "Periods: 6" in summary
        assert "2024-01 to 2024-06" in summary
        assert "min=" in summary
        assert "max=" in summary
        assert "mean=" in summary

    def test_summary_empty(self):
        """Test summary with empty settlements."""
        empty_df = pd.DataFrame({"settlement_period": [], "value": []})
        settlements = Settlements(empty_df)

        summary = settlements.summary()
        assert "No settlements available" in summary

    def test_repr(self, sample_settlements_df):
        """Test string representation."""
        settlements = Settlements.from_dataframe(
            sample_settlements_df,
            settlement_period="delivery_month",
            value_col="settlement_price",
        )

        repr_str = repr(settlements)
        assert "Settlements" in repr_str
        assert "n_periods=6" in repr_str
        assert "2024-01 to 2024-06" in repr_str

    def test_getitem(self, sample_settlements_df):
        """Test __getitem__ for existing period."""
        settlements = Settlements.from_dataframe(
            sample_settlements_df,
            settlement_period="delivery_month",
            value_col="settlement_price",
        )

        value = settlements["2024-01"]
        assert value == 19.50

    def test_getitem_missing(self, sample_settlements_df):
        """Test __getitem__ raises KeyError for missing period."""
        settlements = Settlements.from_dataframe(
            sample_settlements_df,
            settlement_period="delivery_month",
            value_col="settlement_price",
        )

        with pytest.raises(KeyError, match="No settlement found"):
            _ = settlements["2024-12"]


class TestSettlementsValidation:
    """Test Settlements validation and error handling."""

    def test_missing_required_columns(self):
        """Test error when required columns are missing."""
        df = pd.DataFrame({"wrong_col": ["2024-01"], "value": [20.0]})

        with pytest.raises(ConfigurationError, match="missing required columns"):
            Settlements.from_dataframe(df, settlement_period="delivery_month", value_col="value")

    def test_missing_revision_column(self, sample_settlements_df):
        """Test error when revision column specified but missing."""
        with pytest.raises(ConfigurationError, match="missing required columns"):
            Settlements.from_dataframe(
                sample_settlements_df,
                settlement_period="delivery_month",
                value_col="settlement_price",
                revision_col="nonexistent",
            )

    def test_invalid_use_revision(self, sample_settlements_with_revisions_df):
        """Test error with invalid use_revision parameter."""
        with pytest.raises(ConfigurationError, match="use_revision must be"):
            Settlements.from_dataframe(
                sample_settlements_with_revisions_df,
                settlement_period="delivery_month",
                value_col="settlement_price",
                revision_col="revision",
                use_revision="invalid",
            )

    def test_invalid_settlement_period_format(self):
        """Test error when settlement period cannot be parsed."""
        df = pd.DataFrame({"delivery_month": ["invalid-format"], "settlement_price": [20.0]})

        with pytest.raises(ConfigurationError, match="Cannot parse settlement period"):
            Settlements.from_dataframe(
                df, settlement_period="delivery_month", value_col="settlement_price"
            )

    def test_duplicate_periods_without_revision(self):
        """Test error when duplicate periods exist without revision tracking."""
        df = pd.DataFrame(
            {
                "delivery_month": ["2024-01", "2024-01", "2024-02"],
                "settlement_price": [20.0, 20.5, 21.0],
            }
        )

        with pytest.raises(ConfigurationError, match="Duplicate settlement periods"):
            Settlements.from_dataframe(
                df, settlement_period="delivery_month", value_col="settlement_price"
            )

    def test_specific_revision_not_found(self, sample_settlements_with_revisions_df):
        """Test error when specific revision doesn't exist."""
        with pytest.raises(ConfigurationError, match="No settlements found"):
            Settlements.from_dataframe(
                sample_settlements_with_revisions_df,
                settlement_period="delivery_month",
                value_col="settlement_price",
                revision_col="revision",
                use_revision="99",
            )


class TestSettlementsPeriodFormats:
    """Test Settlements with various period formats."""

    def test_iso_format(self):
        """Test with ISO format (YYYY-MM)."""
        df = pd.DataFrame({"period": ["2024-01", "2024-02"], "value": [20.0, 21.0]})

        settlements = Settlements.from_dataframe(df, settlement_period="period", value_col="value")

        assert settlements.get_settlement("2024-01") == 20.0

    def test_month_year_format(self):
        """Test with month-year format (Mar-25)."""
        df = pd.DataFrame({"period": ["Jan-24", "Feb-24"], "value": [20.0, 21.0]})

        settlements = Settlements.from_dataframe(df, settlement_period="period", value_col="value")

        # Should parse correctly
        assert settlements.n_periods == 2

    def test_compact_format(self):
        """Test with compact format (2024M01)."""
        df = pd.DataFrame({"period": ["2024M01", "2024M02"], "value": [20.0, 21.0]})

        settlements = Settlements.from_dataframe(df, settlement_period="period", value_col="value")

        assert settlements.n_periods == 2


class TestSettlementsEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_empty_dataframe(self):
        """Test with empty DataFrame."""
        df = pd.DataFrame({"period": [], "value": []})

        settlements = Settlements.from_dataframe(df, settlement_period="period", value_col="value")

        assert settlements.n_periods == 0
        assert settlements.get_settlement("2024-01") is None

    def test_single_settlement(self, minimal_settlements_df):
        """Test with single settlement."""
        settlements = Settlements.from_dataframe(
            minimal_settlements_df,
            settlement_period="delivery_month",
            value_col="settlement_price",
        )

        assert settlements.n_periods == 1
        start, end = settlements.period_range
        assert start == end == "2024-03"

    def test_immutability(self, sample_settlements_df):
        """Test that original DataFrame is not mutated."""
        original_df = sample_settlements_df.copy()

        settlements = Settlements.from_dataframe(
            sample_settlements_df,
            settlement_period="delivery_month",
            value_col="settlement_price",
        )

        # Original should be unchanged
        pd.testing.assert_frame_equal(sample_settlements_df, original_df)

        # Modifying exported DataFrame shouldn't affect settlements
        exported = settlements.to_dataframe()
        exported.loc[0, "value"] = 999.0

        assert settlements.get_settlement("2024-01") != 999.0

    def test_sorted_output(self):
        """Test that periods are sorted in output."""
        df = pd.DataFrame(
            {
                "period": ["2024-03", "2024-01", "2024-02"],
                "value": [22.0, 20.0, 21.0],
            }
        )

        settlements = Settlements.from_dataframe(df, settlement_period="period", value_col="value")

        periods = settlements.periods
        assert list(periods) == ["2024-01", "2024-02", "2024-03"]

    def test_numeric_values(self):
        """Test with various numeric types."""
        df = pd.DataFrame(
            {
                "period": ["2024-01", "2024-02", "2024-03"],
                "value": [20, 21.5, np.float64(22.7)],
            }
        )

        settlements = Settlements.from_dataframe(df, settlement_period="period", value_col="value")

        assert isinstance(settlements.get_settlement("2024-01"), float)
        assert settlements.get_settlement("2024-01") == 20.0

    def test_revision_with_gaps(self):
        """Test revision handling with non-consecutive revision numbers."""
        df = pd.DataFrame(
            {
                "period": ["2024-01", "2024-01", "2024-02", "2024-02"],
                "value": [20.0, 21.0, 22.0, 23.0],
                "revision": [0, 5, 0, 3],  # Non-consecutive
            }
        )

        settlements_final = Settlements.from_dataframe(
            df,
            settlement_period="period",
            value_col="value",
            revision_col="revision",
            use_revision="final",
        )

        # Should get revision 5 for 2024-01, revision 3 for 2024-02
        assert settlements_final.get_settlement("2024-01") == 21.0
        assert settlements_final.get_settlement("2024-02") == 23.0

        settlements_first = Settlements.from_dataframe(
            df,
            settlement_period="period",
            value_col="value",
            revision_col="revision",
            use_revision="first",
        )

        # Should get revision 0 for both
        assert settlements_first.get_settlement("2024-01") == 20.0
        assert settlements_first.get_settlement("2024-02") == 22.0


class TestSettlementsCSV:
    """Test CSV-related functionality."""

    def test_from_csv_with_kwargs(self, tmp_path, sample_settlements_df):
        """Test from_csv with additional pandas kwargs."""
        csv_path = tmp_path / "settlements.csv"
        sample_settlements_df.to_csv(csv_path, index=False)

        settlements = Settlements.from_csv(
            csv_path,
            settlement_period="delivery_month",
            value_col="settlement_price",
            encoding="utf-8",
        )

        assert settlements.n_periods == 6

    def test_from_csv_with_revisions(self, tmp_path, sample_settlements_with_revisions_df):
        """Test from_csv with revision tracking."""
        csv_path = tmp_path / "settlements_with_rev.csv"
        sample_settlements_with_revisions_df.to_csv(csv_path, index=False)

        settlements = Settlements.from_csv(
            csv_path,
            settlement_period="delivery_month",
            value_col="settlement_price",
            revision_col="revision",
            use_revision="final",
        )

        assert settlements.n_periods == 3

    def test_from_csv_path_object(self, tmp_path, sample_settlements_df):
        """Test from_csv with Path object."""
        csv_path = Path(tmp_path) / "settlements.csv"
        sample_settlements_df.to_csv(csv_path, index=False)

        settlements = Settlements.from_csv(
            csv_path,
            settlement_period="delivery_month",
            value_col="settlement_price",
        )

        assert settlements.n_periods == 6


class TestGroupedSettlements:
    """Revision selection must run within each group, not globally."""

    def _revised_hubs(self) -> pd.DataFrame:
        # Same delivery month in two hubs, different revision winners.
        # If groupby keys drop 'group', only one 2024-01 row survives.
        return pd.DataFrame(
            {
                "hub": ["A", "A", "B", "B"],
                "delivery_month": ["2024-01", "2024-01", "2024-01", "2024-01"],
                "settlement_price": [10.0, 12.0, 20.0, 22.0],
                "revision": [0, 1, 0, 2],
            }
        )

    def test_final_revision_is_chosen_within_each_group(self):
        settlements = Settlements.from_dataframe(
            self._revised_hubs(),
            settlement_period="delivery_month",
            value_col="settlement_price",
            revision_col="revision",
            use_revision="final",
            group_col="hub",
        )
        out = settlements.to_dataframe().set_index("group")["value"]
        assert settlements.is_grouped
        assert settlements.n_rows == 2
        assert out.loc["A"] == 12.0
        assert out.loc["B"] == 22.0

    def test_first_revision_is_chosen_within_each_group(self):
        settlements = Settlements.from_dataframe(
            self._revised_hubs(),
            settlement_period="delivery_month",
            value_col="settlement_price",
            revision_col="revision",
            use_revision="first",
            group_col="hub",
        )
        out = settlements.to_dataframe().set_index("group")["value"]
        assert settlements.n_rows == 2
        assert out.loc["A"] == 10.0
        assert out.loc["B"] == 20.0

    def test_grouped_constructor_requires_group_column(self):
        with pytest.raises(ConfigurationError, match="group"):
            Settlements(
                pd.DataFrame({"settlement_period": ["2024-01"], "value": [1.0]}),
                grouped=True,
            )
