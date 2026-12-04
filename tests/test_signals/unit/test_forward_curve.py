"""
Tests for ForwardCurve class.
"""

import pandas as pd
import pytest

from py_signals.core.forward_curve import ForwardCurve
from py_signals.exceptions import ConfigurationError


class TestForwardCurveCreation:
    """Test ForwardCurve creation and initialization."""

    def test_from_dataframe_basic(self):
        """Test basic creation from DataFrame."""
        df = pd.DataFrame(
            {
                "date": ["2025-01-15", "2025-01-15", "2025-01-16"],
                "contract": ["2025-03", "2025-04", "2025-03"],
                "price": [75.50, 76.25, 75.75],
            }
        )

        curve = ForwardCurve.from_dataframe(
            df, observation_date="date", target_period="contract", value_col="price"
        )

        assert curve.n_rows == 3
        assert len(curve) == 3
        assert curve.roll_convention == "last_business_day"
        assert curve.calendar is None

    def test_from_dataframe_with_roll_convention(self):
        """Test creation with different roll conventions."""
        df = pd.DataFrame(
            {
                "date": ["2025-01-15"],
                "contract": ["2025-03"],
                "price": [75.50],
            }
        )

        # Test valid conventions
        for convention in ["last_business_day", "first_notice", "custom"]:
            curve = ForwardCurve.from_dataframe(
                df,
                observation_date="date",
                target_period="contract",
                value_col="price",
                roll_convention=convention,
            )
            assert curve.roll_convention == convention

    def test_from_dataframe_with_calendar(self):
        """Test creation with exchange calendar."""
        df = pd.DataFrame(
            {
                "date": ["2025-01-15"],
                "contract": ["2025-03"],
                "price": [75.50],
            }
        )

        curve = ForwardCurve.from_dataframe(
            df,
            observation_date="date",
            target_period="contract",
            value_col="price",
            calendar="NYMEX",
        )

        assert curve.calendar == "NYMEX"

    def test_from_dataframe_invalid_roll_convention(self):
        """Test that invalid roll convention raises error."""
        df = pd.DataFrame(
            {
                "date": ["2025-01-15"],
                "contract": ["2025-03"],
                "price": [75.50],
            }
        )

        with pytest.raises(ConfigurationError, match="Invalid roll_convention"):
            ForwardCurve.from_dataframe(
                df,
                observation_date="date",
                target_period="contract",
                value_col="price",
                roll_convention="invalid_convention",
            )

    def test_from_dataframe_missing_columns(self):
        """Test that missing columns raise error."""
        df = pd.DataFrame(
            {
                "date": ["2025-01-15"],
                "price": [75.50],
            }
        )

        with pytest.raises(ConfigurationError, match="missing required columns"):
            ForwardCurve.from_dataframe(
                df,
                observation_date="date",
                target_period="contract",  # Missing!
                value_col="price",
            )

    def test_from_dataframe_invalid_date_column(self):
        """Test that invalid date column raises error."""
        df = pd.DataFrame(
            {
                "date": ["not-a-date", "also-not-a-date"],
                "contract": ["2025-03", "2025-04"],
                "price": [75.50, 76.25],
            }
        )

        with pytest.raises(ConfigurationError, match="cannot be converted to datetime"):
            ForwardCurve.from_dataframe(
                df, observation_date="date", target_period="contract", value_col="price"
            )

    def test_from_csv(self, tmp_path):
        """Test creation from CSV file."""
        csv_file = tmp_path / "forward_curve.csv"
        df = pd.DataFrame(
            {
                "date": ["2025-01-15", "2025-01-15", "2025-01-16"],
                "contract": ["2025-03", "2025-04", "2025-03"],
                "price": [75.50, 76.25, 75.75],
            }
        )
        df.to_csv(csv_file, index=False)

        curve = ForwardCurve.from_csv(
            csv_file,
            observation_date="date",
            target_period="contract",
            value_col="price",
        )

        assert curve.n_rows == 3
        # Sorted by date then contract: (2025-01-15, 2025-03), (2025-01-15, 2025-04), (2025-01-16, 2025-03)
        assert curve.values.tolist() == [75.50, 76.25, 75.75]

    def test_from_csv_file_not_found(self, tmp_path):
        """Test that missing CSV file raises error."""
        csv_file = tmp_path / "nonexistent.csv"

        with pytest.raises(ConfigurationError, match="Failed to read CSV"):
            ForwardCurve.from_csv(
                csv_file,
                observation_date="date",
                target_period="contract",
                value_col="price",
            )


class TestForwardCurveProperties:
    """Test ForwardCurve properties."""

    @pytest.fixture
    def sample_curve(self):
        """Create a sample forward curve for testing."""
        df = pd.DataFrame(
            {
                "date": [
                    "2025-01-15",
                    "2025-01-15",
                    "2025-01-15",
                    "2025-01-16",
                    "2025-01-16",
                ],
                "contract": ["2025-03", "2025-04", "2025-05", "2025-03", "2025-04"],
                "price": [75.50, 76.25, 77.00, 75.75, 76.50],
            }
        )
        return ForwardCurve.from_dataframe(
            df, observation_date="date", target_period="contract", value_col="price"
        )

    def test_observation_dates(self, sample_curve):
        """Test observation_dates property."""
        dates = sample_curve.observation_dates
        assert len(dates) == 5
        assert pd.api.types.is_datetime64_any_dtype(dates)
        assert dates.nunique() == 2

    def test_values_array_mutation_does_not_affect_internal_state(self, sample_curve):
        """Property accessors must not expose writable views into _data."""
        original = float(sample_curve.values.iloc[0])
        sample_curve.values.array[0] = original - 999.0
        assert float(sample_curve.values.iloc[0]) == original
        assert float(sample_curve.to_dataframe().iloc[0]["price"]) == original

    def test_target_periods(self, sample_curve):
        """Test target_periods property."""
        periods = sample_curve.target_periods
        assert len(periods) == 5
        assert set(periods.unique()) == {"2025-03", "2025-04", "2025-05"}

    def test_values(self, sample_curve):
        """Test values property."""
        values = sample_curve.values
        assert len(values) == 5
        assert values.min() == 75.50
        assert values.max() == 77.00

    def test_n_rows(self, sample_curve):
        """Test n_rows property."""
        assert sample_curve.n_rows == 5
        assert len(sample_curve) == 5

    def test_date_range(self, sample_curve):
        """Test date_range property."""
        start, end = sample_curve.date_range
        assert start == pd.Timestamp("2025-01-15")
        assert end == pd.Timestamp("2025-01-16")


class TestForwardCurveFiltering:
    """Test ForwardCurve filtering methods."""

    @pytest.fixture
    def sample_curve(self):
        """Create a sample forward curve for testing."""
        df = pd.DataFrame(
            {
                "date": [
                    "2025-01-15",
                    "2025-01-15",
                    "2025-01-15",
                    "2025-01-16",
                    "2025-01-16",
                    "2025-01-17",
                ],
                "contract": [
                    "2025-03",
                    "2025-04",
                    "2025-05",
                    "2025-03",
                    "2025-04",
                    "2025-03",
                ],
                "price": [75.50, 76.25, 77.00, 75.75, 76.50, 75.90],
            }
        )
        return ForwardCurve.from_dataframe(
            df, observation_date="date", target_period="contract", value_col="price"
        )

    def test_as_of_single_date(self, sample_curve):
        """Test as_of() PIT cutoff on a single observation day."""
        curve_jan15 = sample_curve.as_of("2025-01-15")

        assert curve_jan15.n_rows == 3
        assert curve_jan15.observation_dates.max() == pd.Timestamp("2025-01-15")
        assert set(curve_jan15.target_periods.unique()) == {
            "2025-03",
            "2025-04",
            "2025-05",
        }

    def test_as_of_pit_includes_prior_observation_dates(self, sample_curve):
        """as_of uses <= semantics and includes all dates up to the cutoff."""
        curve_jan16 = sample_curve.as_of("2025-01-16")

        assert curve_jan16.n_rows == 5
        assert set(curve_jan16.observation_dates.dt.normalize().unique()) == {
            pd.Timestamp("2025-01-15"),
            pd.Timestamp("2025-01-16"),
        }

    def test_as_of_returns_new_instance(self, sample_curve):
        """Test that as_of() returns a new instance (immutable)."""
        curve_jan15 = sample_curve.as_of("2025-01-15")

        assert curve_jan15 is not sample_curve
        assert sample_curve.n_rows == 6  # Original unchanged
        assert curve_jan15.n_rows == 3

    def test_as_of_no_matches(self, sample_curve):
        """Test as_of() with cutoff before any observations."""
        curve_empty = sample_curve.as_of("2025-01-01")

        assert curve_empty.n_rows == 0

    def test_as_of_invalid_date(self, sample_curve):
        """Test as_of() with invalid date string."""
        with pytest.raises(ConfigurationError, match="Cannot convert date"):
            sample_curve.as_of("not-a-date")

    def test_at_target_single_period(self, sample_curve):
        """Test at_target() with single period."""
        curve_march = sample_curve.at_target("2025-03")

        assert curve_march.n_rows == 3
        assert curve_march.target_periods.nunique() == 1
        assert curve_march.target_periods.iloc[0] == "2025-03"

    def test_at_target_multiple_periods(self, sample_curve):
        """Test at_target() with multiple periods."""
        curve_q1 = sample_curve.at_target(["2025-03", "2025-04"])

        assert curve_q1.n_rows == 5
        assert set(curve_q1.target_periods.unique()) == {"2025-03", "2025-04"}

    def test_at_target_returns_new_instance(self, sample_curve):
        """Test that at_target() returns a new instance (immutable)."""
        curve_march = sample_curve.at_target("2025-03")

        assert curve_march is not sample_curve
        assert sample_curve.n_rows == 6  # Original unchanged
        assert curve_march.n_rows == 3

    def test_at_target_no_matches(self, sample_curve):
        """Test at_target() with period that has no matches."""
        curve_empty = sample_curve.at_target("2030-12")

        assert curve_empty.n_rows == 0

    def test_chained_filtering(self, sample_curve):
        """Test chaining as_of() and at_target()."""
        curve_filtered = sample_curve.as_of("2025-01-15").at_target("2025-03")

        assert curve_filtered.n_rows == 1
        assert curve_filtered.values.iloc[0] == 75.50


class TestForwardCurveExport:
    """Test ForwardCurve export methods."""

    @pytest.fixture
    def sample_curve(self):
        """Create a sample forward curve for testing."""
        df = pd.DataFrame(
            {
                "date": ["2025-01-15", "2025-01-15", "2025-01-16"],
                "contract": ["2025-03", "2025-04", "2025-03"],
                "price": [75.50, 76.25, 75.75],
            }
        )
        return ForwardCurve.from_dataframe(
            df, observation_date="date", target_period="contract", value_col="price"
        )

    def test_to_dataframe(self, sample_curve):
        """Test to_dataframe() export."""
        df = sample_curve.to_dataframe()

        assert isinstance(df, pd.DataFrame)
        assert len(df) == 3
        assert "date" in df.columns
        assert "contract" in df.columns
        assert "price" in df.columns

    def test_to_dataframe_returns_copy(self, sample_curve):
        """Test that to_dataframe() returns a copy."""
        df = sample_curve.to_dataframe()
        df.loc[0, "price"] = 999.99

        # Original should be unchanged
        assert sample_curve.values.iloc[0] != 999.99

    def test_summary(self, sample_curve):
        """Test summary() text output."""
        summary = sample_curve.summary()

        assert "ForwardCurve Summary" in summary
        assert "Total rows: 3" in summary
        assert "Unique observation dates: 2" in summary
        assert "Unique target periods: 2" in summary
        assert "Roll convention: last_business_day" in summary
        assert "Calendar: None" in summary
        assert "Value statistics:" in summary

    def test_summary_with_calendar(self):
        """Test summary() with exchange calendar."""
        df = pd.DataFrame(
            {
                "date": ["2025-01-15"],
                "contract": ["2025-03"],
                "price": [75.50],
            }
        )
        curve = ForwardCurve.from_dataframe(
            df,
            observation_date="date",
            target_period="contract",
            value_col="price",
            calendar="ICE",
        )

        summary = curve.summary()
        assert "Calendar: ICE" in summary


class TestForwardCurveHorizon:
    """Test ForwardCurve horizon calculation."""

    @pytest.fixture
    def sample_curve(self):
        """Create a sample forward curve for testing."""
        df = pd.DataFrame(
            {
                "date": ["2025-01-15", "2025-01-15", "2025-01-15"],
                "contract": ["2025-02", "2025-03", "2025-04"],
                "price": [74.50, 75.50, 76.25],
            }
        )
        return ForwardCurve.from_dataframe(
            df, observation_date="date", target_period="contract", value_col="price"
        )

    def test_add_horizon_column(self, sample_curve):
        """Test add_horizon_column() method."""
        curve_with_horizon = sample_curve.add_horizon_column()

        assert "horizon" in curve_with_horizon.to_dataframe().columns
        assert curve_with_horizon.n_rows == 3

        df = curve_with_horizon.to_dataframe()
        # Observation is 2025-01-15, so:
        # 2025-02 is M+1 (1 month away)
        # 2025-03 is M+2 (2 months away)
        # 2025-04 is M+3 (3 months away)
        assert df.iloc[0]["horizon"] == 1
        assert df.iloc[1]["horizon"] == 2
        assert df.iloc[2]["horizon"] == 3

    def test_add_horizon_column_custom_name(self, sample_curve):
        """Test add_horizon_column() with custom column name."""
        curve_with_horizon = sample_curve.add_horizon_column(horizon_col="months_ahead")

        df = curve_with_horizon.to_dataframe()
        assert "months_ahead" in df.columns
        assert "horizon" not in df.columns

    def test_add_horizon_returns_new_instance(self, sample_curve):
        """Test that add_horizon_column() returns a new instance."""
        curve_with_horizon = sample_curve.add_horizon_column()

        assert curve_with_horizon is not sample_curve
        assert "horizon" not in sample_curve.to_dataframe().columns


class TestForwardCurveRepr:
    """Test ForwardCurve string representations."""

    def test_repr(self):
        """Test __repr__() method."""
        df = pd.DataFrame(
            {
                "date": ["2025-01-15", "2025-01-16"],
                "contract": ["2025-03", "2025-03"],
                "price": [75.50, 75.75],
            }
        )
        curve = ForwardCurve.from_dataframe(
            df, observation_date="date", target_period="contract", value_col="price"
        )

        repr_str = repr(curve)
        assert "ForwardCurve" in repr_str
        assert "n_rows=2" in repr_str
        assert "2025-01-15" in repr_str
        assert "2025-01-16" in repr_str
        assert "last_business_day" in repr_str


class TestForwardCurveEdgeCases:
    """Test edge cases and special scenarios."""

    def test_empty_dataframe(self):
        """Test creation with empty DataFrame."""
        df = pd.DataFrame(
            {
                "date": pd.Series([], dtype="datetime64[ns]"),
                "contract": pd.Series([], dtype=str),
                "price": pd.Series([], dtype=float),
            }
        )
        curve = ForwardCurve.from_dataframe(
            df, observation_date="date", target_period="contract", value_col="price"
        )

        assert curve.n_rows == 0
        assert len(curve) == 0

    def test_single_row(self):
        """Test with single row of data."""
        df = pd.DataFrame(
            {
                "date": ["2025-01-15"],
                "contract": ["2025-03"],
                "price": [75.50],
            }
        )
        curve = ForwardCurve.from_dataframe(
            df, observation_date="date", target_period="contract", value_col="price"
        )

        assert curve.n_rows == 1
        assert curve.values.iloc[0] == 75.50

    def test_duplicate_rows(self):
        """Test with duplicate rows (should be preserved)."""
        df = pd.DataFrame(
            {
                "date": ["2025-01-15", "2025-01-15"],
                "contract": ["2025-03", "2025-03"],
                "price": [75.50, 75.50],
            }
        )
        curve = ForwardCurve.from_dataframe(
            df, observation_date="date", target_period="contract", value_col="price"
        )

        assert curve.n_rows == 2

    def test_unsorted_data(self):
        """Test that data is automatically sorted."""
        df = pd.DataFrame(
            {
                "date": ["2025-01-16", "2025-01-15", "2025-01-15"],
                "contract": ["2025-03", "2025-04", "2025-03"],
                "price": [75.75, 76.25, 75.50],
            }
        )
        curve = ForwardCurve.from_dataframe(
            df, observation_date="date", target_period="contract", value_col="price"
        )

        # Should be sorted by date then contract
        df_out = curve.to_dataframe()
        assert df_out.iloc[0]["date"] == pd.Timestamp("2025-01-15")
        assert df_out.iloc[0]["contract"] == "2025-03"
        assert df_out.iloc[1]["date"] == pd.Timestamp("2025-01-15")
        assert df_out.iloc[1]["contract"] == "2025-04"
        assert df_out.iloc[2]["date"] == pd.Timestamp("2025-01-16")

    def test_different_period_formats(self):
        """Test with various target period string formats."""
        df = pd.DataFrame(
            {
                "date": ["2025-01-15", "2025-01-15", "2025-01-15"],
                "contract": ["2025-03", "Mar-25", "2025M04"],
                "price": [75.50, 76.25, 77.00],
            }
        )
        curve = ForwardCurve.from_dataframe(
            df, observation_date="date", target_period="contract", value_col="price"
        )

        # All formats should be stored as-is (parsing happens in horizon calculation)
        periods = set(curve.target_periods.unique())
        assert periods == {"2025-03", "Mar-25", "2025M04"}

    def test_extra_columns_preserved(self):
        """Test that extra columns in DataFrame are preserved."""
        df = pd.DataFrame(
            {
                "date": ["2025-01-15", "2025-01-16"],
                "contract": ["2025-03", "2025-03"],
                "price": [75.50, 75.75],
                "volume": [1000, 1500],
                "source": ["CME", "CME"],
            }
        )
        curve = ForwardCurve.from_dataframe(
            df, observation_date="date", target_period="contract", value_col="price"
        )

        df_out = curve.to_dataframe()
        assert "volume" in df_out.columns
        assert "source" in df_out.columns
        assert df_out["volume"].tolist() == [1000, 1500]
