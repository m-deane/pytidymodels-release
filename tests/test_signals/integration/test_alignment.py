"""
Tests for the alignment module.

Tests the align() function that merges VintagedForecast with ForwardCurve
and optional Settlements into a DivergencePanel.
"""

import pandas as pd
import pytest

from py_signals.core.alignment import align
from py_signals.core.forward_curve import ForwardCurve
from py_signals.core.settlements import Settlements
from py_signals.core.vintaged_forecast import VintagedForecast
from py_signals.exceptions import AlignmentError, VintageIntegrityError


class TestAlign:
    """Test suite for align() function."""

    @pytest.fixture
    def sample_fundamentals(self) -> VintagedForecast:
        """Create sample fundamental forecasts."""
        df = pd.DataFrame(
            {
                "observation_date": ["2025-01-15", "2025-01-15", "2025-01-16"],
                "data_vintage": ["2025-01-10", "2025-01-10", "2025-01-15"],
                "target_period": ["2025-03", "2025-04", "2025-03"],
                "value": [45.2, 46.8, 45.5],
            }
        )
        return VintagedForecast.from_dataframe(df)

    @pytest.fixture
    def sample_forwards(self) -> ForwardCurve:
        """Create sample forward curve."""
        df = pd.DataFrame(
            {
                "date": ["2025-01-15", "2025-01-15", "2025-01-16"],
                "contract": ["2025-03", "2025-04", "2025-03"],
                "price": [43.0, 44.5, 43.2],
            }
        )
        return ForwardCurve.from_dataframe(
            df, observation_date="date", target_period="contract", value_col="price"
        )

    @pytest.fixture
    def sample_settlements(self) -> Settlements:
        """Create sample settlements."""
        df = pd.DataFrame({"period": ["2025-01", "2025-02"], "settlement": [42.5, 43.1]})
        return Settlements.from_dataframe(df, settlement_period="period", value_col="settlement")

    def test_basic_alignment(
        self, sample_fundamentals: VintagedForecast, sample_forwards: ForwardCurve
    ) -> None:
        """Test basic alignment of fundamentals and forwards."""
        panel = align(sample_fundamentals, sample_forwards)

        assert panel.n_rows == 3
        assert "observation_date" in panel.to_dataframe().columns
        assert "target_period" in panel.to_dataframe().columns
        assert "fundamental_value" in panel.to_dataframe().columns
        assert "forward_value" in panel.to_dataframe().columns
        assert "relative_horizon" in panel.to_dataframe().columns
        assert "data_vintage" in panel.to_dataframe().columns

    def test_alignment_with_settlements(
        self,
        sample_fundamentals: VintagedForecast,
        sample_forwards: ForwardCurve,
        sample_settlements: Settlements,
    ) -> None:
        """Test alignment including settlements."""
        panel = align(sample_fundamentals, sample_forwards, sample_settlements)

        df = panel.to_dataframe()
        assert "settlement_value" in df.columns

        # Should have settlement_value as NaN for future periods
        future_mask = df["target_period"] == "2025-03"
        assert df.loc[future_mask, "settlement_value"].isna().all()

    def test_relative_horizon_computation(
        self, sample_fundamentals: VintagedForecast, sample_forwards: ForwardCurve
    ) -> None:
        """Test that relative_horizon is computed correctly."""
        panel = align(sample_fundamentals, sample_forwards)
        df = panel.to_dataframe()

        # For observation_date=2025-01-15 and target_period=2025-03
        # horizon should be 2 (M+2)
        jan15_mar = df[
            (df["observation_date"] == pd.Timestamp("2025-01-15"))
            & (df["target_period"] == "2025-03")
        ]
        assert len(jan15_mar) > 0
        assert jan15_mar.iloc[0]["relative_horizon"] == 2

        # For observation_date=2025-01-15 and target_period=2025-04
        # horizon should be 3 (M+3)
        jan15_apr = df[
            (df["observation_date"] == pd.Timestamp("2025-01-15"))
            & (df["target_period"] == "2025-04")
        ]
        assert len(jan15_apr) > 0
        assert jan15_apr.iloc[0]["relative_horizon"] == 3

    def test_vintage_lag_filters_without_mutating_vintage(
        self, sample_fundamentals: VintagedForecast, sample_forwards: ForwardCurve
    ) -> None:
        """Vintage lag excludes rows conservatively without rewriting data_vintage."""
        panel = align(sample_fundamentals, sample_forwards, vintage_lag_days=2)
        df = panel.to_dataframe()
        fund_df = sample_fundamentals.to_dataframe()

        # obs=2025-01-16, vintage=2025-01-15 fails lag=2 cutoff (2025-01-14)
        assert len(df) == 2

        for _, row in df.iterrows():
            match = fund_df[
                (fund_df["observation_date"] == row["observation_date"])
                & (fund_df["target_period"] == row["target_period"])
            ]
            assert len(match) == 1
            assert row["data_vintage"] == match.iloc[0]["data_vintage"]
            cutoff = row["observation_date"].normalize() - pd.Timedelta(days=2)
            assert row["data_vintage"].normalize() <= cutoff

    def test_vintage_lag_does_not_wash_look_ahead(self) -> None:
        """Look-ahead fundamentals must still fail when validate=True, even with lag."""
        df_fund = pd.DataFrame(
            {
                "observation_date": ["2025-01-15"],
                "data_vintage": ["2025-01-20"],
                "target_period": ["2025-03"],
                "value": [45.2],
            }
        )
        fundamentals = VintagedForecast.from_dataframe(df_fund, validate=False)

        df_fwd = pd.DataFrame({"date": ["2025-01-15"], "contract": ["2025-03"], "price": [43.0]})
        forwards = ForwardCurve.from_dataframe(
            df_fwd, observation_date="date", target_period="contract", value_col="price"
        )

        with pytest.raises(VintageIntegrityError, match="Vintage integrity violated"):
            align(fundamentals, forwards, vintage_lag_days=1, validate=True)

    def test_inner_join(
        self, sample_fundamentals: VintagedForecast, sample_forwards: ForwardCurve
    ) -> None:
        """Test inner join (default) keeps only matching rows."""
        # Create forwards with only one matching period
        df_fwd = pd.DataFrame(
            {
                "date": ["2025-01-15"],
                "contract": ["2025-03"],
                "price": [43.0],
            }
        )
        forwards_partial = ForwardCurve.from_dataframe(
            df_fwd, observation_date="date", target_period="contract", value_col="price"
        )

        panel = align(sample_fundamentals, forwards_partial, how="inner")

        # Should only have one row (2025-01-15, 2025-03)
        # since that's the only match
        df = panel.to_dataframe()
        assert len(df) == 1
        assert df.iloc[0]["target_period"] == "2025-03"

    def test_left_join(
        self, sample_fundamentals: VintagedForecast, sample_forwards: ForwardCurve
    ) -> None:
        """Test left join keeps all fundamental rows."""
        # Create forwards with only one matching period
        df_fwd = pd.DataFrame(
            {
                "date": ["2025-01-15"],
                "contract": ["2025-03"],
                "price": [43.0],
            }
        )
        forwards_partial = ForwardCurve.from_dataframe(
            df_fwd, observation_date="date", target_period="contract", value_col="price"
        )

        panel = align(sample_fundamentals, forwards_partial, how="left")

        # Should have all 3 fundamental rows
        df = panel.to_dataframe()
        assert len(df) == 3

        # Rows without forward match should have NaN forward_value
        no_match = df[df["target_period"] == "2025-04"]
        assert no_match.iloc[0]["forward_value"] != no_match.iloc[0]["forward_value"]  # NaN check

    def test_outer_join(
        self, sample_fundamentals: VintagedForecast, sample_forwards: ForwardCurve
    ) -> None:
        """Test outer join keeps all rows from both."""
        # Create forwards with an extra period not in fundamentals
        df_fwd = pd.DataFrame(
            {
                "date": ["2025-01-15", "2025-01-15"],
                "contract": ["2025-03", "2025-05"],  # 2025-05 only in forwards
                "price": [43.0, 45.0],
            }
        )
        forwards_extra = ForwardCurve.from_dataframe(
            df_fwd, observation_date="date", target_period="contract", value_col="price"
        )

        panel = align(sample_fundamentals, forwards_extra, how="outer")
        df = panel.to_dataframe()

        # Should have rows from both
        assert len(df) >= 3  # At least the 3 fundamental rows
        assert "2025-05" in df["target_period"].values

    def test_no_matching_rows_raises_error(self) -> None:
        """Test that alignment with no matching rows raises AlignmentError."""
        # Create non-overlapping datasets
        df_fund = pd.DataFrame(
            {
                "observation_date": ["2025-01-15"],
                "data_vintage": ["2025-01-10"],
                "target_period": ["2025-03"],
                "value": [45.2],
            }
        )
        fundamentals = VintagedForecast.from_dataframe(df_fund)

        df_fwd = pd.DataFrame(
            {
                "date": ["2025-02-15"],  # Different date
                "contract": ["2025-06"],  # Different period
                "price": [43.0],
            }
        )
        forwards = ForwardCurve.from_dataframe(
            df_fwd, observation_date="date", target_period="contract", value_col="price"
        )

        with pytest.raises(AlignmentError, match="No matching rows found"):
            align(fundamentals, forwards)

    def test_vintage_integrity_violation_raises_error(self) -> None:
        """Test that vintage integrity violations raise VintageIntegrityError."""
        # Create fundamentals with future data vintage
        df_fund = pd.DataFrame(
            {
                "observation_date": ["2025-01-15"],
                "data_vintage": ["2025-01-20"],  # Future vintage!
                "target_period": ["2025-03"],
                "value": [45.2],
            }
        )

        # This should raise on construction
        with pytest.raises(VintageIntegrityError):
            VintagedForecast.from_dataframe(df_fund)

    def test_invalid_match_on_raises_error(
        self, sample_fundamentals: VintagedForecast, sample_forwards: ForwardCurve
    ) -> None:
        """Test that invalid match_on parameter raises AlignmentError."""
        with pytest.raises(AlignmentError, match="match_on must include"):
            align(sample_fundamentals, sample_forwards, match_on=["observation_date"])

    def test_invalid_how_raises_error(
        self, sample_fundamentals: VintagedForecast, sample_forwards: ForwardCurve
    ) -> None:
        """Test that invalid how parameter raises AlignmentError."""
        with pytest.raises(AlignmentError, match="Invalid join type"):
            align(sample_fundamentals, sample_forwards, how="invalid")

    def test_preserves_optional_vintage_columns(self) -> None:
        """Test that optional vintage columns are preserved in alignment."""
        df_fund = pd.DataFrame(
            {
                "observation_date": ["2025-01-15"],
                "data_vintage": ["2025-01-10"],
                "model_vintage": ["2025-01-01"],
                "forecast_timestamp": ["2025-01-15 09:00"],
                "target_period": ["2025-03"],
                "value": [45.2],
            }
        )
        fundamentals = VintagedForecast.from_dataframe(df_fund)

        df_fwd = pd.DataFrame({"date": ["2025-01-15"], "contract": ["2025-03"], "price": [43.0]})
        forwards = ForwardCurve.from_dataframe(
            df_fwd, observation_date="date", target_period="contract", value_col="price"
        )

        panel = align(fundamentals, forwards)
        df = panel.to_dataframe()

        assert "model_vintage" in df.columns
        assert "forecast_timestamp" in df.columns

    def test_alignment_with_multiple_horizons(self) -> None:
        """Test alignment with multiple horizons for same observation date."""
        df_fund = pd.DataFrame(
            {
                "observation_date": ["2025-01-15", "2025-01-15", "2025-01-15"],
                "data_vintage": ["2025-01-10", "2025-01-10", "2025-01-10"],
                "target_period": ["2025-02", "2025-03", "2025-04"],
                "value": [44.0, 45.2, 46.8],
            }
        )
        fundamentals = VintagedForecast.from_dataframe(df_fund)

        df_fwd = pd.DataFrame(
            {
                "date": ["2025-01-15", "2025-01-15", "2025-01-15"],
                "contract": ["2025-02", "2025-03", "2025-04"],
                "price": [42.5, 43.0, 44.5],
            }
        )
        forwards = ForwardCurve.from_dataframe(
            df_fwd, observation_date="date", target_period="contract", value_col="price"
        )

        panel = align(fundamentals, forwards)
        df = panel.to_dataframe()

        assert len(df) == 3

        # Check horizons are correct
        horizons = sorted(df["relative_horizon"].unique())
        assert horizons == [1, 2, 3]  # M+1, M+2, M+3

    def test_empty_fundamentals_raises_error(self, sample_forwards: ForwardCurve) -> None:
        """Test that empty fundamentals raise appropriate error."""
        df_fund = pd.DataFrame(
            {
                "observation_date": [],
                "data_vintage": [],
                "target_period": [],
                "value": [],
            }
        )
        df_fund["observation_date"] = pd.to_datetime(df_fund["observation_date"])
        df_fund["data_vintage"] = pd.to_datetime(df_fund["data_vintage"])

        fundamentals = VintagedForecast.from_dataframe(df_fund)

        with pytest.raises(AlignmentError, match="No matching rows found"):
            align(fundamentals, sample_forwards)

    def test_empty_forwards_raises_error(self, sample_fundamentals: VintagedForecast) -> None:
        """Test that empty forwards raise appropriate error."""
        df_fwd = pd.DataFrame({"date": [], "contract": [], "price": []})
        df_fwd["date"] = pd.to_datetime(df_fwd["date"])

        forwards = ForwardCurve.from_dataframe(
            df_fwd, observation_date="date", target_period="contract", value_col="price"
        )

        with pytest.raises(AlignmentError, match="No matching rows found"):
            align(sample_fundamentals, forwards)

    def test_alignment_date_range_details_in_error(self) -> None:
        """Test that AlignmentError includes helpful date range details."""
        df_fund = pd.DataFrame(
            {
                "observation_date": ["2025-01-15"],
                "data_vintage": ["2025-01-10"],
                "target_period": ["2025-03"],
                "value": [45.2],
            }
        )
        fundamentals = VintagedForecast.from_dataframe(df_fund)

        df_fwd = pd.DataFrame({"date": ["2025-06-15"], "contract": ["2025-08"], "price": [43.0]})
        forwards = ForwardCurve.from_dataframe(
            df_fwd, observation_date="date", target_period="contract", value_col="price"
        )

        with pytest.raises(AlignmentError) as exc_info:
            align(fundamentals, forwards)

        # Error should contain details about date ranges
        assert exc_info.value.details is not None
        assert "fund_date_range" in exc_info.value.details
        assert "fwd_date_range" in exc_info.value.details


class TestSettlementAsOfGate:
    """Settlements must not leak onto pre-settlement observation rows."""

    def test_future_settlement_not_attached_before_delivery_month(self) -> None:
        fundamentals = VintagedForecast.from_dataframe(
            pd.DataFrame(
                {
                    "observation_date": ["2025-01-15", "2025-03-15"],
                    "data_vintage": ["2025-01-10", "2025-03-10"],
                    "target_period": ["2025-03", "2025-03"],
                    "value": [45.0, 46.0],
                }
            )
        )
        forwards = ForwardCurve.from_dataframe(
            pd.DataFrame(
                {
                    "date": ["2025-01-15", "2025-03-15"],
                    "contract": ["2025-03", "2025-03"],
                    "price": [43.0, 44.0],
                }
            ),
            observation_date="date",
            target_period="contract",
            value_col="price",
        )
        settlements = Settlements.from_dataframe(
            pd.DataFrame({"period": ["2025-03"], "settlement": [44.5]}),
            settlement_period="period",
            value_col="settlement",
        )

        df = align(fundamentals, forwards, settlements).to_dataframe()
        jan = df[df["observation_date"] == pd.Timestamp("2025-01-15")].iloc[0]
        mar = df[df["observation_date"] == pd.Timestamp("2025-03-15")].iloc[0]
        assert pd.isna(jan["settlement_value"])
        assert mar["settlement_value"] == pytest.approx(44.5)
        assert jan["relative_horizon"] == 2
        assert mar["relative_horizon"] == 0
