"""
Tests for DivergencePanel convenience/aggregation methods.

Covers:
- latest_observation()  (Item 5)
- by_target_period()    (Item 7)
"""

import numpy as np
import pandas as pd
import pytest

from py_signals import DivergencePanel
from py_signals.exceptions import ConfigurationError, InsufficientDataError

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_panel(
    n_dates: int = 60,
    horizons: list[int] | None = None,
    seed: int = 42,
) -> DivergencePanel:
    """Build a small synthetic DivergencePanel."""
    if horizons is None:
        horizons = [1, 3, 6]
    np.random.seed(seed)
    dates = pd.date_range("2023-01-02", periods=n_dates, freq="B")
    rows = []
    for d in dates:
        for h in horizons:
            target = d + pd.DateOffset(months=h)
            target_str = target.strftime("%Y-%m")
            fv = 50.0 + np.random.randn() * 3
            fw = fv + np.random.randn() * 1.5
            rows.append(
                {
                    "observation_date": d,
                    "target_period": target_str,
                    "fundamental_value": fv,
                    "forward_value": fw,
                    "divergence": fv - fw,
                    "relative_horizon": h,
                    "data_vintage": d,
                    "settlement_value": np.nan,
                }
            )
    return DivergencePanel(pd.DataFrame(rows))


@pytest.fixture
def panel() -> DivergencePanel:
    return _make_panel()


# ---------------------------------------------------------------------------
# latest_observation tests
# ---------------------------------------------------------------------------


class TestLatestObservation:
    """Tests for DivergencePanel.latest_observation()."""

    def test_returns_dict(self, panel):
        result = panel.latest_observation()
        assert isinstance(result, dict)

    def test_has_required_keys(self, panel):
        result = panel.latest_observation()
        expected_keys = {
            "observation_date",
            "target_periods",
            "nearest_target",
            "nearest_horizon",
            "n_targets",
        }
        assert set(result.keys()) == expected_keys

    def test_observation_date_is_max(self, panel):
        result = panel.latest_observation()
        df = panel.to_dataframe()
        assert result["observation_date"] == df["observation_date"].max()

    def test_target_periods_sorted(self, panel):
        result = panel.latest_observation()
        assert result["target_periods"] == sorted(result["target_periods"])

    def test_n_targets_matches_list(self, panel):
        result = panel.latest_observation()
        assert result["n_targets"] == len(result["target_periods"])

    def test_nearest_horizon_is_minimum(self, panel):
        result = panel.latest_observation()
        df = panel.to_dataframe()
        latest_df = df[df["observation_date"] == result["observation_date"]]
        assert result["nearest_horizon"] == latest_df["relative_horizon"].min()

    def test_nearest_target_matches_nearest_horizon(self, panel):
        result = panel.latest_observation()
        df = panel.to_dataframe()
        latest_df = df[df["observation_date"] == result["observation_date"]]
        nearest_row = latest_df.loc[latest_df["relative_horizon"].idxmin()]
        assert result["nearest_target"] == nearest_row["target_period"]

    def test_nearest_horizon_is_int(self, panel):
        result = panel.latest_observation()
        assert isinstance(result["nearest_horizon"], int)

    def test_empty_panel_raises(self):
        df = pd.DataFrame(
            {
                "observation_date": pd.Series([], dtype="datetime64[ns]"),
                "target_period": pd.Series([], dtype=str),
                "fundamental_value": pd.Series([], dtype=float),
                "forward_value": pd.Series([], dtype=float),
                "divergence": pd.Series([], dtype=float),
                "relative_horizon": pd.Series([], dtype=int),
                "data_vintage": pd.Series([], dtype="datetime64[ns]"),
                "settlement_value": pd.Series([], dtype=float),
            }
        )
        panel = DivergencePanel(df, validate=False)
        with pytest.raises(InsufficientDataError, match="empty"):
            panel.latest_observation()

    def test_single_row_panel(self):
        df = pd.DataFrame(
            {
                "observation_date": [pd.Timestamp("2024-03-15")],
                "target_period": ["2024-06"],
                "fundamental_value": [50.0],
                "forward_value": [48.0],
                "divergence": [2.0],
                "relative_horizon": [3],
                "data_vintage": [pd.Timestamp("2024-03-15")],
                "settlement_value": [np.nan],
            }
        )
        panel = DivergencePanel(df)
        result = panel.latest_observation()
        assert result["observation_date"] == pd.Timestamp("2024-03-15")
        assert result["target_periods"] == ["2024-06"]
        assert result["nearest_target"] == "2024-06"
        assert result["nearest_horizon"] == 3
        assert result["n_targets"] == 1

    def test_after_as_of_filter(self, panel):
        """latest_observation should reflect the filtered state."""
        df = panel.to_dataframe()
        mid_date = df["observation_date"].sort_values().iloc[len(df) // 2]
        filtered = panel.as_of(mid_date)
        result = filtered.latest_observation()
        assert result["observation_date"] <= mid_date


# ---------------------------------------------------------------------------
# by_target_period tests
# ---------------------------------------------------------------------------


class TestByTargetPeriod:
    """Tests for DivergencePanel.by_target_period()."""

    def test_returns_dataframe(self, panel):
        result = panel.by_target_period()
        assert isinstance(result, pd.DataFrame)

    def test_has_expected_columns(self, panel):
        result = panel.by_target_period()
        expected = {"target_period", "mean", "std", "median", "min", "max", "count"}
        assert set(result.columns) == expected

    def test_sorted_by_target_period(self, panel):
        result = panel.by_target_period()
        assert list(result["target_period"]) == sorted(result["target_period"])

    def test_count_matches_group_sizes(self, panel):
        result = panel.by_target_period()
        df = panel.to_dataframe()
        expected_counts = df.groupby("target_period")["divergence"].count()
        for _, row in result.iterrows():
            assert row["count"] == expected_counts[row["target_period"]]

    def test_mean_within_min_max(self, panel):
        result = panel.by_target_period()
        for _, row in result.iterrows():
            assert row["min"] <= row["mean"] <= row["max"]

    def test_custom_value_col(self):
        """by_target_period with a non-default column."""
        rows = []
        for i in range(20):
            d = pd.Timestamp("2024-01-01") + pd.DateOffset(days=i)
            rows.append(
                {
                    "observation_date": d,
                    "target_period": "2024-03" if i < 10 else "2024-04",
                    "fundamental_value": 50.0 + i,
                    "forward_value": 48.0 + i,
                    "divergence": 2.0 + i * 0.1,
                    "relative_horizon": 3,
                    "data_vintage": d,
                    "settlement_value": np.nan,
                }
            )
        panel = DivergencePanel(pd.DataFrame(rows))
        # Use fundamental_value instead
        result = panel.by_target_period(value_col="fundamental_value")
        assert "mean" in result.columns
        assert len(result) == 2

    def test_invalid_value_col_raises(self, panel):
        with pytest.raises(ConfigurationError, match="not found"):
            panel.by_target_period(value_col="nonexistent_column")

    def test_all_target_periods_present(self, panel):
        result = panel.by_target_period()
        assert set(result["target_period"]) == set(panel.target_periods)

    def test_median_is_real_median(self, panel):
        result = panel.by_target_period()
        df = panel.to_dataframe()
        for _, row in result.iterrows():
            tp = row["target_period"]
            expected_median = df[df["target_period"] == tp]["divergence"].median()
            assert abs(row["median"] - expected_median) < 1e-10
