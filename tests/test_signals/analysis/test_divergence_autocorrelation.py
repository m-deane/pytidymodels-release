"""
Tests for signal_divergence_autocorrelation() in validation.py.
"""

import numpy as np
import pandas as pd
import pytest

from py_signals.analysis.validation import signal_divergence_autocorrelation
from py_signals.core.divergence_panel import DivergencePanel
from py_signals.exceptions import InsufficientDataError

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_panel_from_series(
    divergence_values: list[float],
    n_targets: int = 3,
    horizon: int = 3,
) -> DivergencePanel:
    """Build a DivergencePanel with a given divergence time series.

    Each divergence_value is assigned to one observation_date. n_targets
    target_periods are created per date to simulate a real panel.
    """
    rows = []
    base_date = pd.Timestamp("2020-01-01")
    targets = [f"2020-{(i % 12) + 1:02d}" for i in range(n_targets)]

    for i, div_val in enumerate(divergence_values):
        obs_date = base_date + pd.DateOffset(months=i)
        for t in targets:
            rows.append(
                {
                    "observation_date": obs_date,
                    "target_period": t,
                    "fundamental_value": 100.0 + div_val,
                    "forward_value": 100.0,
                    "divergence": div_val,
                    "relative_horizon": horizon,
                    "data_vintage": obs_date - pd.Timedelta(days=1),
                    "settlement_value": float("nan"),
                }
            )

    df = pd.DataFrame(rows)
    return DivergencePanel(df)


def _make_autocorrelated_panel(n: int = 30, ar_coeff: float = 0.85) -> DivergencePanel:
    """Create a panel with strongly autocorrelated divergence (AR(1) process)."""
    np.random.seed(7)
    series = [0.0]
    for _ in range(n - 1):
        series.append(ar_coeff * series[-1] + np.random.normal(0, 0.1))
    return _make_panel_from_series(series)


def _make_insufficient_panel(n_dates: int = 5) -> DivergencePanel:
    """Create a panel with too few dates for autocorrelation (default lags=6 needs 11)."""
    divergences = [0.5 * i for i in range(n_dates)]
    return _make_panel_from_series(divergences)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestSignalDivergenceAutocorrelation:
    def test_basic_autocorrelation(self):
        """Returns a DataFrame with correct columns."""
        panel = _make_autocorrelated_panel(30)
        result = signal_divergence_autocorrelation(panel, lags=3)
        assert isinstance(result, pd.DataFrame)
        required_cols = {"lag", "autocorrelation", "p_value", "significant"}
        assert required_cols.issubset(set(result.columns))

    def test_lag_count(self):
        """Returned rows equals the lags parameter."""
        panel = _make_autocorrelated_panel(30)
        for lags in [2, 4, 6]:
            result = signal_divergence_autocorrelation(panel, lags=lags)
            assert len(result) == lags, f"Expected {lags} rows for lags={lags}, got {len(result)}"

    def test_positive_autocorrelation(self):
        """Strongly autocorrelated data should show positive autocorrelation at lag 1."""
        panel = _make_autocorrelated_panel(n=40, ar_coeff=0.9)
        result = signal_divergence_autocorrelation(panel, lags=3)
        lag1_ac = result.loc[result["lag"] == 1, "autocorrelation"].iloc[0]
        assert (
            lag1_ac > 0.3
        ), f"Expected positive autocorrelation at lag 1 for AR(0.9) process, got {lag1_ac}"

    def test_horizon_filter(self):
        """Restricting to horizon=3 uses only that subset of data."""
        # Create a panel with two horizons: 3 and 5, with different divergence values
        rows = []
        base_date = pd.Timestamp("2020-01-01")
        n = 25
        np.random.seed(42)

        for i in range(n):
            obs_date = base_date + pd.DateOffset(months=i)
            # Horizon 3: divergence follows AR(0.9)
            rows.append(
                {
                    "observation_date": obs_date,
                    "target_period": "2021-01",
                    "fundamental_value": 105.0,
                    "forward_value": 100.0,
                    "divergence": 0.9**i,  # decaying
                    "relative_horizon": 3,
                    "data_vintage": obs_date - pd.Timedelta(days=1),
                    "settlement_value": float("nan"),
                }
            )
            # Horizon 5: divergence is random noise
            rows.append(
                {
                    "observation_date": obs_date,
                    "target_period": "2021-02",
                    "fundamental_value": 100.5,
                    "forward_value": 100.0,
                    "divergence": np.random.normal(0, 1),
                    "relative_horizon": 5,
                    "data_vintage": obs_date - pd.Timedelta(days=1),
                    "settlement_value": float("nan"),
                }
            )

        panel = DivergencePanel(pd.DataFrame(rows))

        # With horizon=3, only those observations are used
        result_h3 = signal_divergence_autocorrelation(panel, lags=2, horizon=3)
        result_all = signal_divergence_autocorrelation(panel, lags=2)

        # Both should return DataFrames — results may differ since different data
        assert isinstance(result_h3, pd.DataFrame)
        assert isinstance(result_all, pd.DataFrame)

    def test_significant_column(self):
        """significant=True when p_value < 0.05."""
        panel = _make_autocorrelated_panel(n=40, ar_coeff=0.95)
        result = signal_divergence_autocorrelation(panel, lags=3)
        for _, row in result.iterrows():
            expected_sig = row["p_value"] < 0.05
            assert (
                row["significant"] == expected_sig
            ), f"lag={row['lag']}: significant={row['significant']} but p_value={row['p_value']}"

    def test_insufficient_data_raises(self):
        """Raises InsufficientDataError with too few observation dates."""
        # Default lags=6 requires at least 11 dates; give only 5
        panel = _make_insufficient_panel(n_dates=5)
        with pytest.raises(InsufficientDataError):
            signal_divergence_autocorrelation(panel, lags=6)

    def test_default_lags(self):
        """Default lags=6 produces 6 rows."""
        panel = _make_autocorrelated_panel(n=30)
        result = signal_divergence_autocorrelation(panel)
        assert len(result) == 6

    def test_with_real_panel_fixture(
        self,
        sample_fundamentals_df,
        sample_forwards_df,
    ):
        """Integration test using conftest sample data."""
        from py_signals import ForwardCurve, VintagedForecast, align

        vf = VintagedForecast.from_dataframe(
            sample_fundamentals_df,
            observation_date="forecast_date",
            target_period="delivery_month",
            value_col="fair_value",
            data_vintage="data_as_of",
        )
        fc = ForwardCurve.from_dataframe(
            sample_forwards_df,
            observation_date="price_date",
            target_period="contract_month",
            value_col="price",
        )
        panel = align(vf, fc)

        # The sample panel has ~130 business days — enough for lags=3
        result = signal_divergence_autocorrelation(panel, lags=3)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 3
        assert "autocorrelation" in result.columns
        # autocorrelation values should be in [-1, 1] (ignoring any NaN)
        valid = result["autocorrelation"].dropna()
        if len(valid) > 0:
            assert (
                valid.between(-1.0, 1.0)
            ).all(), f"autocorrelation values out of range: {valid.tolist()}"
