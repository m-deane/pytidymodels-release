"""
Tests for convergence_by_quantile() in py_signals/analysis/convergence.py.
"""

import numpy as np
import pandas as pd
import pytest

from py_signals.analysis.convergence import convergence_by_quantile
from py_signals.core.divergence_panel import DivergencePanel
from py_signals.exceptions import InsufficientDataError

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_panel(
    n_dates: int = 300, horizons: list[int] | None = None, seed: int = 42
) -> DivergencePanel:
    """Build a synthetic DivergencePanel for quantile convergence tests."""
    if horizons is None:
        horizons = [1, 2, 3, 4]

    np.random.seed(seed)
    dates = pd.date_range("2019-01-01", periods=n_dates, freq="B")
    rows = []

    base_fv = 50.0
    for d in dates:
        for h in horizons:
            target = d + pd.DateOffset(months=h)
            target_str = target.strftime("%Y-%m")
            fv = base_fv + np.random.randn() * 5
            fw = fv + np.random.randn() * 2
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


# ---------------------------------------------------------------------------
# Shared fixture
# ---------------------------------------------------------------------------


@pytest.fixture
def aligned_panel(sample_fundamentals_df, sample_forwards_df, sample_settlements_df):
    from py_signals import ForwardCurve, VintagedForecast, align

    fundamentals = VintagedForecast.from_dataframe(
        sample_fundamentals_df,
        observation_date="forecast_date",
        target_period="delivery_month",
        value_col="fair_value",
        data_vintage="data_as_of",
    )
    forwards = ForwardCurve.from_dataframe(
        sample_forwards_df,
        observation_date="price_date",
        target_period="contract_month",
        value_col="price",
    )
    panel = align(fundamentals, forwards)
    return panel.compute_divergence()


# ---------------------------------------------------------------------------
# TestConvergenceByQuantile
# ---------------------------------------------------------------------------


class TestConvergenceByQuantile:
    """Tests for convergence_by_quantile()."""

    def test_returns_dataframe(self, aligned_panel):
        result = convergence_by_quantile(aligned_panel)
        assert isinstance(result, pd.DataFrame)

    def test_output_columns(self):
        panel = make_panel(n_dates=300)
        result = convergence_by_quantile(panel)
        assert len(result) > 0, "Expected non-empty result from synthetic panel"
        expected_cols = {
            "quantile",
            "horizon",
            "quantile_label",
            "mean_entry_divergence",
            "mean_convergence",
            "convergence_rate",
            "n_cohorts",
            "mean_compression_rate",
        }
        assert expected_cols.issubset(set(result.columns))

    def test_n_quantiles_parameter(self):
        panel = make_panel(n_dates=300)
        result = convergence_by_quantile(panel, n_quantiles=3, horizons=[2])
        if len(result) > 0:
            unique_quantiles = result["quantile"].unique()
            assert len(unique_quantiles) <= 3

    def test_quantile_labels_q1_and_qn_present(self):
        """Q1 (Low) and Q4 (High) labels should appear for n_quantiles=4."""
        panel = make_panel(n_dates=300)
        result = convergence_by_quantile(panel, n_quantiles=4)
        if len(result) > 0:
            labels = set(result["quantile_label"].unique())
            assert "Q1 (Low)" in labels
            assert "Q4 (High)" in labels

    def test_convergence_rate_bounds(self):
        """convergence_rate must be in [0, 1]."""
        panel = make_panel(n_dates=300)
        result = convergence_by_quantile(panel, n_quantiles=4)
        valid_rates = result["convergence_rate"].dropna()
        if len(valid_rates) > 0:
            assert (valid_rates >= 0.0).all()
            assert (valid_rates <= 1.0).all()

    def test_horizons_parameter(self):
        panel = make_panel(n_dates=300)
        horizons = [2, 3]
        result = convergence_by_quantile(panel, n_quantiles=4, horizons=horizons)
        if len(result) > 0:
            assert set(result["horizon"].unique()).issubset(set(horizons))

    def test_n_cohorts_positive(self):
        panel = make_panel(n_dates=300)
        result = convergence_by_quantile(panel, n_quantiles=4)
        if len(result) > 0:
            assert (result["n_cohorts"] > 0).all()

    def test_mean_entry_divergence_positive(self):
        """mean_entry_divergence is based on absolute divergence, so non-negative."""
        panel = make_panel(n_dates=300)
        result = convergence_by_quantile(panel, n_quantiles=4)
        if len(result) > 0:
            assert (result["mean_entry_divergence"] >= 0).all()

    def test_insufficient_data_raises(self):
        """Panel with fewer observations than n_quantiles * 2 should raise."""
        rows = [
            {
                "observation_date": pd.Timestamp("2020-01-01"),
                "target_period": "2020-03",
                "fundamental_value": 100.0,
                "forward_value": 99.0,
                "divergence": 1.0,
                "relative_horizon": 2,
                "data_vintage": pd.Timestamp("2020-01-01"),
                "settlement_value": np.nan,
            }
        ]
        tiny_panel = DivergencePanel(pd.DataFrame(rows))
        with pytest.raises(InsufficientDataError):
            convergence_by_quantile(tiny_panel, n_quantiles=4)

    def test_higher_quantiles_have_larger_entry_divergence(self):
        """Within each horizon, higher quantiles should have larger entry divergence."""
        panel = make_panel(n_dates=400)
        result = convergence_by_quantile(panel, n_quantiles=4, horizons=[2])
        if len(result) >= 2:
            result_sorted = result.sort_values("quantile").reset_index(drop=True)
            # Q1 entry divergence <= Q4 entry divergence
            q1 = result_sorted[result_sorted["quantile"] == 1]["mean_entry_divergence"]
            q4 = result_sorted[result_sorted["quantile"] == 4]["mean_entry_divergence"]
            if len(q1) > 0 and len(q4) > 0:
                assert q1.values[0] <= q4.values[0]

    def test_result_sorted_by_horizon_and_quantile(self):
        panel = make_panel(n_dates=300)
        result = convergence_by_quantile(panel, n_quantiles=4, horizons=[2, 3])
        if len(result) > 1:
            # Within each horizon block, quantile should be ascending
            for h in result["horizon"].unique():
                h_rows = result[result["horizon"] == h]["quantile"].tolist()
                assert h_rows == sorted(h_rows)
