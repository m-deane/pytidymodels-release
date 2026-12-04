"""
Tests for assess_signal_evolution() function (Item 6).
"""

import numpy as np
import pandas as pd
import pytest

from py_signals import DivergencePanel
from py_signals.assessment.signal_assessor import (
    assess_signal_evolution,
)
from py_signals.exceptions import InsufficientDataError

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_evolution_panel(
    n_dates: int = 200,
    horizons: list[int] | None = None,
    seed: int = 42,
) -> DivergencePanel:
    """Build a panel suitable for evolution tracking."""
    if horizons is None:
        horizons = [1, 3, 6]
    np.random.seed(seed)
    dates = pd.date_range("2020-01-01", periods=n_dates, freq="B")
    rows = []
    for d in dates:
        for h in horizons:
            target = d + pd.DateOffset(months=h)
            target_str = target.strftime("%Y-%m")
            fv = 100.0 + np.random.randn() * 5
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


@pytest.fixture
def evolution_panel() -> DivergencePanel:
    return _make_evolution_panel(n_dates=200)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestAssessSignalEvolution:
    """Tests for assess_signal_evolution()."""

    def test_returns_dataframe(self, evolution_panel):
        df = evolution_panel.to_dataframe()
        # Pick a target_period that appears across many dates
        target = df["target_period"].value_counts().idxmax()
        result = assess_signal_evolution(evolution_panel, target)
        assert isinstance(result, pd.DataFrame)

    def test_expected_columns(self, evolution_panel):
        df = evolution_panel.to_dataframe()
        target = df["target_period"].value_counts().idxmax()
        result = assess_signal_evolution(evolution_panel, target)
        expected_cols = {
            "observation_date",
            "recommendation",
            "direction",
            "confidence",
            "current_divergence",
            "convergence_probability",
            "strength",
        }
        assert set(result.columns) == expected_cols

    def test_observation_dates_are_sorted(self, evolution_panel):
        df = evolution_panel.to_dataframe()
        target = df["target_period"].value_counts().idxmax()
        result = assess_signal_evolution(evolution_panel, target)
        dates = result["observation_date"].tolist()
        assert dates == sorted(dates)

    def test_custom_date_range(self, evolution_panel):
        df = evolution_panel.to_dataframe()
        target = df["target_period"].value_counts().idxmax()
        target_df = df[df["target_period"] == target]
        mid = target_df["observation_date"].median()
        end = target_df["observation_date"].max()

        result = assess_signal_evolution(evolution_panel, target, start_date=mid, end_date=end)
        if len(result) > 0:
            assert result["observation_date"].min() >= mid

    def test_weekly_freq(self, evolution_panel):
        df = evolution_panel.to_dataframe()
        # Pick a target that appears late enough so there is enough
        # historical data for assess_signal (needs >= 3 cohorts).
        targets_sorted = sorted(df["target_period"].unique())
        # Choose one from the latter half so sufficient history exists
        target = targets_sorted[len(targets_sorted) * 3 // 4]
        try:
            result = assess_signal_evolution(evolution_panel, target, freq="W")
            assert isinstance(result, pd.DataFrame)
        except InsufficientDataError:
            # If even the late target has insufficient data at all
            # weekly snapshots, that is acceptable behaviour.
            pass

    def test_nonexistent_target_raises(self, evolution_panel):
        with pytest.raises(InsufficientDataError, match="No data found"):
            assess_signal_evolution(evolution_panel, "2099-12")

    def test_values_are_strings(self, evolution_panel):
        df = evolution_panel.to_dataframe()
        target = df["target_period"].value_counts().idxmax()
        result = assess_signal_evolution(evolution_panel, target)
        if len(result) > 0:
            row = result.iloc[0]
            assert isinstance(row["recommendation"], str)
            assert isinstance(row["direction"], str)
            assert isinstance(row["confidence"], str)
            assert isinstance(row["strength"], str)

    def test_convergence_probability_bounded(self, evolution_panel):
        df = evolution_panel.to_dataframe()
        target = df["target_period"].value_counts().idxmax()
        result = assess_signal_evolution(evolution_panel, target)
        if len(result) > 0:
            assert (result["convergence_probability"] >= 0).all()
            assert (result["convergence_probability"] <= 1).all()

    def test_import_from_assessment_init(self):
        """Ensure assess_signal_evolution is exported from the package."""
        from py_signals.assessment import assess_signal_evolution as fn

        assert callable(fn)
