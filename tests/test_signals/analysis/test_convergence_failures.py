"""
Tests for detect_convergence_failures() in convergence.py.
"""

import pandas as pd
import pytest

from py_signals.analysis.convergence import detect_convergence_failures
from py_signals.core.divergence_panel import DivergencePanel
from py_signals.exceptions import InsufficientDataError

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_panel(
    cohort_specs: list[dict],
) -> DivergencePanel:
    """Build a DivergencePanel from a list of cohort specs.

    Each spec is a dict with:
        target_period (str), horizons (list[int]), divergences (list[float])
    """
    rows = []
    base_date = pd.Timestamp("2024-01-01")
    for spec in cohort_specs:
        target = spec["target_period"]
        for i, (h, d) in enumerate(zip(spec["horizons"], spec["divergences"], strict=True)):
            obs_date = base_date + pd.DateOffset(months=i)
            rows.append(
                {
                    "observation_date": obs_date,
                    "target_period": target,
                    "fundamental_value": 100.0 + d,
                    "forward_value": 100.0,
                    "divergence": d,
                    "relative_horizon": h,
                    "data_vintage": obs_date - pd.Timedelta(days=1),
                    "settlement_value": float("nan"),
                }
            )
    df = pd.DataFrame(rows)
    return DivergencePanel(df)


def _converging_specs(n: int = 5, year: int = 2024) -> list[dict]:
    """n cohorts that all converge (divergence decreases toward settlement)."""
    specs = []
    for i in range(n):
        target = f"{year}-{i + 1:02d}"
        specs.append(
            {
                "target_period": target,
                "horizons": [6, 5, 4, 3, 2, 1],
                "divergences": [0.8, 0.65, 0.50, 0.35, 0.20, 0.05],
            }
        )
    return specs


def _failing_specs(n: int = 5, year: int = 2025) -> list[dict]:
    """n cohorts where divergence worsens toward settlement."""
    specs = []
    for i in range(n):
        target = f"{year}-{i + 1:02d}"
        specs.append(
            {
                "target_period": target,
                "horizons": [6, 5, 4, 3, 2, 1],
                "divergences": [0.10, 0.25, 0.40, 0.55, 0.70, 0.90],
            }
        )
    return specs


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestDetectConvergenceFailures:
    def test_basic_failure_detection(self):
        """Panel with a mix of converging and failing cohorts."""
        specs = _converging_specs(3) + _failing_specs(3)
        panel = _make_panel(specs)
        result = detect_convergence_failures(panel)
        assert isinstance(result, pd.DataFrame)
        # Should have 6 rows (one per cohort)
        assert len(result) == 6
        # At least some should be flagged
        assert result["failed"].any()
        assert not result["failed"].all()

    def test_all_converging(self):
        """When all cohorts converge, failed column should be all False."""
        specs = _converging_specs(5)
        panel = _make_panel(specs)
        result = detect_convergence_failures(panel)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 5
        assert not result["failed"].any(), "All converging cohorts should not be flagged"

    def test_all_failing(self):
        """When all cohorts worsen, failed column should be all True."""
        specs = _failing_specs(4)
        panel = _make_panel(specs)
        result = detect_convergence_failures(panel)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 4
        assert result["failed"].all(), "All worsening cohorts should be flagged"

    def test_threshold_parameter(self):
        """Higher threshold should flag fewer cohorts than threshold=0."""
        # Create cohorts that worsen by a small amount (~0.05)
        specs = []
        for i in range(4):
            specs.append(
                {
                    "target_period": f"2024-{i + 1:02d}",
                    "horizons": [3, 2, 1],
                    "divergences": [0.30, 0.32, 0.35],  # worsens by 0.05 abs
                }
            )
        panel = _make_panel(specs)

        result_no_threshold = detect_convergence_failures(panel, threshold=0.0)
        result_high_threshold = detect_convergence_failures(panel, threshold=2.0)

        n_flagged_low = result_no_threshold["failed"].sum()
        n_flagged_high = result_high_threshold["failed"].sum()
        assert (
            n_flagged_low >= n_flagged_high
        ), "Lower threshold should flag at least as many cohorts as higher threshold"

    def test_min_horizons_filter(self):
        """Cohorts with fewer horizons than min_horizons should be excluded."""
        # One cohort with 1 horizon (below min_horizons=2), one with 3 horizons
        specs = [
            {
                "target_period": "2024-01",
                "horizons": [1],
                "divergences": [0.5],
            },
            {
                "target_period": "2024-02",
                "horizons": [3, 2, 1],
                "divergences": [0.8, 0.6, 0.4],
            },
        ]
        panel = _make_panel(specs)
        result = detect_convergence_failures(panel, min_horizons=2)
        # Only the second cohort qualifies
        assert len(result) == 1
        assert result["target_period"].iloc[0] == "2024-02"

    def test_returns_dataframe(self):
        """Result should be a DataFrame with all required columns."""
        specs = _converging_specs(3)
        panel = _make_panel(specs)
        result = detect_convergence_failures(panel)
        required_cols = {
            "target_period",
            "initial_divergence",
            "final_divergence",
            "abs_change",
            "failed",
            "failure_magnitude",
            "n_horizons",
        }
        assert required_cols.issubset(set(result.columns))

    def test_failure_magnitude_zero_for_converging(self):
        """failure_magnitude should be 0 for converging cohorts."""
        specs = _converging_specs(3)
        panel = _make_panel(specs)
        result = detect_convergence_failures(panel)
        converging_rows = result[~result["failed"]]
        assert (
            converging_rows["failure_magnitude"] == 0.0
        ).all(), "failure_magnitude should be 0 for cohorts that did not worsen"

    def test_failure_magnitude_positive_for_failing(self):
        """failure_magnitude should be positive for worsening cohorts."""
        specs = _failing_specs(3)
        panel = _make_panel(specs)
        result = detect_convergence_failures(panel)
        assert (result["failure_magnitude"] > 0).all()

    def test_insufficient_data_raises(self):
        """Raises InsufficientDataError when no cohorts have >= min_horizons observations."""
        # All cohorts only have 1 observation — can't evaluate with min_horizons=2
        specs = [
            {"target_period": "2024-01", "horizons": [1], "divergences": [0.5]},
            {"target_period": "2024-02", "horizons": [1], "divergences": [0.4]},
        ]
        panel = _make_panel(specs)
        with pytest.raises(InsufficientDataError):
            detect_convergence_failures(panel, min_horizons=2)

    def test_sorted_by_target_period(self):
        """Result should be sorted by target_period."""
        # Provide specs in reverse order
        specs = [
            {
                "target_period": "2024-06",
                "horizons": [3, 2, 1],
                "divergences": [0.5, 0.4, 0.3],
            },
            {
                "target_period": "2024-01",
                "horizons": [3, 2, 1],
                "divergences": [0.5, 0.4, 0.3],
            },
            {
                "target_period": "2024-03",
                "horizons": [3, 2, 1],
                "divergences": [0.5, 0.4, 0.3],
            },
        ]
        panel = _make_panel(specs)
        result = detect_convergence_failures(panel)
        periods = result["target_period"].tolist()
        assert periods == sorted(periods), "Result should be sorted by target_period"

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
        result = detect_convergence_failures(panel)
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0
        assert "failed" in result.columns
        assert result["n_horizons"].min() >= 2
