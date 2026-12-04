"""
Tests for detect_regime_breaks() function.
"""

import numpy as np
import pandas as pd
import pytest

from py_signals.analysis.convergence import detect_regime_breaks
from py_signals.core.divergence_panel import DivergencePanel
from py_signals.exceptions import InsufficientDataError


def _build_panel(
    n_months: int = 36,
    n_horizons: int = 6,
    seed: int = 42,
    regime_break_at: int | None = None,
) -> DivergencePanel:
    """
    Build a synthetic DivergencePanel with controlled convergence behavior.

    Parameters
    ----------
    n_months : int
        Number of observation months.
    n_horizons : int
        Number of forward horizons per observation.
    seed : int
        Random seed.
    regime_break_at : int or None
        If set, inject a regime break (divergence spike) at this month index.
    """
    np.random.seed(seed)
    rows = []
    base_date = pd.Timestamp("2022-01-01")

    for m in range(n_months):
        obs_date = base_date + pd.DateOffset(months=m)
        for h in range(1, n_horizons + 1):
            target_month = obs_date + pd.DateOffset(months=h)
            target_period = target_month.strftime("%Y-%m")

            # Normal convergent divergence with noise
            base_div = 0.5 * h + np.random.normal(0, 0.1)

            # Inject regime break: large divergence spike
            if regime_break_at is not None and m >= regime_break_at:
                base_div += 3.0

            fundamental = 100.0 + base_div
            forward = 100.0

            rows.append(
                {
                    "observation_date": obs_date,
                    "target_period": target_period,
                    "fundamental_value": fundamental,
                    "forward_value": forward,
                    "divergence": base_div,
                    "relative_horizon": h,
                    "data_vintage": obs_date - pd.Timedelta(days=1),
                    "settlement_value": 100.0,
                }
            )

    df = pd.DataFrame(rows)
    return DivergencePanel(df)


@pytest.fixture
def stable_panel() -> DivergencePanel:
    """Panel with stable convergence behavior (no regime breaks)."""
    return _build_panel(n_months=36, regime_break_at=None)


@pytest.fixture
def breaking_panel() -> DivergencePanel:
    """Panel with a regime break halfway through."""
    return _build_panel(n_months=36, regime_break_at=24)


class TestDetectRegimeBreaks:
    """Test suite for detect_regime_breaks()."""

    def test_returns_dataframe(self, stable_panel):
        """Returns a DataFrame with expected columns (including CUSUM cols)."""
        result = detect_regime_breaks(stable_panel, window=10)
        assert isinstance(result, pd.DataFrame)
        expected_cols = {
            "observation_date",
            "metric_value",
            "rolling_mean",
            "rolling_std",
            "z_score",
            "cusum_pos",
            "cusum_neg",
            "is_break",
        }
        assert expected_cols == set(result.columns)

    def test_no_breaks_in_stable_panel(self, stable_panel):
        """Stable panel should have few or no regime breaks with CUSUM defaults."""
        result = detect_regime_breaks(stable_panel, window=10, threshold=4.0)
        n_breaks = result["is_break"].sum()
        # With stable data and standard CUSUM threshold, expect very few breaks
        assert n_breaks < len(result) * 0.3

    def test_breaks_detected_in_breaking_panel(self, breaking_panel):
        """Panel with injected regime break should flag breaks via CUSUM."""
        result = detect_regime_breaks(
            breaking_panel, window=10, threshold=4.0, metric="mean_divergence"
        )
        assert result["is_break"].any(), "Expected at least one regime break"

    def test_metric_mean_divergence(self, stable_panel):
        """Works with mean_divergence metric."""
        result = detect_regime_breaks(stable_panel, window=10, metric="mean_divergence")
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0

    def test_metric_compression_rate(self, stable_panel):
        """Works with compression_rate metric."""
        result = detect_regime_breaks(stable_panel, window=10, metric="compression_rate")
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0

    def test_metric_ic(self, stable_panel):
        """Works with ic metric."""
        result = detect_regime_breaks(stable_panel, window=5, metric="ic")
        assert isinstance(result, pd.DataFrame)

    def test_invalid_metric_raises(self, stable_panel):
        """Raises ValueError for unsupported metric."""
        with pytest.raises(ValueError, match="metric must be one of"):
            detect_regime_breaks(stable_panel, metric="bogus")

    def test_insufficient_data_raises(self):
        """Raises InsufficientDataError for tiny panel."""
        # Build a panel with only 3 observation dates
        panel = _build_panel(n_months=3, n_horizons=2)
        with pytest.raises(InsufficientDataError):
            detect_regime_breaks(panel, window=10)

    def test_z_score_column_values(self, stable_panel):
        """z_score and CUSUM values should be NaN during burn-in window."""
        result = detect_regime_breaks(stable_panel, window=10)
        # First `window` rows are burn-in — CUSUM stats are NaN
        early = result.head(10)
        assert early["z_score"].isna().all()
        assert early["cusum_pos"].isna().all()
        assert early["cusum_neg"].isna().all()

    def test_observation_date_is_datetime(self, stable_panel):
        """observation_date column should be datetime type."""
        result = detect_regime_breaks(stable_panel, window=10)
        assert pd.api.types.is_datetime64_any_dtype(result["observation_date"])

    def test_threshold_sensitivity(self, breaking_panel):
        """Lower CUSUM threshold should flag more breaks."""
        result_strict = detect_regime_breaks(
            breaking_panel, window=10, threshold=6.0, metric="mean_divergence"
        )
        result_loose = detect_regime_breaks(
            breaking_panel, window=10, threshold=2.0, metric="mean_divergence"
        )
        assert result_loose["is_break"].sum() >= result_strict["is_break"].sum()

    def test_window_parameter(self, stable_panel):
        """Different window sizes produce results."""
        for w in [5, 15, 25]:
            result = detect_regime_breaks(stable_panel, window=w, metric="mean_divergence")
            assert isinstance(result, pd.DataFrame)
            assert len(result) > 0

    def test_is_break_is_bool(self, stable_panel):
        """is_break column should contain boolean values."""
        result = detect_regime_breaks(stable_panel, window=10)
        assert result["is_break"].dtype == bool

    def test_rolling_std_positive(self, stable_panel):
        """rolling_std (burn-in sigma0) should be positive where computed."""
        result = detect_regime_breaks(stable_panel, window=10)
        valid_std = result["rolling_std"].dropna()
        assert (valid_std > 0).all()

    def test_cusum_columns_non_negative_after_burnin(self, stable_panel):
        """cusum_pos and cusum_neg are >= 0 after the burn-in period."""
        result = detect_regime_breaks(stable_panel, window=10)
        post_burnin = result.iloc[10:]
        assert (post_burnin["cusum_pos"] >= 0).all()
        assert (post_burnin["cusum_neg"] >= 0).all()

    def test_cusum_k_parameter_accepted(self, stable_panel):
        """cusum_k parameter is accepted without error."""
        result = detect_regime_breaks(stable_panel, window=10, cusum_k=1.0)
        assert isinstance(result, pd.DataFrame)

    def test_invalid_cusum_k_raises(self, stable_panel):
        with pytest.raises(ValueError, match="cusum_k"):
            detect_regime_breaks(stable_panel, cusum_k=0.0)


class TestDetectRegimeBreaksExport:
    """Test that detect_regime_breaks is properly exported."""

    def test_import_from_analysis_init(self):
        """Can import from py_signals.analysis."""
        from py_signals.analysis import detect_regime_breaks as imported_fn

        assert callable(imported_fn)

    def test_import_from_convergence_module(self):
        """Can import directly from convergence module."""
        from py_signals.analysis.convergence import (
            detect_regime_breaks as imported_fn,
        )

        assert callable(imported_fn)
