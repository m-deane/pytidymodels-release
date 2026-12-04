"""
Tests for timing analysis module (py_signals/analysis/timing.py).
"""

import numpy as np
import pandas as pd
import pytest

from py_signals.analysis.timing import (
    ConvergenceEstimate,
    HorizonTiming,
    TimingAnalysis,
    TimingObjective,
    _days_ci_on_mean,
    expected_convergence,
    optimal_timing,
)
from py_signals.core.divergence_panel import DivergencePanel
from py_signals.exceptions import ConfigurationError, InsufficientDataError

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_test_panel(
    n_dates: int = 200,
    horizons: list[int] | None = None,
    seed: int = 42,
    convergent: bool = True,
) -> DivergencePanel:
    """
    Build a synthetic DivergencePanel large enough for statistical tests.

    Parameters
    ----------
    n_dates : int
        Number of business days.
    horizons : list[int]
        Relative horizons to include (default [1, 2, 3, 4, 5, 6]).
    seed : int
        Random seed.
    convergent : bool
        If True, fundamental and forward converge over time.
    """
    if horizons is None:
        horizons = [1, 2, 3, 4, 5, 6]

    np.random.seed(seed)
    dates = pd.date_range("2020-01-01", periods=n_dates, freq="B")
    rows = []
    for d in dates:
        for h in horizons:
            target = d + pd.DateOffset(months=h)
            target_str = target.strftime("%Y-%m")
            fv = 100.0 + np.random.randn() * 5
            if convergent:
                # Forward closer to fundamental at lower horizon
                fw = fv + np.random.randn() * (h * 0.5)
            else:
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
    df = pd.DataFrame(rows)
    return DivergencePanel(df)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def panel() -> DivergencePanel:
    """Standard test panel with 500 dates and horizons 1-6."""
    return make_test_panel(n_dates=500, horizons=[1, 2, 3, 4, 5, 6])


@pytest.fixture
def small_panel() -> DivergencePanel:
    """Small panel — fewer rows than min_observations for some horizons."""
    return make_test_panel(n_dates=5, horizons=[1, 2])


# ---------------------------------------------------------------------------
# HorizonTiming tests
# ---------------------------------------------------------------------------


class TestHorizonTiming:
    """Tests for the HorizonTiming frozen dataclass."""

    def test_initialization(self):
        ht = HorizonTiming(
            horizon=3,
            expected_return=0.5,
            return_std=0.2,
            convergence_ratio=2.5,
            hit_rate=0.7,
            expected_convergence_days=63.0,
            ci_lower=42.0,
            ci_upper=84.0,
            n_observations=50,
        )
        assert ht.horizon == 3
        assert ht.convergence_ratio == 2.5
        assert ht.hit_rate == 0.7
        assert ht.n_observations == 50

    def test_immutability(self):
        ht = HorizonTiming(3, 0.5, 0.2, 2.5, 0.7, 63.0, 42.0, 84.0, 50)
        with pytest.raises(AttributeError):
            ht.horizon = 5

    def test_sharpe_ratio_deprecated_alias(self):
        ht = HorizonTiming(3, 0.5, 0.2, 2.5, 0.7, 63.0, 42.0, 84.0, 50)
        with pytest.warns(DeprecationWarning):
            assert ht.sharpe_ratio == 2.5

    def test_repr_contains_convergence_ratio_and_hit_rate(self):
        ht = HorizonTiming(3, 0.5, 0.2, 1.25, 0.75, 63.0, 42.0, 84.0, 50)
        r = repr(ht)
        assert "1.25" in r
        assert "75.0%" in r


# ---------------------------------------------------------------------------
# TimingAnalysis tests
# ---------------------------------------------------------------------------


class TestTimingAnalysis:
    """Tests for the TimingAnalysis dataclass."""

    def _make_analysis(self) -> TimingAnalysis:
        h3 = HorizonTiming(3, 0.5, 0.2, 2.5, 0.7, 63.0, 42.0, 84.0, 30)
        h4 = HorizonTiming(4, 0.4, 0.3, 1.3, 0.6, 84.0, 63.0, 105.0, 30)
        return TimingAnalysis(
            best_horizon=3,
            horizon_rankings=[3, 4],
            horizon_metrics={3: h3, 4: h4},
            timing_curve=pd.DataFrame(
                [
                    {
                        "days_before_settlement": 63,
                        "horizon": 3,
                        "expected_return": 0.5,
                        "convergence_ratio": 2.5,
                        "hit_rate": 0.7,
                    },
                    {
                        "days_before_settlement": 84,
                        "horizon": 4,
                        "expected_return": 0.4,
                        "convergence_ratio": 1.3,
                        "hit_rate": 0.6,
                    },
                ]
            ),
            objective=TimingObjective.CONVERGENCE_RATIO,
        )

    def test_get_horizon_success(self):
        ta = self._make_analysis()
        ht = ta.get_horizon(3)
        assert ht.horizon == 3

    def test_get_horizon_missing_raises_key_error(self):
        ta = self._make_analysis()
        with pytest.raises(KeyError):
            ta.get_horizon(6)

    def test_summary_contains_key_fields(self):
        ta = self._make_analysis()
        s = ta.summary()
        assert "Timing Analysis" in s
        assert "conv" in s.lower()
        assert "M+3" in s

    def test_to_dataframe_returns_dataframe(self):
        ta = self._make_analysis()
        df = ta.to_dataframe()
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 2
        assert "convergence_ratio" in df.columns
        assert "hit_rate" in df.columns

    def test_repr(self):
        ta = self._make_analysis()
        r = repr(ta)
        assert "TimingAnalysis" in r
        assert "M+3" in r


# ---------------------------------------------------------------------------
# ConvergenceEstimate tests
# ---------------------------------------------------------------------------


class TestConvergenceEstimate:
    """Tests for the ConvergenceEstimate frozen dataclass."""

    def test_initialization(self):
        ce = ConvergenceEstimate(
            point_estimate=1.5,
            ci_lower=0.8,
            ci_upper=2.2,
            expected_days=42.0,
            historical_success_rate=0.65,
            n_observations=40,
        )
        assert ce.point_estimate == 1.5
        assert ce.historical_success_rate == 0.65
        assert ce.n_observations == 40

    def test_repr(self):
        ce = ConvergenceEstimate(1.5, 0.8, 2.2, 42.0, 0.65, 40)
        r = repr(ce)
        assert "1.50" in r
        assert "65.0%" in r


# ---------------------------------------------------------------------------
# optimal_timing tests
# ---------------------------------------------------------------------------


class TestOptimalTiming:
    """Tests for the optimal_timing() function."""

    def test_returns_timing_analysis(self, panel):
        result = optimal_timing(panel)
        assert isinstance(result, TimingAnalysis)

    def test_best_horizon_in_entry_horizons(self, panel):
        result = optimal_timing(panel, entry_horizons=[2, 3, 4])
        assert result.best_horizon in [2, 3, 4]

    def test_default_objective_is_convergence_ratio(self, panel):
        result = optimal_timing(panel)
        assert result.objective == TimingObjective.CONVERGENCE_RATIO

    def test_legacy_sharpe_objective_emits_deprecation(self, panel):
        with pytest.warns(DeprecationWarning):
            result = optimal_timing(panel, objective="sharpe")
        assert result.objective == TimingObjective.CONVERGENCE_RATIO

    def test_objective_return(self, panel):
        result = optimal_timing(panel, objective="return")
        assert result.objective == TimingObjective.RETURN

    def test_objective_hit_rate(self, panel):
        result = optimal_timing(panel, objective="hit_rate")
        assert result.objective == TimingObjective.HIT_RATE

    def test_invalid_objective_raises_value_error(self, panel):
        with pytest.raises(ValueError, match="Invalid objective"):
            optimal_timing(panel, objective="nonsense")

    def test_settlement_as_exit_horizon_string(self, panel):
        # "settlement" maps to horizon 0
        result = optimal_timing(panel, exit_horizons=["settlement"])
        assert isinstance(result, TimingAnalysis)

    def test_settlement_and_integer_exit_horizons(self, panel):
        result = optimal_timing(panel, exit_horizons=["settlement", 1])
        assert isinstance(result, TimingAnalysis)

    def test_invalid_exit_horizon_string_raises(self, panel):
        with pytest.raises(ValueError, match="Only 'settlement'"):
            optimal_timing(panel, exit_horizons=["not_valid"])

    def test_risk_free_rate_param_accepted(self, panel):
        # risk_free_rate is accepted for backward compat (no longer used in
        # computation) but now emits a DeprecationWarning.
        with pytest.warns(DeprecationWarning, match="risk_free_rate"):
            r = optimal_timing(panel, risk_free_rate=0.05)
        assert isinstance(r, TimingAnalysis)

    def test_risk_free_rate_default_no_warning(self, panel, recwarn):
        # Default (None) path must NOT emit the risk_free_rate deprecation.
        optimal_timing(panel)
        rf_warnings = [w for w in recwarn.list if "risk_free_rate" in str(w.message)]
        assert rf_warnings == []

    def test_risk_free_rate_does_not_change_result(self, panel):
        # Since risk_free_rate is dead, passing it must not alter any metric.
        baseline = optimal_timing(panel, entry_horizons=[3], exit_horizons=[1])
        with pytest.warns(DeprecationWarning, match="risk_free_rate"):
            with_rf = optimal_timing(
                panel, entry_horizons=[3], exit_horizons=[1], risk_free_rate=0.10
            )
        b = baseline.horizon_metrics[3]
        w = with_rf.horizon_metrics[3]
        assert b.expected_return == w.expected_return
        assert b.convergence_ratio == w.convergence_ratio
        assert b.expected_convergence_days == w.expected_convergence_days

    def test_min_divergence_filter(self, panel):
        # Large min_divergence may reduce or eliminate viable horizons
        # Just check it doesn't crash when there is enough data
        result = optimal_timing(panel, min_divergence=0.01)
        assert isinstance(result, TimingAnalysis)

    def test_transaction_cost_reduces_return(self, panel):
        r_no_cost = optimal_timing(
            panel, entry_horizons=[3], exit_horizons=[1], transaction_cost=0.0
        )
        r_with_cost = optimal_timing(
            panel, entry_horizons=[3], exit_horizons=[1], transaction_cost=0.5
        )
        exp_no_cost = r_no_cost.horizon_metrics[3].expected_return
        exp_with_cost = r_with_cost.horizon_metrics[3].expected_return
        assert exp_with_cost < exp_no_cost

    def test_horizon_metrics_contain_all_entry_horizons(self, panel):
        result = optimal_timing(panel, entry_horizons=[2, 3, 4])
        for h in [2, 3, 4]:
            assert h in result.horizon_metrics

    def test_timing_curve_is_dataframe(self, panel):
        result = optimal_timing(panel)
        assert isinstance(result.timing_curve, pd.DataFrame)

    def test_insufficient_data_raises_error(self, small_panel):
        with pytest.raises(InsufficientDataError):
            optimal_timing(small_panel, min_observations=100)

    def test_empty_entry_horizons_raises_value_error(self, panel):
        with pytest.raises(ValueError):
            optimal_timing(panel, entry_horizons=[])

    def test_non_divergence_panel_raises_type_error(self):
        with pytest.raises(TypeError):
            optimal_timing("not a panel")

    def test_missing_relative_horizon_column_raises(self):
        df = pd.DataFrame(
            {
                "observation_date": pd.date_range("2020-01-01", periods=5),
                "target_period": ["2020-06"] * 5,
                "fundamental_value": [100.0] * 5,
                "forward_value": [98.0] * 5,
                "divergence": [2.0] * 5,
                "relative_horizon": [3] * 5,
                "data_vintage": pd.date_range("2020-01-01", periods=5),
                "settlement_value": [np.nan] * 5,
            }
        )
        # Build a panel without the relative_horizon column (bypass validation).
        bad_df = df.drop(columns=["relative_horizon"])
        bad_panel = DivergencePanel.__new__(DivergencePanel)
        bad_panel._data = bad_df
        with pytest.raises(ValueError, match="relative_horizon"):
            optimal_timing(bad_panel)

    def test_horizon_rankings_sorted_by_convergence_ratio(self, panel):
        result = optimal_timing(panel, objective="convergence_ratio")
        ratios = [result.horizon_metrics[h].convergence_ratio for h in result.horizon_rankings]
        finite = [r for r in ratios if not np.isnan(r)]
        assert finite == sorted(finite, reverse=True)

    def test_horizon_rankings_sorted_by_return(self, panel):
        result = optimal_timing(panel, objective="return")
        returns = [result.horizon_metrics[h].expected_return for h in result.horizon_rankings]
        assert returns == sorted(returns, reverse=True)

    def test_horizon_rankings_sorted_by_hit_rate(self, panel):
        result = optimal_timing(panel, objective="hit_rate")
        hit_rates = [result.horizon_metrics[h].hit_rate for h in result.horizon_rankings]
        assert hit_rates == sorted(hit_rates, reverse=True)

    def test_hit_rate_between_zero_and_one(self, panel):
        result = optimal_timing(panel)
        for _h, m in result.horizon_metrics.items():
            assert 0.0 <= m.hit_rate <= 1.0

    def test_n_observations_positive(self, panel):
        result = optimal_timing(panel)
        for _h, m in result.horizon_metrics.items():
            assert m.n_observations > 0

    def test_ci_lower_lte_ci_upper(self, panel):
        result = optimal_timing(panel)
        for _h, m in result.horizon_metrics.items():
            # With ample cohorts the days CI is a proper (non-None) interval.
            assert m.ci_lower is not None and m.ci_upper is not None
            assert m.days_estimate_reliable is True
            assert m.ci_lower <= m.ci_upper

    def test_single_entry_horizon(self, panel):
        result = optimal_timing(panel, entry_horizons=[4])
        assert result.best_horizon == 4
        assert len(result.horizon_rankings) == 1

    def test_min_observations_filters_horizons(self, panel):
        # With a very high min_observations, some horizons may be filtered out
        result = optimal_timing(panel, entry_horizons=[2, 3, 4, 5], min_observations=5)
        assert len(result.horizon_metrics) >= 1


# ---------------------------------------------------------------------------
# expected_convergence tests
# ---------------------------------------------------------------------------


class TestExpectedConvergence:
    """Tests for the expected_convergence() function."""

    # Use min_observations=5 so the synthetic panel (which has ~7-15 cohorts
    # per horizon pair) meets the requirement comfortably.
    _MIN_OBS = 5

    def test_returns_convergence_estimate(self, panel):
        est = expected_convergence(panel, entry_horizon=4, min_observations=self._MIN_OBS)
        assert isinstance(est, ConvergenceEstimate)

    def test_n_observations_positive(self, panel):
        est = expected_convergence(panel, entry_horizon=4, min_observations=self._MIN_OBS)
        assert est.n_observations > 0

    def test_ci_lower_lte_ci_upper(self, panel):
        est = expected_convergence(panel, entry_horizon=4, min_observations=self._MIN_OBS)
        assert est.ci_lower <= est.ci_upper

    def test_success_rate_between_zero_and_one(self, panel):
        est = expected_convergence(panel, entry_horizon=4, min_observations=self._MIN_OBS)
        assert 0.0 <= est.historical_success_rate <= 1.0

    def test_expected_days_positive(self, panel):
        est = expected_convergence(
            panel, entry_horizon=4, exit_horizon=1, min_observations=self._MIN_OBS
        )
        assert est.expected_days > 0

    def test_current_divergence_scales_estimate(self, panel):
        est_none = expected_convergence(
            panel,
            entry_horizon=4,
            current_divergence=None,
            min_observations=self._MIN_OBS,
        )
        est_large = expected_convergence(
            panel,
            entry_horizon=4,
            current_divergence=20.0,
            min_observations=self._MIN_OBS,
        )
        est_small = expected_convergence(
            panel,
            entry_horizon=4,
            current_divergence=1.0,
            min_observations=self._MIN_OBS,
        )
        # The unscaled (None) path returns a valid estimate.
        assert isinstance(est_none, ConvergenceEstimate)
        # Large divergence should yield larger expected convergence than small
        assert est_large.point_estimate >= est_small.point_estimate

    def test_higher_confidence_widens_interval(self, panel):
        est_90 = expected_convergence(
            panel,
            entry_horizon=4,
            confidence_level=0.90,
            min_observations=self._MIN_OBS,
        )
        est_99 = expected_convergence(
            panel,
            entry_horizon=4,
            confidence_level=0.99,
            min_observations=self._MIN_OBS,
        )
        width_90 = est_90.ci_upper - est_90.ci_lower
        width_99 = est_99.ci_upper - est_99.ci_lower
        assert width_99 >= width_90

    def test_insufficient_data_raises_error(self, small_panel):
        with pytest.raises(InsufficientDataError):
            expected_convergence(small_panel, entry_horizon=3, min_observations=100)

    def test_non_divergence_panel_raises_type_error(self):
        with pytest.raises(TypeError):
            expected_convergence(42, entry_horizon=3)

    def test_exit_horizon_fallback_to_settlement(self, panel):
        # exit_horizon=1 is standard; expect valid result
        est = expected_convergence(
            panel, entry_horizon=3, exit_horizon=1, min_observations=self._MIN_OBS
        )
        assert isinstance(est, ConvergenceEstimate)

    def test_different_entry_horizons(self, panel):
        for h in [3, 4, 5]:
            est = expected_convergence(panel, entry_horizon=h, min_observations=self._MIN_OBS)
            assert isinstance(est, ConvergenceEstimate)
            assert est.n_observations > 0

    def test_expected_days_uses_requested_exit_horizon(self, panel):
        # With horizon-1/2 data present, exit_horizon=2 -> days = (entry-2)*21.
        est = expected_convergence(
            panel, entry_horizon=5, exit_horizon=2, min_observations=self._MIN_OBS
        )
        # All cohorts have a horizon-2 observation, so no settlement fallback.
        assert est.expected_days == pytest.approx((5 - 2) * 21)

    def test_days_ci_present_and_brackets_mean(self, panel):
        # With many cohorts the days CI is a proper (non-None) interval on the
        # expected mean and brackets the expected_days point estimate.
        est = expected_convergence(
            panel, entry_horizon=4, exit_horizon=1, min_observations=self._MIN_OBS
        )
        assert est.days_estimate_reliable is True
        # When every cohort shares the exit horizon, the CI is a legitimate point.
        assert est.days_ci_lower is not None
        assert est.days_ci_upper is not None
        assert est.days_ci_lower <= est.expected_days <= est.days_ci_upper


# ---------------------------------------------------------------------------
# _days_ci_on_mean unit tests (proper CI vs None+flag for small n)
# ---------------------------------------------------------------------------


class TestDaysCiOnMean:
    """The days interval is a CI on the EXPECTED mean, None+flag when n < 2."""

    def test_small_n_returns_none_and_unreliable(self):
        lo, hi, reliable = _days_ci_on_mean(np.array([42.0]))
        assert lo is None and hi is None
        assert reliable is False

    def test_empty_returns_none_and_unreliable(self):
        lo, hi, reliable = _days_ci_on_mean(np.array([]))
        assert lo is None and hi is None
        assert reliable is False

    def test_identical_values_give_point_interval_but_reliable(self):
        # All identical -> sampling std 0 -> CI on the mean is a (valid) point.
        lo, hi, reliable = _days_ci_on_mean(np.array([63.0, 63.0, 63.0]))
        assert reliable is True
        assert lo == pytest.approx(63.0)
        assert hi == pytest.approx(63.0)

    def test_varying_values_give_proper_interval(self):
        lo, hi, reliable = _days_ci_on_mean(np.array([21.0, 42.0, 63.0, 84.0]))
        assert reliable is True
        assert lo is not None and hi is not None
        assert lo < np.mean([21.0, 42.0, 63.0, 84.0]) < hi
        assert lo >= 0.0  # clamped non-negative


# ---------------------------------------------------------------------------
# Per-cohort (not global-min) convergence-days tests
# ---------------------------------------------------------------------------


def _deterministic_panel(horizons: list[int], n_targets: int = 30) -> DivergencePanel:
    """Build a panel with one observation per (target, horizon), no randomness."""
    rows = []
    base = pd.Timestamp("2020-01-01")
    for i in range(n_targets):
        # Distinct settlement month per target.
        settle = base + pd.DateOffset(months=12 + i)
        target_str = settle.strftime("%Y-%m")
        for h in horizons:
            obs = settle - pd.DateOffset(months=h)
            rows.append(
                {
                    "observation_date": obs,
                    "target_period": target_str,
                    "fundamental_value": 100.0,
                    "forward_value": 100.0 - float(h),  # divergence shrinks at low h
                    "divergence": float(h),
                    "relative_horizon": h,
                    "data_vintage": obs,
                    "settlement_value": np.nan,
                }
            )
    return DivergencePanel(pd.DataFrame(rows))


class TestConvergenceDaysPerHorizon:
    """Days are computed from the per-cohort exit horizon, not a global min."""

    def test_exit_horizon_ordering_drives_days_not_global_min(self):
        # exit_horizons listed as [2, 1]: the loop selects 2 first (2 < 4),
        # so days = (4 - 2) * 21 = 42. The OLD global-min logic used
        # min([2, 1]) = 1 -> (4 - 1) * 21 = 63. The fix must yield 42.
        panel = _deterministic_panel([1, 2, 4])
        result = optimal_timing(
            panel,
            entry_horizons=[4],
            exit_horizons=[2, 1],
            min_observations=5,
        )
        m = result.horizon_metrics[4]
        assert m.expected_convergence_days == pytest.approx(42.0)
        assert m.expected_convergence_days != pytest.approx(63.0)

    def test_days_differ_across_entry_horizons(self):
        # With exit_horizons=[1], days = (h - 1) * 21, distinct per entry h.
        panel = _deterministic_panel([1, 3, 5])
        result = optimal_timing(
            panel,
            entry_horizons=[3, 5],
            exit_horizons=[1],
            min_observations=5,
        )
        assert result.horizon_metrics[3].expected_convergence_days == pytest.approx((3 - 1) * 21)
        assert result.horizon_metrics[5].expected_convergence_days == pytest.approx((5 - 1) * 21)


# ---------------------------------------------------------------------------
# ConfigurationError is raised for bad config AND catchable as ValueError
# ---------------------------------------------------------------------------


class TestConfigurationErrors:
    """Config/usage errors raise ConfigurationError (a ValueError subclass)."""

    def test_invalid_objective_is_configuration_error(self, panel):
        with pytest.raises(ConfigurationError):
            optimal_timing(panel, objective="nonsense")

    def test_invalid_objective_still_catchable_as_value_error(self, panel):
        with pytest.raises(ValueError):
            optimal_timing(panel, objective="nonsense")

    def test_empty_entry_horizons_is_configuration_error(self, panel):
        with pytest.raises(ConfigurationError):
            optimal_timing(panel, entry_horizons=[])

    def test_empty_entry_horizons_still_value_error(self, panel):
        with pytest.raises(ValueError):
            optimal_timing(panel, entry_horizons=[])

    def test_invalid_exit_string_is_configuration_error(self, panel):
        with pytest.raises(ConfigurationError):
            optimal_timing(panel, exit_horizons=["not_valid"])

    def test_invalid_exit_string_still_value_error(self, panel):
        with pytest.raises(ValueError, match="Only 'settlement'"):
            optimal_timing(panel, exit_horizons=["not_valid"])

    def test_missing_relative_horizon_is_configuration_error(self):
        df = pd.DataFrame(
            {
                "observation_date": pd.date_range("2020-01-01", periods=5),
                "target_period": ["2020-06"] * 5,
                "fundamental_value": [100.0] * 5,
                "forward_value": [98.0] * 5,
                "divergence": [2.0] * 5,
                "relative_horizon": [3] * 5,
                "data_vintage": pd.date_range("2020-01-01", periods=5),
                "settlement_value": [np.nan] * 5,
            }
        )
        bad_df = df.drop(columns=["relative_horizon"])
        bad_panel = DivergencePanel.__new__(DivergencePanel)
        bad_panel._data = bad_df
        with pytest.raises(ConfigurationError, match="relative_horizon"):
            optimal_timing(bad_panel)
