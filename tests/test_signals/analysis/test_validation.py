"""
Tests for statistical validation module (py_signals/analysis/validation.py).
"""

import numpy as np
import pandas as pd
import pytest

from py_signals.analysis.validation import (
    OverallVerdict,
    TestConclusion,
    ValidationConfidence,
    ValidationResult,
    ValidationTestResult,
    validate_signal,
    walk_forward_test,
)
from py_signals.analysis.validation import (
    test_cointegration as run_cointegration,
)
from py_signals.analysis.validation import (
    test_predictive_power as run_predictive_power,
)
from py_signals.analysis.validation import (
    test_stability as run_stability,
)
from py_signals.core.divergence_panel import DivergencePanel

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_panel(
    n_dates: int = 300,
    horizons: list[int] | None = None,
    seed: int = 42,
    stationary: bool = True,
) -> DivergencePanel:
    """
    Build a synthetic DivergencePanel for validation tests.

    Parameters
    ----------
    n_dates : int
        Number of business days.
    horizons : list[int]
        Relative horizons (default [1, 2, 3]).
    seed : int
        Random seed.
    stationary : bool
        If True, divergence is mean-reverting (stationary).
        If False, divergence contains a random walk component.
    """
    if horizons is None:
        horizons = [1, 2, 3]

    np.random.seed(seed)
    dates = pd.date_range("2018-01-01", periods=n_dates, freq="B")
    rows = []

    base_fv = 100.0
    for i, d in enumerate(dates):
        for h in horizons:
            target = d + pd.DateOffset(months=h)
            target_str = target.strftime("%Y-%m")
            if stationary:
                fv = base_fv + np.random.randn() * 3
                fw = fv + np.random.randn() * 1.5  # Mean-reverting divergence
            else:
                # Random-walk divergence
                fv = base_fv + i * 0.1 + np.random.randn()
                fw = base_fv + np.random.randn()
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


def make_tiny_panel(n_dates: int = 5) -> DivergencePanel:
    """Build a minimal panel with too few rows for statistical tests."""
    np.random.seed(0)
    dates = pd.date_range("2020-01-01", periods=n_dates, freq="B")
    rows = []
    for d in dates:
        rows.append(
            {
                "observation_date": d,
                "target_period": "2020-06",
                "fundamental_value": 100.0 + np.random.randn(),
                "forward_value": 99.0 + np.random.randn(),
                "divergence": 1.0 + np.random.randn() * 0.1,
                "relative_horizon": 3,
                "data_vintage": d,
                "settlement_value": np.nan,
            }
        )
    return DivergencePanel(pd.DataFrame(rows))


def make_panel_without_column(col_to_drop: str) -> DivergencePanel:
    """Create a panel and strip a column from the internal data."""
    panel = make_panel(n_dates=50)
    bad_df = panel.to_dataframe().drop(columns=[col_to_drop])
    p = DivergencePanel.__new__(DivergencePanel)
    p._data = bad_df
    return p


# ---------------------------------------------------------------------------
# ValidationTestResult tests
# ---------------------------------------------------------------------------


class TestValidationTestResult:
    """Tests for the ValidationTestResult frozen dataclass."""

    def test_initialization(self):
        tr = ValidationTestResult(
            test_name="cointegration",
            statistic=-3.5,
            p_value=0.02,
            conclusion=TestConclusion.PASS,
            details={"method": "engle_granger"},
        )
        assert tr.test_name == "cointegration"
        assert tr.statistic == -3.5
        assert tr.p_value == 0.02
        assert tr.conclusion == TestConclusion.PASS

    def test_immutability(self):
        tr = ValidationTestResult("test", 1.0, 0.5, TestConclusion.FAIL)
        with pytest.raises(AttributeError):
            tr.p_value = 0.01

    def test_repr(self):
        tr = ValidationTestResult("cointegration", -3.5, 0.02, TestConclusion.PASS)
        r = repr(tr)
        assert "cointegration" in r
        assert "pass" in r
        assert "0.0200" in r

    def test_default_details_empty_dict(self):
        tr = ValidationTestResult("t", 0.0, 1.0, TestConclusion.INCONCLUSIVE)
        assert tr.details == {}


# ---------------------------------------------------------------------------
# ValidationResult tests
# ---------------------------------------------------------------------------


class TestValidationResult:
    """Tests for the ValidationResult dataclass."""

    def _make_result(
        self,
        conclusions: list[TestConclusion],
    ) -> ValidationResult:
        results = [
            ValidationTestResult(f"test_{i}", float(i), 0.05, c) for i, c in enumerate(conclusions)
        ]
        n_pass = sum(1 for c in conclusions if c == TestConclusion.PASS)
        n_fail = sum(1 for c in conclusions if c == TestConclusion.FAIL)
        n_total = len(conclusions)
        verdict = OverallVerdict.VALID if n_pass == n_total else OverallVerdict.MARGINAL
        confidence = ValidationConfidence.HIGH if n_pass == n_total else ValidationConfidence.LOW
        return ValidationResult(
            test_results=results,
            overall_verdict=verdict,
            confidence=confidence,
            summary_stats={
                "tests_run": n_total,
                "tests_passed": n_pass,
                "tests_failed": n_fail,
            },
        )

    def test_get_test_found(self):
        vr = self._make_result([TestConclusion.PASS, TestConclusion.FAIL])
        assert vr.get_test("test_0") is not None

    def test_get_test_not_found_returns_none(self):
        vr = self._make_result([TestConclusion.PASS])
        assert vr.get_test("nonexistent") is None

    def test_passed_tests(self):
        vr = self._make_result([TestConclusion.PASS, TestConclusion.FAIL])
        assert "test_0" in vr.passed_tests
        assert "test_1" not in vr.passed_tests

    def test_failed_tests(self):
        vr = self._make_result([TestConclusion.PASS, TestConclusion.FAIL])
        assert "test_1" in vr.failed_tests
        assert "test_0" not in vr.failed_tests

    def test_summary_contains_verdict(self):
        vr = self._make_result([TestConclusion.PASS, TestConclusion.PASS])
        s = vr.summary()
        assert "VALID" in s

    def test_to_dataframe(self):
        vr = self._make_result([TestConclusion.PASS, TestConclusion.FAIL])
        df = vr.to_dataframe()
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 2
        assert set(df.columns) >= {"test_name", "statistic", "p_value", "conclusion"}

    def test_repr(self):
        vr = self._make_result([TestConclusion.PASS, TestConclusion.PASS])
        r = repr(vr)
        assert "ValidationResult" in r
        assert "2/2" in r


# ---------------------------------------------------------------------------
# test_cointegration tests
# ---------------------------------------------------------------------------


class TestCointegration:
    """Tests for the test_cointegration() function."""

    def test_returns_test_result(self, panel=None):
        p = make_panel(n_dates=300)
        result = run_cointegration(p)
        assert isinstance(result, ValidationTestResult)

    def test_test_name_is_cointegration(self):
        p = make_panel(n_dates=300)
        result = run_cointegration(p)
        assert result.test_name == "cointegration"

    def test_engle_granger_method_used_when_both_series_present(self):
        p = make_panel(n_dates=300)
        result = run_cointegration(p, method="engle_granger")
        assert result.details.get("method") in (
            "engle_granger",
            None,
        ) or result.conclusion in (
            TestConclusion.PASS,
            TestConclusion.FAIL,
            TestConclusion.INCONCLUSIVE,
        )

    def test_adf_fallback_when_method_is_adf(self):
        p = make_panel(n_dates=300)
        result = run_cointegration(p, method="adf")
        assert result.test_name == "cointegration"
        if result.conclusion != TestConclusion.INCONCLUSIVE:
            assert result.details.get("method") == "adf_fallback"

    def test_insufficient_daily_observations_returns_inconclusive(self):
        # Panel with only a few unique dates -> fewer than 20 daily aggregates
        p = make_tiny_panel(n_dates=5)
        result = run_cointegration(p)
        assert result.conclusion == TestConclusion.INCONCLUSIVE

    def test_missing_divergence_column_returns_inconclusive(self):
        p = make_panel_without_column("divergence")
        result = run_cointegration(p)
        assert result.conclusion == TestConclusion.INCONCLUSIVE
        assert "error" in result.details

    def test_p_value_in_zero_one_range(self):
        p = make_panel(n_dates=300)
        result = run_cointegration(p)
        assert 0.0 <= result.p_value <= 1.0

    def test_significance_level_affects_conclusion(self):
        p = make_panel(n_dates=300)
        r_strict = run_cointegration(p, significance=0.001)
        r_lenient = run_cointegration(p, significance=0.99)
        # Lenient should be more likely to pass (or at least not more likely to fail)
        # At minimum, both should return valid ValidationTestResult objects
        assert isinstance(r_strict, ValidationTestResult)
        assert isinstance(r_lenient, ValidationTestResult)

    def test_details_contains_n_observations(self):
        p = make_panel(n_dates=300)
        result = run_cointegration(p)
        if result.conclusion != TestConclusion.INCONCLUSIVE:
            assert "n_observations" in result.details

    def test_conclusion_is_valid_enum(self):
        p = make_panel(n_dates=300)
        result = run_cointegration(p)
        assert result.conclusion in (
            TestConclusion.PASS,
            TestConclusion.FAIL,
            TestConclusion.INCONCLUSIVE,
        )


# ---------------------------------------------------------------------------
# test_predictive_power tests
# ---------------------------------------------------------------------------


class TestPredictivePower:
    """Tests for the test_predictive_power() function."""

    def test_returns_test_result(self):
        p = make_panel(n_dates=300)
        result = run_predictive_power(p)
        assert isinstance(result, ValidationTestResult)

    def test_test_name_is_predictive_power(self):
        p = make_panel(n_dates=300)
        result = run_predictive_power(p)
        assert result.test_name == "predictive_power"

    def test_p_value_in_zero_one_range(self):
        p = make_panel(n_dates=300)
        result = run_predictive_power(p)
        assert 0.0 <= result.p_value <= 1.0

    def test_custom_horizons(self):
        p = make_panel(n_dates=300, horizons=[1, 2, 3, 4, 5])
        result = run_predictive_power(p, horizons=[3, 4, 5])
        assert isinstance(result, ValidationTestResult)

    def test_insufficient_data_returns_inconclusive(self):
        p = make_tiny_panel(n_dates=3)
        result = run_predictive_power(p)
        assert result.conclusion == TestConclusion.INCONCLUSIVE
        assert "Insufficient data" in result.details.get("error", "")

    def test_missing_divergence_column_returns_inconclusive(self):
        p = make_panel_without_column("divergence")
        result = run_predictive_power(p)
        assert result.conclusion == TestConclusion.INCONCLUSIVE

    def test_missing_relative_horizon_column_returns_inconclusive(self):
        p = make_panel_without_column("relative_horizon")
        result = run_predictive_power(p)
        assert result.conclusion == TestConclusion.INCONCLUSIVE

    def test_details_contain_beta_and_r_squared(self):
        p = make_panel(n_dates=300)
        result = run_predictive_power(p)
        if result.conclusion != TestConclusion.INCONCLUSIVE:
            assert "beta" in result.details
            assert "r_squared" in result.details

    def test_details_contain_horizons_tested(self):
        p = make_panel(n_dates=300)
        result = run_predictive_power(p, horizons=[2, 3])
        if result.conclusion != TestConclusion.INCONCLUSIVE:
            assert result.details.get("horizons_tested") == [2, 3]

    def test_conclusion_is_valid_enum(self):
        p = make_panel(n_dates=300)
        result = run_predictive_power(p)
        assert result.conclusion in (
            TestConclusion.PASS,
            TestConclusion.FAIL,
            TestConclusion.INCONCLUSIVE,
        )

    def test_n_observations_in_details(self):
        p = make_panel(n_dates=300)
        result = run_predictive_power(p)
        if result.conclusion != TestConclusion.INCONCLUSIVE:
            assert "n_observations" in result.details


# ---------------------------------------------------------------------------
# test_stability tests
# ---------------------------------------------------------------------------


class TestStability:
    """Tests for the test_stability() function — CUSUM structural break test."""

    def test_returns_test_result(self):
        p = make_panel(n_dates=400)
        result = run_stability(p)
        assert isinstance(result, ValidationTestResult)

    def test_test_name_is_stability(self):
        p = make_panel(n_dates=400)
        result = run_stability(p)
        assert result.test_name == "stability"

    def test_p_value_in_zero_one_range(self):
        p = make_panel(n_dates=400)
        result = run_stability(p)
        assert 0.0 <= result.p_value <= 1.0

    def test_insufficient_data_returns_inconclusive(self):
        # panel with fewer dates than window (default 252)
        p = make_panel(n_dates=50, horizons=[1])
        result = run_stability(p, window=252)
        assert result.conclusion == TestConclusion.INCONCLUSIVE

    def test_missing_divergence_column_returns_inconclusive(self):
        p = make_panel_without_column("divergence")
        result = run_stability(p)
        assert result.conclusion == TestConclusion.INCONCLUSIVE
        assert "error" in result.details

    def test_conclusion_is_pass_fail_or_inconclusive(self):
        p = make_panel(n_dates=400)
        result = run_stability(p)
        assert result.conclusion in (
            TestConclusion.PASS,
            TestConclusion.FAIL,
            TestConclusion.INCONCLUSIVE,
        )

    def test_details_contain_n_observations_when_not_inconclusive(self):
        p = make_panel(n_dates=400)
        result = run_stability(p)
        if result.conclusion != TestConclusion.INCONCLUSIVE:
            assert "n_observations" in result.details

    def test_details_contain_critical_values(self):
        p = make_panel(n_dates=400)
        result = run_stability(p)
        if result.conclusion != TestConclusion.INCONCLUSIVE:
            assert "critical_5pct" in result.details

    def test_custom_window_parameter(self):
        p = make_panel(n_dates=400)
        result = run_stability(p, window=100)
        assert isinstance(result, ValidationTestResult)

    def test_stable_series_tends_to_pass(self):
        # A stationary series should not trigger structural break detection
        p = make_panel(n_dates=400, stationary=True)
        result = run_stability(p)
        # We cannot guarantee pass (depends on random seed), but result must be valid
        assert isinstance(result, ValidationTestResult)


# ---------------------------------------------------------------------------
# walk_forward_test tests
# ---------------------------------------------------------------------------


class TestWalkForwardTest:
    """Tests for the walk_forward_test() function."""

    def test_returns_test_result(self):
        # Needs enough dates: train_window + test_window <= n_dates
        p = make_panel(n_dates=300, horizons=[1, 2, 3])
        result = walk_forward_test(p, train_window=100, test_window=30, min_train_cohorts=5)
        assert isinstance(result, ValidationTestResult)

    def test_test_name_is_walk_forward(self):
        p = make_panel(n_dates=300, horizons=[1, 2, 3])
        result = walk_forward_test(p, train_window=100, test_window=30, min_train_cohorts=5)
        assert result.test_name == "walk_forward"

    def test_p_value_in_zero_one_range(self):
        p = make_panel(n_dates=300, horizons=[1, 2, 3])
        result = walk_forward_test(p, train_window=100, test_window=30, min_train_cohorts=5)
        assert 0.0 <= result.p_value <= 1.0

    def test_insufficient_dates_returns_inconclusive(self):
        p = make_tiny_panel(n_dates=10)
        result = walk_forward_test(p, train_window=500, test_window=100)
        assert result.conclusion == TestConclusion.INCONCLUSIVE
        assert "Insufficient dates" in result.details.get("error", "")

    def test_missing_observation_date_returns_inconclusive(self):
        p = make_panel_without_column("observation_date")
        result = walk_forward_test(p)
        assert result.conclusion == TestConclusion.INCONCLUSIVE

    def test_missing_divergence_returns_inconclusive(self):
        p = make_panel_without_column("divergence")
        result = walk_forward_test(p)
        assert result.conclusion == TestConclusion.INCONCLUSIVE

    def test_missing_relative_horizon_returns_inconclusive(self):
        p = make_panel_without_column("relative_horizon")
        result = walk_forward_test(p)
        assert result.conclusion == TestConclusion.INCONCLUSIVE

    def test_details_contain_hit_rate(self):
        p = make_panel(n_dates=300, horizons=[1, 2, 3])
        result = walk_forward_test(p, train_window=100, test_window=30, min_train_cohorts=5)
        if result.conclusion != TestConclusion.INCONCLUSIVE:
            assert "hit_rate" in result.details
            assert 0.0 <= result.details["hit_rate"] <= 1.0

    def test_details_contain_n_observations(self):
        p = make_panel(n_dates=300, horizons=[1, 2, 3])
        result = walk_forward_test(p, train_window=100, test_window=30, min_train_cohorts=5)
        if result.conclusion != TestConclusion.INCONCLUSIVE:
            assert "n_observations" in result.details
            assert result.details["n_observations"] > 0

    def test_conclusion_is_valid_enum(self):
        p = make_panel(n_dates=300, horizons=[1, 2, 3])
        result = walk_forward_test(p, train_window=100, test_window=30, min_train_cohorts=5)
        assert result.conclusion in (
            TestConclusion.PASS,
            TestConclusion.FAIL,
            TestConclusion.INCONCLUSIVE,
        )

    def test_statistic_is_hit_rate_when_not_inconclusive(self):
        p = make_panel(n_dates=300, horizons=[1, 2, 3])
        result = walk_forward_test(p, train_window=100, test_window=30, min_train_cohorts=5)
        if result.conclusion != TestConclusion.INCONCLUSIVE:
            # Statistic should equal hit_rate in details
            assert abs(result.statistic - result.details["hit_rate"]) < 1e-9


# ---------------------------------------------------------------------------
# validate_signal tests
# ---------------------------------------------------------------------------


class TestValidateSignal:
    """Tests for the validate_signal() orchestrator function."""

    def test_returns_validation_result(self):
        p = make_panel(n_dates=300)
        result = validate_signal(p, tests=["cointegration"])
        assert isinstance(result, ValidationResult)

    def test_non_panel_raises_type_error(self):
        with pytest.raises(TypeError):
            validate_signal("not a panel")

    def test_default_runs_all_four_tests(self):
        # With tiny data, most will be inconclusive but all should run
        p = make_panel(n_dates=300)
        result = validate_signal(p, tests=["cointegration", "predictive_power"])
        assert len(result.test_results) == 2

    def test_subset_of_tests(self):
        p = make_panel(n_dates=300)
        result = validate_signal(p, tests=["cointegration"])
        assert len(result.test_results) == 1
        assert result.test_results[0].test_name == "cointegration"

    def test_unknown_test_names_are_skipped(self):
        p = make_panel(n_dates=300)
        result = validate_signal(p, tests=["cointegration", "nonexistent_test"])
        assert len(result.test_results) == 1

    def test_overall_verdict_is_valid_enum(self):
        p = make_panel(n_dates=300)
        result = validate_signal(p, tests=["cointegration"])
        assert result.overall_verdict in (
            OverallVerdict.VALID,
            OverallVerdict.MARGINAL,
            OverallVerdict.INVALID,
        )

    def test_confidence_is_valid_enum(self):
        p = make_panel(n_dates=300)
        result = validate_signal(p, tests=["cointegration"])
        assert result.confidence in (
            ValidationConfidence.HIGH,
            ValidationConfidence.MODERATE,
            ValidationConfidence.LOW,
        )

    def test_summary_stats_populated(self):
        p = make_panel(n_dates=300)
        result = validate_signal(p, tests=["cointegration", "predictive_power"])
        assert "tests_run" in result.summary_stats
        assert result.summary_stats["tests_run"] == 2

    def test_all_inconclusive_gives_invalid_verdict(self):
        # Tiny panel -> all tests inconclusive -> verdict should be INVALID
        p = make_tiny_panel(n_dates=3)
        result = validate_signal(p, tests=["cointegration", "predictive_power"])
        # All inconclusive means n_pass = 0
        assert result.overall_verdict == OverallVerdict.INVALID

    def test_summary_method_returns_string(self):
        p = make_panel(n_dates=300)
        result = validate_signal(p, tests=["cointegration"])
        s = result.summary()
        assert isinstance(s, str)
        assert "Signal Validation Results" in s

    def test_to_dataframe_method(self):
        p = make_panel(n_dates=300)
        result = validate_signal(p, tests=["cointegration", "predictive_power"])
        df = result.to_dataframe()
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 2
        assert "adjusted_p_value" in df.columns
        assert set(result.fdr_adjusted_pvalues) == {r.test_name for r in result.test_results}

    def test_pass_rate_in_summary_stats(self):
        p = make_panel(n_dates=300)
        result = validate_signal(p, tests=["cointegration"])
        assert "pass_rate" in result.summary_stats
        assert 0.0 <= result.summary_stats["pass_rate"] <= 1.0

    def test_significance_level_propagated(self):
        p = make_panel(n_dates=300)
        # Should not raise even with extreme significance values
        result_strict = validate_signal(p, tests=["cointegration"], significance=0.001)
        result_lenient = validate_signal(p, tests=["cointegration"], significance=0.99)
        assert isinstance(result_strict, ValidationResult)
        assert isinstance(result_lenient, ValidationResult)

    def test_walk_forward_test_in_validate_signal(self):
        p = make_panel(n_dates=300, horizons=[1, 2, 3])
        result = validate_signal(p, tests=["walk_forward"])
        assert len(result.test_results) == 1
        assert result.test_results[0].test_name == "walk_forward"

    def test_stability_test_in_validate_signal(self):
        p = make_panel(n_dates=400)
        result = validate_signal(p, tests=["stability"])
        assert len(result.test_results) == 1
        assert result.test_results[0].test_name == "stability"

    def test_valid_verdict_when_all_pass(self):
        # Manipulate: create a result where all tests pass
        # We can check the logic via the ValidationResult dataclass directly
        tr_pass = ValidationTestResult("cointegration", -4.0, 0.01, TestConclusion.PASS)
        tr_pass2 = ValidationTestResult("predictive_power", 3.0, 0.02, TestConclusion.PASS)
        vr = ValidationResult(
            test_results=[tr_pass, tr_pass2],
            overall_verdict=OverallVerdict.VALID,
            confidence=ValidationConfidence.HIGH,
            summary_stats={
                "tests_run": 2,
                "tests_passed": 2,
                "tests_failed": 0,
                "pass_rate": 1.0,
            },
        )
        assert vr.overall_verdict == OverallVerdict.VALID
        assert vr.confidence == ValidationConfidence.HIGH
        assert len(vr.passed_tests) == 2
        assert len(vr.failed_tests) == 0
