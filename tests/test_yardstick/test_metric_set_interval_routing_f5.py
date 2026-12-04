"""
Regression tests for F5: ``metric_set`` mis-routes interval-calibration metrics.

Bug: ``metric_set(...)``'s dispatcher called every metric as ``fn(truth,
estimate)``. The interval metrics have divergent signatures
(``interval_coverage(truth, lower, upper)``, ``interval_width(lower, upper)``,
``winkler_score(truth, lower, upper, alpha)``), so passing ``interval_width``
to ``metric_set`` bound ``lower=truth, upper=estimate`` and silently returned
``mean(estimate - truth)`` mislabelled as ``interval_width`` — with no error.

Fix: a ``requires_interval`` tag (mirroring ``requires_train``) lets
``metric_set`` route ``lower``/``upper`` (and ``alpha`` for Winkler) to interval
metrics and call them with their own signatures.

All arrays here are small and hand-computable so the expected numbers are exact.
"""

import numpy as np
import pandas as pd
import pytest

from py_yardstick.metrics import (
    interval_coverage,
    interval_width,
    metric_set,
    rmse,
    winkler_score,
)

# Shared hand-computable fixtures.
#
# truth     = [10, 20, 30, 40]
# estimate  = [12, 18, 33, 39]   (point predictions)
# lower     = [ 9, 15, 25, 38]
# upper     = [11, 25, 35, 42]
#
# interval_width = mean(upper - lower) = mean([2, 10, 10, 4]) = 26 / 4 = 6.5
# interval_coverage: truth in [lower, upper]?
#   10 in [9,11]=T, 20 in [15,25]=T, 30 in [25,35]=T, 40 in [38,42]=T -> 1.0
# mean(estimate - truth) = mean([2,-2,3,-1]) = 2/4 = 0.5  (the BOGUS value)
TRUTH = pd.Series([10.0, 20.0, 30.0, 40.0])
ESTIMATE = pd.Series([12.0, 18.0, 33.0, 39.0])
LOWER = pd.Series([9.0, 15.0, 25.0, 38.0])
UPPER = pd.Series([11.0, 25.0, 35.0, 42.0])

EXPECTED_WIDTH = 6.5
EXPECTED_COVERAGE = 1.0
BOGUS_MEAN_ESTIMATE_MINUS_TRUTH = 0.5


def _value(df: pd.DataFrame, metric_name: str) -> float:
    """Pull the scalar value for ``metric_name`` out of a yardstick frame."""
    row = df.loc[df["metric"] == metric_name, "value"]
    assert len(row) == 1, f"expected exactly one '{metric_name}' row, got {len(row)}"
    return float(row.iloc[0])


class TestMetricSetIntervalWidthRouting:
    """(a) ``metric_set`` returns the CORRECT interval value, not the bogus one."""

    def test_interval_width_in_set_matches_direct_call(self):
        ms = metric_set(interval_width)
        result = ms(TRUTH, ESTIMATE, lower=LOWER, upper=UPPER)

        direct = _value(interval_width(LOWER, UPPER), "interval_width")
        via_set = _value(result, "interval_width")

        assert via_set == pytest.approx(direct)
        assert via_set == pytest.approx(EXPECTED_WIDTH)

    def test_interval_width_in_set_is_not_the_bogus_value(self):
        """The pre-fix bug returned mean(estimate - truth); guard against it."""
        ms = metric_set(interval_width)
        result = ms(TRUTH, ESTIMATE, lower=LOWER, upper=UPPER)
        via_set = _value(result, "interval_width")

        # 6.5 (correct) must NOT collapse to 0.5 (the mislabelled estimate-truth).
        assert via_set != pytest.approx(BOGUS_MEAN_ESTIMATE_MINUS_TRUTH)

    def test_interval_coverage_in_set_matches_direct_call(self):
        ms = metric_set(interval_coverage)
        result = ms(TRUTH, ESTIMATE, lower=LOWER, upper=UPPER)

        direct = _value(interval_coverage(TRUTH, LOWER, UPPER), "interval_coverage")
        via_set = _value(result, "interval_coverage")

        assert via_set == pytest.approx(direct)
        assert via_set == pytest.approx(EXPECTED_COVERAGE)

    def test_winkler_in_set_matches_direct_call_and_routes_alpha(self):
        alpha = 0.1
        ms = metric_set(winkler_score)
        result = ms(TRUTH, ESTIMATE, lower=LOWER, upper=UPPER, alpha=alpha)

        direct = _value(winkler_score(TRUTH, LOWER, UPPER, alpha=alpha), "winkler_score")
        via_set = _value(result, "winkler_score")
        assert via_set == pytest.approx(direct)

        # alpha must actually be routed: a different alpha gives a different score
        # here because every truth value sits INSIDE its interval, so the score is
        # purely width (alpha-independent). Use a case with a miss instead.
        miss_truth = pd.Series([100.0, 20.0, 30.0, 40.0])  # 100 is above upper=11
        res_a = _value(
            ms(miss_truth, ESTIMATE, lower=LOWER, upper=UPPER, alpha=0.1),
            "winkler_score",
        )
        res_b = _value(
            ms(miss_truth, ESTIMATE, lower=LOWER, upper=UPPER, alpha=0.5),
            "winkler_score",
        )
        # Smaller alpha -> larger miss penalty (2/alpha) -> larger score.
        assert res_a > res_b


class TestMetricSetMixedNonInterval:
    """(b) a non-interval metric in the same set still works."""

    def test_rmse_alongside_interval_metric(self):
        ms = metric_set(rmse, interval_width)
        result = ms(TRUTH, ESTIMATE, lower=LOWER, upper=UPPER)

        # rmse over [2,-2,3,-1] residuals = sqrt(mean([4,4,9,1])) = sqrt(18/4)
        expected_rmse = float(np.sqrt(np.mean([4.0, 4.0, 9.0, 1.0])))
        assert _value(result, "rmse") == pytest.approx(expected_rmse)
        assert _value(result, "interval_width") == pytest.approx(EXPECTED_WIDTH)

    def test_rmse_only_set_unaffected_by_routing(self):
        ms = metric_set(rmse)
        result = ms(TRUTH, ESTIMATE)
        expected_rmse = float(np.sqrt(np.mean([4.0, 4.0, 9.0, 1.0])))
        assert _value(result, "rmse") == pytest.approx(expected_rmse)

    def test_full_mixed_set_all_correct(self):
        ms = metric_set(rmse, interval_coverage, interval_width, winkler_score)
        result = ms(TRUTH, ESTIMATE, lower=LOWER, upper=UPPER, alpha=0.05)

        assert _value(result, "interval_coverage") == pytest.approx(EXPECTED_COVERAGE)
        assert _value(result, "interval_width") == pytest.approx(EXPECTED_WIDTH)
        assert _value(result, "winkler_score") == pytest.approx(
            _value(winkler_score(TRUTH, LOWER, UPPER, alpha=0.05), "winkler_score")
        )


class TestMetricSetIntervalSkipWhenNoBounds:
    """An interval metric with no bounds is skipped+warned, not silently bogus."""

    def test_skip_and_warn_without_bounds(self):
        ms = metric_set(rmse, interval_width)
        with pytest.warns(RuntimeWarning, match="requires prediction-interval"):
            result = ms(TRUTH, ESTIMATE)
        # rmse still computed; interval_width skipped (absent), not bogus 0.5.
        assert "rmse" in result["metric"].values
        assert "interval_width" not in result["metric"].values

    def test_compute_requires_interval_flag(self):
        assert metric_set(interval_width).requires_interval is True
        assert metric_set(rmse).requires_interval is False


class TestDirectCallersUnchanged:
    """(c) direct calls to the interval metrics still return correct values."""

    def test_interval_width_direct(self):
        assert _value(interval_width(LOWER, UPPER), "interval_width") == pytest.approx(
            EXPECTED_WIDTH
        )

    def test_interval_coverage_direct(self):
        assert _value(interval_coverage(TRUTH, LOWER, UPPER), "interval_coverage") == pytest.approx(
            EXPECTED_COVERAGE
        )

    def test_winkler_direct(self):
        # All truth inside interval -> winkler == mean width == 6.5 (no penalty).
        assert _value(
            winkler_score(TRUTH, LOWER, UPPER, alpha=0.05), "winkler_score"
        ) == pytest.approx(EXPECTED_WIDTH)
