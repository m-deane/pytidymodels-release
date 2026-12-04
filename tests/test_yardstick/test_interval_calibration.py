"""
Tests for interval calibration metrics: interval_coverage, interval_width, winkler_score.
"""

import numpy as np
import pandas as pd
import pytest

from py_yardstick.metrics import interval_coverage, interval_width, winkler_score


class TestIntervalCoverage:
    """Tests for interval_coverage()."""

    def test_perfect_coverage(self):
        """All truth values inside the interval → coverage = 1.0."""
        truth = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        lower = pd.Series([0.0, 1.0, 2.0, 3.0, 4.0])
        upper = pd.Series([2.0, 3.0, 4.0, 5.0, 6.0])

        result = interval_coverage(truth, lower, upper)

        assert result["metric"].iloc[0] == "interval_coverage"
        assert result["value"].iloc[0] == 1.0

    def test_zero_coverage(self):
        """All truth values outside the interval → coverage = 0.0."""
        truth = pd.Series([10.0, 20.0, 30.0])
        lower = pd.Series([0.0, 0.0, 0.0])
        upper = pd.Series([1.0, 1.0, 1.0])

        result = interval_coverage(truth, lower, upper)
        assert result["value"].iloc[0] == 0.0

    def test_partial_coverage(self):
        """Some truth values inside, some outside → fractional coverage."""
        truth = pd.Series([1.5, 5.0, 2.5, 10.0])
        lower = pd.Series([1.0, 1.0, 2.0, 2.0])
        upper = pd.Series([2.0, 3.0, 3.0, 3.0])

        result = interval_coverage(truth, lower, upper)
        assert result["value"].iloc[0] == 0.5

    def test_boundary_values_included(self):
        """Truth exactly on the boundary is counted as covered (>=, <=)."""
        truth = pd.Series([1.0, 3.0])
        lower = pd.Series([1.0, 2.0])
        upper = pd.Series([2.0, 3.0])

        result = interval_coverage(truth, lower, upper)
        assert result["value"].iloc[0] == 1.0

    def test_nan_truth_excluded(self):
        """NaN in truth is excluded from calculation."""
        truth = pd.Series([1.5, np.nan, 2.5])
        lower = pd.Series([1.0, 1.0, 2.0])
        upper = pd.Series([2.0, 3.0, 3.0])

        result = interval_coverage(truth, lower, upper)
        assert result["value"].iloc[0] == 1.0

    def test_all_nan_returns_nan(self):
        """All NaN values → coverage is NaN."""
        truth = pd.Series([np.nan, np.nan])
        lower = pd.Series([0.0, 0.0])
        upper = pd.Series([1.0, 1.0])

        result = interval_coverage(truth, lower, upper)
        assert np.isnan(result["value"].iloc[0])

    def test_output_schema(self):
        """Output has exactly 'metric' and 'value' columns."""
        result = interval_coverage(pd.Series([1.0]), pd.Series([0.0]), pd.Series([2.0]))
        assert list(result.columns) == ["metric", "value"]
        assert len(result) == 1


class TestIntervalWidth:
    """Tests for interval_width()."""

    def test_uniform_width(self):
        """Constant-width intervals → mean = that width."""
        lower = pd.Series([0.0, 1.0, 2.0])
        upper = pd.Series([2.0, 3.0, 4.0])

        result = interval_width(lower, upper)
        assert result["metric"].iloc[0] == "interval_width"
        assert result["value"].iloc[0] == 2.0

    def test_varying_width(self):
        """Different widths → mean of widths."""
        lower = pd.Series([0.0, 0.0])
        upper = pd.Series([1.0, 3.0])

        result = interval_width(lower, upper)
        assert result["value"].iloc[0] == 2.0

    def test_zero_width(self):
        """Point intervals (width=0) → mean = 0."""
        lower = pd.Series([1.0, 2.0])
        upper = pd.Series([1.0, 2.0])

        result = interval_width(lower, upper)
        assert result["value"].iloc[0] == 0.0

    def test_nan_excluded(self):
        """NaN bounds excluded from calculation."""
        lower = pd.Series([0.0, np.nan, 2.0])
        upper = pd.Series([1.0, np.nan, 4.0])

        result = interval_width(lower, upper)
        assert result["value"].iloc[0] == 1.5

    def test_all_nan_returns_nan(self):
        """All NaN → width is NaN."""
        result = interval_width(pd.Series([np.nan]), pd.Series([np.nan]))
        assert np.isnan(result["value"].iloc[0])

    def test_output_schema(self):
        """Output has exactly 'metric' and 'value' columns."""
        result = interval_width(pd.Series([0.0]), pd.Series([1.0]))
        assert list(result.columns) == ["metric", "value"]

    def test_inverted_bounds_excluded_not_negative(self):
        """lower > upper must never silently produce a negative 'width'.

        Regression test: interval_width() used to compute upper - lower with
        no lower<=upper validation, so inverted bounds silently returned a
        negative number for a quantity that can never legitimately be
        negative. Inverted rows are now excluded from the mean (like NaN
        rows already are) and a RuntimeWarning is raised.
        """
        lower = pd.Series([7.0] * 5)
        upper = pd.Series([3.0] * 5)  # inverted: lower > upper for every row

        with pytest.warns(RuntimeWarning, match="lower > upper"):
            result = interval_width(lower, upper)

        value = result["value"].iloc[0]
        assert not (value < 0), f"interval_width must never be negative, got {value}"
        # All 5 rows are invalid/excluded -> nothing left to average -> NaN.
        assert np.isnan(value)

    def test_partially_inverted_bounds_excluded_from_mean(self):
        """Only the inverted rows are dropped; valid rows still contribute."""
        lower = pd.Series([0.0, 7.0, 2.0])
        upper = pd.Series([1.0, 3.0, 4.0])  # row 1 (index 1) is inverted

        with pytest.warns(RuntimeWarning, match="lower > upper"):
            result = interval_width(lower, upper)

        # Mean of the two valid widths: (1.0, 2.0) -> 1.5. The inverted row's
        # negative width (-4.0) must not be folded into the mean.
        assert result["value"].iloc[0] == pytest.approx(1.5)


class TestWinklerScore:
    """Tests for winkler_score()."""

    def test_perfect_coverage_equals_width(self):
        """When all truth inside, Winkler = mean width (no penalty)."""
        truth = pd.Series([1.5, 2.5])
        lower = pd.Series([1.0, 2.0])
        upper = pd.Series([2.0, 3.0])

        result = winkler_score(truth, lower, upper, alpha=0.05)
        assert result["metric"].iloc[0] == "winkler_score"
        assert result["value"].iloc[0] == pytest.approx(1.0, abs=1e-10)

    def test_undershoot_penalty(self):
        """Truth below lower → penalty = (2/alpha) * (lower - truth)."""
        truth = pd.Series([0.0])
        lower = pd.Series([1.0])
        upper = pd.Series([2.0])
        alpha = 0.05

        result = winkler_score(truth, lower, upper, alpha=alpha)
        expected = 1.0 + (2 / alpha) * 1.0  # width=1, undershoot=1
        assert result["value"].iloc[0] == pytest.approx(expected, abs=1e-10)

    def test_overshoot_penalty(self):
        """Truth above upper → penalty = (2/alpha) * (truth - upper)."""
        truth = pd.Series([5.0])
        lower = pd.Series([1.0])
        upper = pd.Series([2.0])
        alpha = 0.10

        result = winkler_score(truth, lower, upper, alpha=alpha)
        expected = 1.0 + (2 / 0.10) * 3.0  # width=1, overshoot=3
        assert result["value"].iloc[0] == pytest.approx(expected, abs=1e-10)

    def test_narrower_is_better_when_covered(self):
        """Narrower intervals score lower (better) when coverage is equal."""
        truth = pd.Series([1.5])
        narrow = winkler_score(truth, pd.Series([1.0]), pd.Series([2.0]))
        wide = winkler_score(truth, pd.Series([0.0]), pd.Series([3.0]))

        assert narrow["value"].iloc[0] < wide["value"].iloc[0]

    def test_nan_excluded(self):
        """NaN values excluded from calculation."""
        truth = pd.Series([1.5, np.nan])
        lower = pd.Series([1.0, 0.0])
        upper = pd.Series([2.0, 3.0])

        result = winkler_score(truth, lower, upper, alpha=0.05)
        expected_no_nan = winkler_score(pd.Series([1.5]), pd.Series([1.0]), pd.Series([2.0]))
        assert result["value"].iloc[0] == expected_no_nan["value"].iloc[0]

    def test_output_schema(self):
        """Output has exactly 'metric' and 'value' columns."""
        result = winkler_score(pd.Series([1.0]), pd.Series([0.0]), pd.Series([2.0]))
        assert list(result.columns) == ["metric", "value"]

    def test_inverted_bounds_excluded_not_double_penalized(self):
        """lower > upper must not silently double-penalize with a negative width.

        Regression test: with inverted bounds, the ``t < lo`` and ``t > hi``
        branches could both fire for a truth value inside the (nonsensical)
        inverted gap, double-penalizing while folding in a negative width
        term -- producing a number that looks like a valid Winkler score but
        isn't derived from a well-formed interval. Inverted rows are now
        excluded (like NaN rows already are) and a RuntimeWarning is raised.
        """
        truth = pd.Series([5.0] * 5)
        lower = pd.Series([7.0] * 5)
        upper = pd.Series([3.0] * 5)  # inverted: lower > upper for every row

        with pytest.warns(RuntimeWarning, match="lower > upper"):
            result = winkler_score(truth, lower, upper, alpha=0.05)

        # All 5 rows are invalid/excluded -> nothing left to average -> NaN,
        # never the previous silently-computed 156.0.
        assert np.isnan(result["value"].iloc[0])

    def test_partially_inverted_bounds_excluded_from_mean(self):
        """Only the inverted rows are dropped; valid rows still score normally."""
        truth = pd.Series([1.5, 5.0])
        lower = pd.Series([1.0, 7.0])
        upper = pd.Series([2.0, 3.0])  # row 1 (index 1) is inverted

        with pytest.warns(RuntimeWarning, match="lower > upper"):
            result = winkler_score(truth, lower, upper, alpha=0.05)

        expected_valid_only = winkler_score(
            pd.Series([1.5]), pd.Series([1.0]), pd.Series([2.0]), alpha=0.05
        )
        assert result["value"].iloc[0] == pytest.approx(expected_valid_only["value"].iloc[0])
