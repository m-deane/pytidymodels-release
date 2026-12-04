"""Tests for two surgical time-series step fixes.

FIX A (F-020): StepRolling / StepEwm must reject an unknown stat at prep()
rather than silently dropping it (rolling) or emitting a mislabeled mean (EWM).

FIX B (F-021): StepDate / StepFourier / StepCyclicEncode must raise at bake()
when their recorded source column is missing, rather than silently producing
zero features (strict-prep / silent-bake asymmetry -> train/serve skew).
"""

import pytest
import numpy as np
import pandas as pd

from py_recipes import recipe
from py_recipes.steps.timeseries import StepCyclicEncode


@pytest.fixture
def ts_data():
    """Time series data with a datetime column and numeric columns."""
    np.random.seed(0)
    n = 60
    return pd.DataFrame(
        {
            "date": pd.date_range("2021-01-01", periods=n, freq="D"),
            "value": np.arange(1, n + 1, dtype=float),
            "price": np.random.randn(n).cumsum() + 50,
        }
    )


# ---------------------------------------------------------------------------
# FIX A (F-020): unknown stat raises at prep()
# ---------------------------------------------------------------------------


class TestRollingUnknownStat:
    """StepRolling rejects unknown stats at prep() (was silently dropped)."""

    def test_rolling_unknown_stat_raises_at_prep(self, ts_data):
        rec = recipe().step_rolling(columns=["value"], window=3, stats=["median"])
        with pytest.raises(ValueError, match="median"):
            rec.prep(ts_data)

    def test_rolling_unknown_stat_lists_supported(self, ts_data):
        rec = recipe().step_rolling(columns=["value"], window=3, stats=["typo"])
        with pytest.raises(ValueError, match="mean"):
            rec.prep(ts_data)

    def test_rolling_mixed_valid_and_invalid_raises(self, ts_data):
        rec = recipe().step_rolling(columns=["value"], window=3, stats=["mean", "bogus"])
        with pytest.raises(ValueError, match="bogus"):
            rec.prep(ts_data)

    def test_rolling_valid_stats_still_work(self, ts_data):
        rec = recipe().step_rolling(
            columns=["value"], window=3, stats=["mean", "std", "min", "max", "sum"]
        )
        result = rec.prep(ts_data).bake(ts_data)
        for stat in ["mean", "std", "min", "max", "sum"]:
            assert f"value_rolling_3_{stat}" in result.columns


class TestEwmUnknownStat:
    """StepEwm rejects unknown stats at prep() (was a mislabeled mean)."""

    def test_ewm_unknown_stat_raises_at_prep(self, ts_data):
        rec = recipe().step_ewm(columns=["value"], span=5, statistics=["median"])
        with pytest.raises(ValueError, match="median"):
            rec.prep(ts_data)

    def test_ewm_unknown_stat_lists_supported(self, ts_data):
        rec = recipe().step_ewm(columns=["value"], span=5, statistics=["typo"])
        with pytest.raises(ValueError, match="mean"):
            rec.prep(ts_data)

    def test_ewm_mixed_valid_and_invalid_raises(self, ts_data):
        rec = recipe().step_ewm(columns=["value"], span=5, statistics=["mean", "bogus"])
        with pytest.raises(ValueError, match="bogus"):
            rec.prep(ts_data)

    def test_ewm_valid_stats_still_work(self, ts_data):
        rec = recipe().step_ewm(columns=["value"], span=5, statistics=["mean", "std", "var"])
        result = rec.prep(ts_data).bake(ts_data)
        for stat in ["mean", "std", "var"]:
            assert f"ewm_value_{stat}_5" in result.columns


# ---------------------------------------------------------------------------
# FIX B (F-021): missing-at-bake column raises (was a silent no-op)
# ---------------------------------------------------------------------------


class TestDateMissingColumnAtBake:
    """StepDate raises (not silent no-op) when its column is gone at bake."""

    def test_date_missing_column_at_bake_raises(self, ts_data):
        rec = recipe().step_date("date", features=["year", "month"])
        prepared = rec.prep(ts_data)

        new_data = ts_data.drop(columns=["date"])
        with pytest.raises(ValueError, match="date"):
            prepared.bake(new_data)

    def test_date_present_column_still_bakes(self, ts_data):
        rec = recipe().step_date("date", features=["year", "month"])
        prepared = rec.prep(ts_data)
        result = prepared.bake(ts_data)
        assert "date_year" in result.columns
        assert "date_month" in result.columns


class TestFourierMissingColumnAtBake:
    """StepFourier raises (not silent no-op) when its column is gone at bake."""

    def test_fourier_missing_column_at_bake_raises(self, ts_data):
        rec = recipe().step_fourier("date", period=365, K=2)
        prepared = rec.prep(ts_data)

        new_data = ts_data.drop(columns=["date"])
        with pytest.raises(ValueError, match="date"):
            prepared.bake(new_data)

    def test_fourier_present_column_still_bakes(self, ts_data):
        rec = recipe().step_fourier("date", period=365, K=2)
        prepared = rec.prep(ts_data)
        result = prepared.bake(ts_data)
        fourier_cols = [c for c in result.columns if c.startswith("fourier_")]
        assert len(fourier_cols) == 4  # 2 pairs (sin + cos)


class TestCyclicEncodeMissingColumnAtBake:
    """StepCyclicEncode raises (not silent no-op) when its column is gone."""

    def test_cyclic_missing_column_at_bake_raises(self, ts_data):
        step = StepCyclicEncode(column="date", features=["month", "dayofweek"])
        prepared = step.prep(ts_data)

        new_data = ts_data.drop(columns=["date"])
        with pytest.raises(ValueError, match="date"):
            prepared.bake(new_data)

    def test_cyclic_present_column_still_bakes(self, ts_data):
        step = StepCyclicEncode(column="date", features=["month", "dayofweek"])
        prepared = step.prep(ts_data)
        result = prepared.bake(ts_data)
        assert "date_month_sin" in result.columns
        assert "date_month_cos" in result.columns
        assert "date_dayofweek_sin" in result.columns
        assert "date_dayofweek_cos" in result.columns
