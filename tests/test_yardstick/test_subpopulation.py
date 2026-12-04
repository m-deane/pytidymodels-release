"""
Tests for py_yardstick.subpopulation module.

Tests group_evaluate, slice_by_time, slice_by_numeric, and AssertionSet.
"""

import numpy as np
import pandas as pd
import pytest

from py_yardstick import rmse, mae, r_squared, metric_set
from py_yardstick.subpopulation import (
    group_evaluate,
    slice_by_time,
    slice_by_numeric,
    AssertionSet,
)

# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def regression_data():
    """Sample regression data with group columns."""
    np.random.seed(42)
    n = 60
    return pd.DataFrame(
        {
            "truth": np.random.randn(n) * 10 + 50,
            "pred": np.random.randn(n) * 10 + 50,
            "region": (["East"] * 20) + (["West"] * 20) + (["North"] * 20),
            "segment": (["A", "B"] * 30),
            "date": pd.date_range("2023-01-01", periods=n, freq="D"),
            "value_col": np.linspace(0, 100, n),
        }
    )


@pytest.fixture
def perfect_data():
    """Data where predictions exactly match truth."""
    return pd.DataFrame(
        {
            "truth": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "pred": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "group": ["A", "A", "A", "B", "B", "B"],
        }
    )


# ============================================================================
# group_evaluate Tests
# ============================================================================


class TestGroupEvaluate:
    """Tests for group_evaluate()."""

    def test_single_group_column(self, regression_data):
        result = group_evaluate(regression_data, "truth", "pred", "region", metric_set(rmse, mae))
        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == ["group", "metric", "value", "n_obs"]
        # 3 regions x 2 metrics = 6 rows
        assert len(result) == 6
        assert set(result["group"]) == {"East", "West", "North"}
        assert set(result["metric"]) == {"rmse", "mae"}
        # Each group has 20 observations
        assert (result["n_obs"] == 20).all()

    def test_multiple_group_columns(self, regression_data):
        result = group_evaluate(regression_data, "truth", "pred", ["region", "segment"], [rmse])
        assert isinstance(result, pd.DataFrame)
        # 3 regions x 2 segments x 1 metric = 6 rows
        assert len(result) == 6
        assert "group" in result.columns
        # Groups should be tuple string representations
        for g in result["group"]:
            assert "(" in g  # tuple format

    def test_single_metric_function(self, regression_data):
        result = group_evaluate(regression_data, "truth", "pred", "region", rmse)
        assert len(result) == 3
        assert set(result["metric"]) == {"rmse"}

    def test_metric_list(self, regression_data):
        result = group_evaluate(regression_data, "truth", "pred", "region", [rmse, mae, r_squared])
        assert len(result) == 9  # 3 groups x 3 metrics
        assert set(result["metric"]) == {"rmse", "mae", "r_squared"}

    def test_metric_set_callable(self, regression_data):
        ms = metric_set(rmse, mae)
        result = group_evaluate(regression_data, "truth", "pred", "region", ms)
        assert len(result) == 6

    def test_perfect_predictions(self, perfect_data):
        result = group_evaluate(perfect_data, "truth", "pred", "group", [rmse, mae])
        rmse_vals = result.loc[result["metric"] == "rmse", "value"]
        mae_vals = result.loc[result["metric"] == "mae", "value"]
        assert (rmse_vals == 0.0).all()
        assert (mae_vals == 0.0).all()

    def test_missing_truth_col(self, regression_data):
        with pytest.raises(ValueError, match="truth_col 'nonexistent'"):
            group_evaluate(regression_data, "nonexistent", "pred", "region", [rmse])

    def test_missing_pred_col(self, regression_data):
        with pytest.raises(ValueError, match="pred_col 'nonexistent'"):
            group_evaluate(regression_data, "truth", "nonexistent", "region", [rmse])

    def test_missing_group_col(self, regression_data):
        with pytest.raises(ValueError, match="group_col 'nonexistent'"):
            group_evaluate(regression_data, "truth", "pred", "nonexistent", [rmse])

    def test_values_are_numeric(self, regression_data):
        result = group_evaluate(regression_data, "truth", "pred", "region", [rmse])
        assert result["value"].dtype in [np.float64, float]

    def test_n_obs_correct(self, regression_data):
        result = group_evaluate(regression_data, "truth", "pred", "region", [rmse])
        for _, row in result.iterrows():
            group_name = row["group"]
            expected_n = len(regression_data[regression_data["region"] == group_name])
            assert row["n_obs"] == expected_n


# ============================================================================
# group_evaluate train-threading Tests (R-c)
# ============================================================================


class TestGroupEvaluateTrainThreading:
    """Tests that group_evaluate threads train_col into scale-free TS metrics."""

    @pytest.fixture
    def ts_data(self):
        # Two groups, each with an in-sample (train) column for mase scaling.
        return pd.DataFrame(
            {
                "truth": [5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
                "pred": [4.8, 6.2, 6.9, 8.1, 9.2, 9.8],
                "train": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                "region": ["A", "A", "A", "B", "B", "B"],
            }
        )

    def test_train_col_enables_mase(self, ts_data):
        from py_yardstick import mase

        ms = metric_set(rmse, mae, mase)
        result = group_evaluate(ts_data, "truth", "pred", "region", ms, train_col="train")
        # mase must be present for both groups and finite (not silently dropped).
        mase_rows = result[result["metric"] == "mase"]
        assert len(mase_rows) == 2
        assert not mase_rows["value"].isna().any()
        assert np.isfinite(mase_rows["value"]).all()

    def test_without_train_col_skips_mase_with_warning(self, ts_data):
        from py_yardstick import mase

        ms = metric_set(rmse, mae, mase)
        with pytest.warns(RuntimeWarning, match="requires a training series"):
            result = group_evaluate(ts_data, "truth", "pred", "region", ms)
        # mase is skipped (not present), rmse/mae still computed, no crash.
        assert "mase" not in set(result["metric"])
        assert {"rmse", "mae"}.issubset(set(result["metric"]))

    def test_missing_train_col_raises(self, ts_data):
        with pytest.raises(ValueError, match="train_col 'nonexistent'"):
            group_evaluate(ts_data, "truth", "pred", "region", [rmse], train_col="nonexistent")

    def test_train_col_with_plain_metrics_no_error(self, ts_data):
        # Threading train into a plain (non-scale-free) set must not raise.
        result = group_evaluate(ts_data, "truth", "pred", "region", [rmse, mae], train_col="train")
        assert {"rmse", "mae"} == set(result["metric"])


# ============================================================================
# slice_by_time Tests
# ============================================================================


class TestSliceByTime:
    """Tests for slice_by_time()."""

    def test_month_slicing(self):
        data = pd.DataFrame(
            {
                "date": pd.date_range("2023-01-01", periods=90, freq="D"),
                "y": range(90),
            }
        )
        slices = slice_by_time(data, "date", period="month")
        assert len(slices) >= 3
        labels = [s[0] for s in slices]
        assert "2023-01" in labels
        assert "2023-02" in labels
        assert "2023-03" in labels

    def test_day_slicing(self):
        data = pd.DataFrame(
            {
                "date": pd.date_range("2023-01-01", periods=5, freq="D"),
                "y": range(5),
            }
        )
        slices = slice_by_time(data, "date", period="day")
        assert len(slices) == 5
        assert slices[0][0] == "2023-01-01"

    def test_week_slicing(self):
        data = pd.DataFrame(
            {
                "date": pd.date_range("2023-01-01", periods=21, freq="D"),
                "y": range(21),
            }
        )
        slices = slice_by_time(data, "date", period="week")
        assert len(slices) >= 3

    def test_quarter_slicing(self):
        data = pd.DataFrame(
            {
                "date": pd.date_range("2023-01-01", periods=365, freq="D"),
                "y": range(365),
            }
        )
        slices = slice_by_time(data, "date", period="quarter")
        assert len(slices) == 4
        labels = [s[0] for s in slices]
        assert "2023-Q1" in labels
        assert "2023-Q4" in labels

    def test_year_slicing(self):
        data = pd.DataFrame(
            {
                "date": pd.date_range("2021-01-01", periods=730, freq="D"),
                "y": range(730),
            }
        )
        slices = slice_by_time(data, "date", period="year")
        assert len(slices) == 2
        labels = [s[0] for s in slices]
        assert "2021" in labels
        assert "2022" in labels

    def test_invalid_period(self):
        data = pd.DataFrame(
            {
                "date": pd.date_range("2023-01-01", periods=5, freq="D"),
                "y": range(5),
            }
        )
        with pytest.raises(ValueError, match="period must be one of"):
            slice_by_time(data, "date", period="decade")

    def test_missing_date_col(self):
        data = pd.DataFrame({"y": range(5)})
        with pytest.raises(ValueError, match="date_col 'date'"):
            slice_by_time(data, "date", period="month")

    def test_slices_contain_all_rows(self):
        data = pd.DataFrame(
            {
                "date": pd.date_range("2023-01-01", periods=90, freq="D"),
                "y": range(90),
            }
        )
        slices = slice_by_time(data, "date", period="month")
        total = sum(len(s[1]) for s in slices)
        assert total == 90

    def test_no_extra_columns_added(self):
        data = pd.DataFrame(
            {
                "date": pd.date_range("2023-01-01", periods=10, freq="D"),
                "y": range(10),
            }
        )
        slices = slice_by_time(data, "date", period="day")
        for _, df in slices:
            assert set(df.columns) == {"date", "y"}

    def test_chronological_order(self):
        data = pd.DataFrame(
            {
                "date": pd.date_range("2023-01-01", periods=90, freq="D"),
                "y": range(90),
            }
        )
        slices = slice_by_time(data, "date", period="month")
        labels = [s[0] for s in slices]
        assert labels == sorted(labels)

    def test_integration_with_group_evaluate(self):
        data = pd.DataFrame(
            {
                "date": pd.date_range("2023-01-01", periods=90, freq="D"),
                "truth": np.random.randn(90) + 10,
                "pred": np.random.randn(90) + 10,
            }
        )
        slices = slice_by_time(data, "date", period="month")
        # Can use slices with group_evaluate by adding a group column
        all_results = []
        for label, slice_df in slices:
            slice_df = slice_df.copy()
            slice_df["period"] = label
            result = group_evaluate(slice_df, "truth", "pred", "period", [rmse])
            all_results.append(result)
        combined = pd.concat(all_results, ignore_index=True)
        assert len(combined) >= 3


# ============================================================================
# slice_by_numeric Tests
# ============================================================================


class TestSliceByNumeric:
    """Tests for slice_by_numeric()."""

    def test_quantile_binning(self):
        data = pd.DataFrame(
            {
                "x": np.arange(100),
                "y": np.random.randn(100),
            }
        )
        slices = slice_by_numeric(data, "x", n_bins=4, method="quantile")
        assert len(slices) == 4
        # Approximately equal counts
        counts = [len(s[1]) for s in slices]
        assert all(c >= 20 for c in counts)

    def test_equal_width_binning(self):
        data = pd.DataFrame(
            {
                "x": np.arange(100),
                "y": np.random.randn(100),
            }
        )
        slices = slice_by_numeric(data, "x", n_bins=5, method="equal_width")
        assert len(slices) == 5

    def test_custom_breaks(self):
        data = pd.DataFrame(
            {
                "x": np.arange(100),
                "y": np.random.randn(100),
            }
        )
        slices = slice_by_numeric(data, "x", method="custom", breaks=[0, 25, 50, 75, 100])
        assert len(slices) >= 3  # Some boundary effects possible

    def test_custom_breaks_required(self):
        data = pd.DataFrame({"x": range(10)})
        with pytest.raises(ValueError, match="breaks parameter is required"):
            slice_by_numeric(data, "x", method="custom")

    def test_custom_breaks_min_length(self):
        data = pd.DataFrame({"x": range(10)})
        with pytest.raises(ValueError, match="breaks must have at least 2"):
            slice_by_numeric(data, "x", method="custom", breaks=[5])

    def test_invalid_method(self):
        data = pd.DataFrame({"x": range(10)})
        with pytest.raises(ValueError, match="method must be one of"):
            slice_by_numeric(data, "x", method="invalid")

    def test_missing_col(self):
        data = pd.DataFrame({"y": range(10)})
        with pytest.raises(ValueError, match="col 'x'"):
            slice_by_numeric(data, "x")

    def test_no_extra_columns(self):
        data = pd.DataFrame({"x": range(20), "y": range(20)})
        slices = slice_by_numeric(data, "x", n_bins=4)
        for _, df in slices:
            assert set(df.columns) == {"x", "y"}

    def test_all_rows_preserved(self):
        data = pd.DataFrame({"x": np.arange(100), "y": range(100)})
        slices = slice_by_numeric(data, "x", n_bins=5, method="quantile")
        total = sum(len(s[1]) for s in slices)
        assert total == 100

    def test_single_value_column(self):
        """All same values -- should produce 1 bin (or handle gracefully)."""
        data = pd.DataFrame({"x": [5.0] * 20, "y": range(20)})
        slices = slice_by_numeric(data, "x", n_bins=3, method="quantile")
        # Should get at least 1 slice without error
        assert len(slices) >= 1


# ============================================================================
# AssertionSet Tests
# ============================================================================


class TestAssertionSet:
    """Tests for AssertionSet class."""

    def _make_eval_results(self):
        """Helper to create mock evaluation results."""
        return pd.DataFrame(
            {
                "group": ["A", "A", "B", "B"],
                "metric": ["rmse", "r_squared", "rmse", "r_squared"],
                "value": [0.5, 0.95, 1.5, 0.80],
                "n_obs": [100, 100, 50, 50],
            }
        )

    def test_add_assertion(self):
        aset = AssertionSet()
        result = aset.add_assertion("A", "rmse", 1.0, direction="lte")
        assert result is aset  # method chaining
        assert len(aset) == 1

    def test_chain_assertions(self):
        aset = AssertionSet()
        aset.add_assertion("A", "rmse", 1.0, "lte").add_assertion("B", "rmse", 2.0, "lte")
        assert len(aset) == 2

    def test_invalid_direction(self):
        aset = AssertionSet()
        with pytest.raises(ValueError, match="direction must be one of"):
            aset.add_assertion("A", "rmse", 1.0, direction="invalid")

    def test_check_passing(self):
        eval_results = self._make_eval_results()
        aset = AssertionSet()
        aset.add_assertion("A", "rmse", 1.0, "lte")  # 0.5 <= 1.0 -> pass
        aset.add_assertion("A", "r_squared", 0.9, "gte")  # 0.95 >= 0.9 -> pass

        results = aset.check(eval_results)
        assert len(results) == 2
        assert all(r["passed"] for r in results)

    def test_check_failing(self):
        eval_results = self._make_eval_results()
        aset = AssertionSet()
        aset.add_assertion("B", "rmse", 1.0, "lte")  # 1.5 <= 1.0 -> fail
        aset.add_assertion("B", "r_squared", 0.9, "gte")  # 0.80 >= 0.9 -> fail

        results = aset.check(eval_results)
        assert len(results) == 2
        assert not any(r["passed"] for r in results)

    def test_check_mixed(self):
        eval_results = self._make_eval_results()
        aset = AssertionSet()
        aset.add_assertion("A", "rmse", 1.0, "lte")  # pass
        aset.add_assertion("B", "rmse", 1.0, "lte")  # fail

        results = aset.check(eval_results)
        assert results[0]["passed"] is True
        assert results[1]["passed"] is False

    def test_check_missing_group(self):
        eval_results = self._make_eval_results()
        aset = AssertionSet()
        aset.add_assertion("C", "rmse", 1.0, "lte")  # group C doesn't exist

        results = aset.check(eval_results)
        assert len(results) == 1
        assert results[0]["passed"] is False
        assert np.isnan(results[0]["actual"])

    def test_check_missing_metric(self):
        eval_results = self._make_eval_results()
        aset = AssertionSet()
        aset.add_assertion("A", "mae", 1.0, "lte")  # metric mae not in results

        results = aset.check(eval_results)
        assert results[0]["passed"] is False
        assert np.isnan(results[0]["actual"])

    def test_check_empty_results(self):
        eval_results = pd.DataFrame(columns=["group", "metric", "value", "n_obs"])
        aset = AssertionSet()
        aset.add_assertion("A", "rmse", 1.0, "lte")

        results = aset.check(eval_results)
        assert len(results) == 1
        assert results[0]["passed"] is False

    def test_direction_gt(self):
        eval_results = self._make_eval_results()
        aset = AssertionSet()
        aset.add_assertion("A", "r_squared", 0.94, "gt")  # 0.95 > 0.94 -> pass
        aset.add_assertion("A", "r_squared", 0.95, "gt")  # 0.95 > 0.95 -> fail

        results = aset.check(eval_results)
        assert results[0]["passed"] is True
        assert results[1]["passed"] is False

    def test_direction_lt(self):
        eval_results = self._make_eval_results()
        aset = AssertionSet()
        aset.add_assertion("A", "rmse", 0.6, "lt")  # 0.5 < 0.6 -> pass
        aset.add_assertion("A", "rmse", 0.5, "lt")  # 0.5 < 0.5 -> fail

        results = aset.check(eval_results)
        assert results[0]["passed"] is True
        assert results[1]["passed"] is False

    def test_direction_eq(self):
        eval_results = self._make_eval_results()
        aset = AssertionSet()
        aset.add_assertion("A", "rmse", 0.5, "eq")  # 0.5 == 0.5 -> pass
        aset.add_assertion("A", "rmse", 0.6, "eq")  # 0.5 == 0.6 -> fail

        results = aset.check(eval_results)
        assert results[0]["passed"] is True
        assert results[1]["passed"] is False

    def test_summary(self):
        eval_results = self._make_eval_results()
        aset = AssertionSet()
        aset.add_assertion("A", "rmse", 1.0, "lte")
        aset.add_assertion("B", "rmse", 1.0, "lte")

        summary = aset.summary(eval_results)
        assert isinstance(summary, pd.DataFrame)
        assert list(summary.columns) == [
            "group",
            "metric",
            "threshold",
            "direction",
            "actual",
            "passed",
        ]
        assert len(summary) == 2
        assert summary.iloc[0]["passed"] == True
        assert summary.iloc[1]["passed"] == False

    def test_summary_empty_assertions(self):
        eval_results = self._make_eval_results()
        aset = AssertionSet()
        summary = aset.summary(eval_results)
        assert isinstance(summary, pd.DataFrame)
        assert len(summary) == 0

    def test_repr(self):
        aset = AssertionSet()
        assert "n_assertions=0" in repr(aset)
        aset.add_assertion("A", "rmse", 1.0, "lte")
        assert "n_assertions=1" in repr(aset)


# ============================================================================
# Integration Tests
# ============================================================================


class TestIntegration:
    """End-to-end integration tests."""

    def test_group_evaluate_with_slice_by_time(self):
        np.random.seed(42)
        data = pd.DataFrame(
            {
                "date": pd.date_range("2023-01-01", periods=90, freq="D"),
                "truth": np.random.randn(90) + 50,
                "pred": np.random.randn(90) + 50,
            }
        )
        slices = slice_by_time(data, "date", period="month")

        all_results = []
        for label, slice_df in slices:
            temp = slice_df.copy()
            temp["month"] = label
            result = group_evaluate(temp, "truth", "pred", "month", [rmse, mae])
            all_results.append(result)

        combined = pd.concat(all_results, ignore_index=True)
        assert len(combined) >= 6  # at least 3 months x 2 metrics

    def test_group_evaluate_with_slice_by_numeric(self):
        np.random.seed(42)
        data = pd.DataFrame(
            {
                "x": np.linspace(0, 100, 100),
                "truth": np.random.randn(100) + 50,
                "pred": np.random.randn(100) + 50,
            }
        )
        slices = slice_by_numeric(data, "x", n_bins=4, method="quantile")

        all_results = []
        for label, slice_df in slices:
            temp = slice_df.copy()
            temp["bin"] = label
            result = group_evaluate(temp, "truth", "pred", "bin", [rmse])
            all_results.append(result)

        combined = pd.concat(all_results, ignore_index=True)
        assert len(combined) == 4

    def test_full_pipeline_with_assertions(self):
        np.random.seed(42)
        n = 200
        # Make predictions close to truth so RMSE is small
        truth = np.random.randn(n) * 2 + 10
        data = pd.DataFrame(
            {
                "truth": truth,
                "pred": truth + np.random.randn(n) * 0.1,  # small noise
                "region": np.random.choice(["East", "West"], n),
            }
        )

        # Evaluate
        eval_results = group_evaluate(data, "truth", "pred", "region", [rmse, mae])
        assert len(eval_results) == 4  # 2 regions x 2 metrics

        # Assert
        aset = AssertionSet()
        aset.add_assertion("East", "rmse", 1.0, "lte")
        aset.add_assertion("West", "rmse", 1.0, "lte")
        aset.add_assertion("East", "mae", 1.0, "lte")

        summary = aset.summary(eval_results)
        assert len(summary) == 3
        # With noise std=0.1, RMSE should be well under 1.0
        assert summary["passed"].all()


# ============================================================================
# Edge Case Tests
# ============================================================================


class TestEdgeCases:
    """Edge case tests."""

    def test_single_observation_groups(self):
        data = pd.DataFrame(
            {
                "truth": [1.0, 2.0, 3.0],
                "pred": [1.1, 2.1, 3.1],
                "group": ["A", "B", "C"],
            }
        )
        result = group_evaluate(data, "truth", "pred", "group", [rmse, mae])
        assert len(result) == 6  # 3 groups x 2 metrics
        assert (result["n_obs"] == 1).all()

    def test_nan_in_group_column(self):
        data = pd.DataFrame(
            {
                "truth": [1.0, 2.0, 3.0, 4.0],
                "pred": [1.1, 2.1, 3.1, 4.1],
                "group": ["A", "A", np.nan, "B"],
            }
        )
        # pandas groupby drops NaN by default
        result = group_evaluate(data, "truth", "pred", "group", [rmse])
        assert set(result["group"]) == {"A", "B"}

    def test_nan_in_truth_and_pred(self):
        data = pd.DataFrame(
            {
                "truth": [1.0, np.nan, 3.0, 4.0],
                "pred": [1.1, 2.1, np.nan, 4.1],
                "group": ["A", "A", "A", "A"],
            }
        )
        result = group_evaluate(data, "truth", "pred", "group", [rmse])
        # n_obs is the group size (includes NaN rows), but metric handles NaN internally
        assert result.iloc[0]["n_obs"] == 4
        # The metric should still compute a value (2 valid pairs: rows 0 and 3)
        assert not np.isnan(result.iloc[0]["value"])

    def test_empty_dataframe(self):
        data = pd.DataFrame({"truth": [], "pred": [], "group": []})
        result = group_evaluate(data, "truth", "pred", "group", [rmse])
        assert len(result) == 0

    def test_large_number_of_groups(self):
        n = 1000
        data = pd.DataFrame(
            {
                "truth": np.random.randn(n),
                "pred": np.random.randn(n),
                "group": [f"g_{i}" for i in range(n)],
            }
        )
        result = group_evaluate(data, "truth", "pred", "group", [rmse])
        assert len(result) == n

    def test_slice_by_time_string_dates(self):
        """date_col can contain string dates (will be parsed)."""
        data = pd.DataFrame(
            {
                "date": ["2023-01-15", "2023-02-15", "2023-03-15"],
                "y": [1, 2, 3],
            }
        )
        slices = slice_by_time(data, "date", period="month")
        assert len(slices) == 3

    def test_assertion_nan_actual_fails(self):
        """Assertion should fail when actual value is NaN."""
        eval_results = pd.DataFrame(
            {
                "group": ["A"],
                "metric": ["rmse"],
                "value": [np.nan],
                "n_obs": [10],
            }
        )
        aset = AssertionSet()
        aset.add_assertion("A", "rmse", 1.0, "lte")
        results = aset.check(eval_results)
        assert results[0]["passed"] is False
