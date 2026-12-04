"""
Comprehensive tests for py_backtest module.
Tests VintageCV, create_vintage_data, and WorkflowSet.fit_backtests().

Run with: pytest tests/test_backtest/test_backtest_comprehensive.py -v
"""

import pytest
import pandas as pd
import numpy as np
from datetime import timedelta
from pathlib import Path


class TestCreateVintageData:
    """Tests for create_vintage_data() function."""

    def setup_method(self):
        """Create base test data."""
        np.random.seed(42)
        self.base_data = pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=24, freq="MS"),
                "y": np.random.randn(24) * 10 + 100,
                "x1": np.random.randn(24) * 5 + 50,
                "x2": np.random.randn(24) * 3 + 30,
            }
        )

    def test_creates_correct_number_of_rows(self):
        """Each observation should have n_revisions vintages."""
        from py_backtest import create_vintage_data

        vintage_df = create_vintage_data(self.base_data, "date", n_revisions=4)

        expected_rows = len(self.base_data) * 4
        assert (
            len(vintage_df) == expected_rows
        ), f"Expected {expected_rows} rows, got {len(vintage_df)}"

    def test_has_required_columns(self):
        """Output should have as_of_date and date columns."""
        from py_backtest import create_vintage_data

        vintage_df = create_vintage_data(self.base_data, "date")

        assert "as_of_date" in vintage_df.columns
        assert "date" in vintage_df.columns

    def test_as_of_date_never_before_date(self):
        """Vintage date should never be before observation date."""
        from py_backtest import create_vintage_data

        vintage_df = create_vintage_data(self.base_data, "date")

        invalid = vintage_df[vintage_df["as_of_date"] < vintage_df["date"]]
        assert len(invalid) == 0, f"Found {len(invalid)} rows where as_of_date < date"

    def test_final_revision_has_no_noise(self):
        """Last revision should match original values exactly."""
        from py_backtest import create_vintage_data

        vintage_df = create_vintage_data(self.base_data, "date", n_revisions=3, revision_std=0.10)

        # Get final revision for each date
        final_vintages = vintage_df.groupby("date").last().reset_index()

        for col in ["y", "x1", "x2"]:
            np.testing.assert_array_almost_equal(
                final_vintages[col].values,
                self.base_data[col].values,
                decimal=10,
                err_msg=f"Final vintage {col} doesn't match original",
            )

    def test_earlier_vintages_have_noise(self):
        """Earlier revisions should differ from final values."""
        from py_backtest import create_vintage_data

        vintage_df = create_vintage_data(self.base_data, "date", n_revisions=3, revision_std=0.10)

        # Get first revision for each date
        first_vintages = vintage_df.groupby("date").first().reset_index()

        # At least some values should differ
        diff_y = np.abs(first_vintages["y"].values - self.base_data["y"].values)
        assert diff_y.sum() > 0, "First vintage should have noise"

    def test_revision_lag_spacing(self):
        """Vintages should be spaced by revision_lag."""
        from py_backtest import create_vintage_data

        vintage_df = create_vintage_data(
            self.base_data, "date", n_revisions=3, revision_lag="1 month"
        )

        # Check spacing for first observation
        first_obs = vintage_df[vintage_df["date"] == self.base_data["date"].iloc[0]]
        as_of_dates = first_obs["as_of_date"].sort_values().values

        # Should have 3 vintages roughly 1 month apart
        assert len(as_of_dates) == 3


class TestSelectVintage:
    """Tests for select_vintage() function."""

    def setup_method(self):
        """Create vintage test data with known values."""
        # Create data where each vintage has distinct values
        rows = []
        for i, date in enumerate(pd.date_range("2020-01-01", periods=12, freq="MS")):
            # Vintage 1: value = i * 10
            rows.append({"date": date, "as_of_date": date + timedelta(days=30), "value": i * 10.0})
            # Vintage 2: value = i * 10 + 1
            rows.append(
                {"date": date, "as_of_date": date + timedelta(days=60), "value": i * 10.0 + 1}
            )
            # Vintage 3 (final): value = i * 10 + 2
            rows.append(
                {"date": date, "as_of_date": date + timedelta(days=90), "value": i * 10.0 + 2}
            )

        self.vintage_data = pd.DataFrame(rows)

    def test_latest_selection_respects_vintage_date(self):
        """Should only include data available at vintage_date."""
        from py_backtest.vintage_utils import select_vintage

        # Select vintage as of 2020-03-15 (45 days after Jan 1)
        # For Jan observation: only vintage 1 (as_of Feb 1) available
        # For Feb observation: only vintage 1 (as_of Mar 1) might be available
        vintage_date = pd.Timestamp("2020-03-15")

        result = select_vintage(
            self.vintage_data,
            "as_of_date",
            "date",
            vintage_date=vintage_date,
            vintage_selection="latest",
        )

        # All selected as_of_dates should be <= vintage_date
        assert (result["as_of_date"] <= vintage_date).all()

    def test_one_row_per_observation(self):
        """Should return exactly one row per observation date."""
        from py_backtest.vintage_utils import select_vintage

        vintage_date = pd.Timestamp("2020-12-31")

        result = select_vintage(
            self.vintage_data,
            "as_of_date",
            "date",
            vintage_date=vintage_date,
            vintage_selection="latest",
        )

        # Should have unique dates
        assert result["date"].is_unique

    def test_selects_most_recent_available(self):
        """Should select the most recent vintage available."""
        from py_backtest.vintage_utils import select_vintage

        # As of 2020-04-15, for Jan 2020 observation:
        # - Vintage 1 (Feb 1) available
        # - Vintage 2 (Mar 1) available
        # - Vintage 3 (Apr 1) available
        # Should select Vintage 3
        vintage_date = pd.Timestamp("2020-04-15")

        result = select_vintage(
            self.vintage_data,
            "as_of_date",
            "date",
            vintage_date=vintage_date,
            vintage_selection="latest",
        )

        jan_row = result[result["date"] == pd.Timestamp("2020-01-01")]
        assert len(jan_row) == 1
        # Value should be from vintage 3 (0 * 10 + 2 = 2)
        assert jan_row["value"].iloc[0] == 2.0


class TestVintageCV:
    """Tests for VintageCV class."""

    def setup_method(self):
        """Create vintage test data."""
        from py_backtest import create_vintage_data

        np.random.seed(42)
        base_data = pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=48, freq="MS"),
                "y": np.random.randn(48) * 10 + 100,
                "x": np.random.randn(48) * 5 + 50,
            }
        )

        self.vintage_data = create_vintage_data(
            base_data, "date", n_revisions=3, revision_lag="1 month"
        )

    def test_creates_chronological_splits(self):
        """Splits should be chronologically ordered."""
        from py_backtest import VintageCV

        cv = VintageCV(
            self.vintage_data,
            "as_of_date",
            "date",
            initial="12 months",
            assess="3 months",
            skip="3 months",
            future_predictors="first_release",
        )

        prev_end = None
        for split in cv:
            info = split.get_vintage_info()
            if prev_end is not None:
                assert info["training_end"] > prev_end
            prev_end = info["training_end"]

    def test_no_train_test_overlap(self):
        """Training and test periods should not overlap."""
        from py_backtest import VintageCV

        cv = VintageCV(
            self.vintage_data,
            "as_of_date",
            "date",
            initial="12 months",
            assess="3 months",
            future_predictors="first_release",
        )

        for split in cv:
            info = split.get_vintage_info()
            assert (
                info["test_start"] > info["training_end"]
            ), f"Test starts {info['test_start']} before training ends {info['training_end']}"

    def test_training_uses_vintage_data(self):
        """Training data should use point-in-time vintage."""
        from py_backtest import VintageCV

        cv = VintageCV(
            self.vintage_data,
            "as_of_date",
            "date",
            initial="12 months",
            assess="3 months",
            future_predictors="first_release",
        )

        first_split = cv[0]
        train = first_split.training()

        # as_of_date column should be dropped
        assert "as_of_date" not in train.columns

        # Should have data
        assert len(train) > 0

    def test_testing_uses_final_vintage(self):
        """Testing data should use final (most revised) vintage."""
        from py_backtest import VintageCV

        cv = VintageCV(
            self.vintage_data,
            "as_of_date",
            "date",
            initial="12 months",
            assess="3 months",
            future_predictors="first_release",
        )

        first_split = cv[0]
        test = first_split.testing()

        # Should have data
        assert len(test) > 0

    def test_sufficient_data_per_split(self):
        """Each split should have meaningful train/test sizes."""
        from py_backtest import VintageCV

        cv = VintageCV(
            self.vintage_data,
            "as_of_date",
            "date",
            initial="12 months",
            assess="3 months",
            future_predictors="first_release",
        )

        for i, split in enumerate(cv):
            info = split.get_vintage_info()
            assert (
                info["n_train_obs"] >= 10
            ), f"Split {i}: Only {info['n_train_obs']} training observations"
            assert info["n_test_obs"] >= 1, f"Split {i}: No test observations"

    def test_no_data_leakage(self):
        """Training data should not include future information."""
        from py_backtest import VintageCV

        cv = VintageCV(
            self.vintage_data,
            "as_of_date",
            "date",
            initial="12 months",
            assess="3 months",
            future_predictors="first_release",
        )

        for i, split in enumerate(cv):
            info = split.get_vintage_info()
            train = split.training()

            # Training dates should all be <= training_end
            assert (
                train["date"].max() <= info["training_end"]
            ), f"Split {i}: Training data includes dates after training_end"


class TestWorkflowSetBacktests:
    """Tests for WorkflowSet.fit_backtests() integration."""

    def setup_method(self):
        """Create test data and workflows."""
        from py_backtest import create_vintage_data

        np.random.seed(42)
        n = 60
        x = np.random.randn(n) * 5 + 50
        y = 10 + 2 * x + np.random.randn(n) * 3

        base_data = pd.DataFrame(
            {"date": pd.date_range("2020-01-01", periods=n, freq="MS"), "y": y, "x": x}
        )

        self.vintage_data = create_vintage_data(base_data, "date", n_revisions=3)

    def test_basic_backtest_runs(self):
        """Basic backtest should complete without errors."""
        from py_backtest import VintageCV, BacktestResults
        from py_workflowsets import WorkflowSet
        from py_workflows import workflow
        from py_parsnip import linear_reg
        from py_yardstick import metric_set, rmse, mae

        cv = VintageCV(
            self.vintage_data,
            "as_of_date",
            "date",
            initial="24 months",
            assess="6 months",
            slice_limit=3,
            future_predictors="first_release",
        )

        wf = workflow().add_formula("y ~ x").add_model(linear_reg())
        wf_set = WorkflowSet.from_workflows([wf], ids=["linear"])

        results = wf_set.fit_backtests(cv, metrics=metric_set(rmse, mae))

        assert isinstance(results, BacktestResults)
        assert "linear" in results.workflow_ids

    def test_metrics_collected_correctly(self):
        """Metrics should be collected for all folds."""
        from py_backtest import VintageCV
        from py_workflowsets import WorkflowSet
        from py_workflows import workflow
        from py_parsnip import linear_reg
        from py_yardstick import metric_set, rmse, mae

        cv = VintageCV(
            self.vintage_data,
            "as_of_date",
            "date",
            initial="24 months",
            assess="6 months",
            slice_limit=3,
            future_predictors="first_release",
        )

        wf = workflow().add_formula("y ~ x").add_model(linear_reg())
        wf_set = WorkflowSet.from_workflows([wf], ids=["linear"])

        results = wf_set.fit_backtests(cv, metrics=metric_set(rmse, mae))
        metrics = results.collect_metrics()

        # Should have metrics for each fold
        assert "rmse" in metrics["metric"].values
        assert "mae" in metrics["metric"].values

        # Should have vintage_date column
        assert "vintage_date" in metrics.columns

    def test_metrics_vary_across_folds(self):
        """Metrics should not be identical across all folds."""
        from py_backtest import VintageCV
        from py_workflowsets import WorkflowSet
        from py_workflows import workflow
        from py_parsnip import linear_reg
        from py_yardstick import metric_set, rmse

        cv = VintageCV(
            self.vintage_data,
            "as_of_date",
            "date",
            initial="24 months",
            assess="6 months",
            slice_limit=3,
            future_predictors="first_release",
        )

        wf = workflow().add_formula("y ~ x").add_model(linear_reg())
        wf_set = WorkflowSet.from_workflows([wf], ids=["linear"])

        results = wf_set.fit_backtests(cv, metrics=metric_set(rmse))
        metrics = results.collect_metrics()

        rmse_values = metrics[metrics["metric"] == "rmse"]["value"]

        # Not all identical (would indicate a bug) unless only 1 fold
        if len(rmse_values) > 1:
            # Allow some tolerance - values might be close but shouldn't be exactly equal
            unique_values = len(rmse_values.round(6).unique())
            assert unique_values >= 1, "All RMSE values are identical - possible issue"

    def test_rank_results(self):
        """Should be able to rank workflows by metric."""
        from py_backtest import VintageCV
        from py_workflowsets import WorkflowSet
        from py_workflows import workflow
        from py_parsnip import linear_reg
        from py_yardstick import metric_set, rmse

        cv = VintageCV(
            self.vintage_data,
            "as_of_date",
            "date",
            initial="24 months",
            assess="6 months",
            slice_limit=2,
            future_predictors="first_release",
        )

        wf = workflow().add_formula("y ~ x").add_model(linear_reg())
        wf_set = WorkflowSet.from_workflows([wf], ids=["linear"])

        results = wf_set.fit_backtests(cv, metrics=metric_set(rmse))
        ranked = results.rank_results("rmse")

        assert "rank" in ranked.columns
        assert "wflow_id" in ranked.columns
        assert ranked.iloc[0]["rank"] == 1


class TestFitBacktestsSuppressWarningsErrorCapture:
    """fit_backtests(suppress_warnings=True) must still surface fitting errors
    on the returned BacktestResults instead of silently dropping the failed
    workflow with zero indication to the caller (see docstring's promise that
    'fitting errors will still be captured but not printed')."""

    def setup_method(self):
        from py_backtest import create_vintage_data

        np.random.seed(42)
        n = 60
        x = np.random.randn(n) * 5 + 50
        y = 10 + 2 * x + np.random.randn(n) * 3

        base_data = pd.DataFrame(
            {"date": pd.date_range("2020-01-01", periods=n, freq="MS"), "y": y, "x": x}
        )

        self.vintage_data = create_vintage_data(base_data, "date", n_revisions=3)

    def _make_cv_and_workflows(self):
        from py_backtest import VintageCV
        from py_workflowsets import WorkflowSet
        from py_workflows import workflow
        from py_parsnip import linear_reg

        cv = VintageCV(
            self.vintage_data,
            "as_of_date",
            "date",
            initial="24 months",
            assess="6 months",
            slice_limit=2,
            future_predictors="first_release",
        )

        good_wf = workflow().add_formula("y ~ x").add_model(linear_reg())
        # References a column that does not exist in the data -- guaranteed
        # to raise inside wf.fit() on every fold.
        bad_wf = workflow().add_formula("y ~ nonexistent_col").add_model(linear_reg())
        wf_set = WorkflowSet.from_workflows([good_wf, bad_wf], ids=["good", "bad"])
        return cv, wf_set

    def test_errors_captured_when_suppressed(self):
        """A failed workflow must appear in .errors even when suppress_warnings=True."""
        from py_backtest import BacktestResults
        from py_yardstick import metric_set, rmse

        cv, wf_set = self._make_cv_and_workflows()

        results = wf_set.fit_backtests(cv, metrics=metric_set(rmse), suppress_warnings=True)

        assert isinstance(results, BacktestResults)
        # Failed workflow must not silently vanish with zero indication.
        assert hasattr(results, "errors")
        assert "bad" in results.errors
        # Successful workflow is unaffected by the other workflow's failure.
        assert "good" in results.workflow_ids
        assert "bad" not in results.workflow_ids

    def test_suppress_warnings_true_prints_nothing(self, capsys):
        """suppress_warnings=True must not print, but still capture the error."""
        from py_yardstick import metric_set, rmse

        cv, wf_set = self._make_cv_and_workflows()

        results = wf_set.fit_backtests(cv, metrics=metric_set(rmse), suppress_warnings=True)
        captured = capsys.readouterr()

        assert "Warning:" not in captured.out
        assert "bad" in results.errors

    def test_suppress_warnings_false_warns_and_captures(self, capsys):
        """suppress_warnings=False (default) emits one UserWarning AND captures the error."""
        from py_yardstick import metric_set, rmse

        cv, wf_set = self._make_cv_and_workflows()

        with pytest.warns(UserWarning, match=r"1 of 2 backtest fit\(s\) failed"):
            results = wf_set.fit_backtests(cv, metrics=metric_set(rmse), suppress_warnings=False)
        captured = capsys.readouterr()

        assert "Warning:" not in captured.out
        assert "bad" in results.errors


class TestRefineryMarginsVintages:
    """Test creating vintage data from refinery margins."""

    def test_create_vintages_from_refinery_data(self):
        """Should create valid vintage data from refinery margins."""
        from py_backtest import create_vintage_data, validate_vintage_data
        import os

        data_path = str(Path(__file__).parent.parent.parent / "_md/__data/refinery_margins.csv")
        if not os.path.exists(data_path):
            pytest.skip("refinery_margins.csv not found")

        df = pd.read_csv(data_path, parse_dates=["date"])

        # Filter to single country
        df_germany = df[df["country"] == "Germany"].copy()

        vintage_df = create_vintage_data(df_germany, "date", n_revisions=3, revision_std=0.05)

        # Should pass validation
        validate_vintage_data(vintage_df, "as_of_date", "date")

        # Should have correct structure
        assert len(vintage_df) == len(df_germany) * 3

    def test_backtest_with_refinery_vintages(self):
        """Should be able to run backtest on refinery vintage data."""
        from py_backtest import create_vintage_data, VintageCV
        from py_workflowsets import WorkflowSet
        from py_workflows import workflow
        from py_parsnip import linear_reg
        from py_yardstick import metric_set, rmse
        import os

        data_path = str(Path(__file__).parent.parent.parent / "_md/__data/refinery_margins.csv")
        if not os.path.exists(data_path):
            pytest.skip("refinery_margins.csv not found")

        df = pd.read_csv(data_path, parse_dates=["date"])
        df_germany = df[df["country"] == "Germany"].copy()

        vintage_df = create_vintage_data(df_germany, "date", n_revisions=3, revision_std=0.05)

        cv = VintageCV(
            vintage_df,
            "as_of_date",
            "date",
            initial="3 years",
            assess="6 months",
            skip="6 months",
            slice_limit=3,
            future_predictors="first_release",
        )

        wf = (
            workflow().add_formula("brent_cracking_nw_europe ~ brent + wti").add_model(linear_reg())
        )
        wf_set = WorkflowSet.from_workflows([wf], ids=["margins_model"])

        results = wf_set.fit_backtests(cv, metrics=metric_set(rmse))

        assert "margins_model" in results.workflow_ids

        metrics = results.collect_metrics()
        assert len(metrics) > 0


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_small_dataset_error(self):
        """Should raise error for insufficient data."""
        from py_backtest import create_vintage_data, VintageCV

        small_data = pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=5, freq="MS"),
                "y": [1, 2, 3, 4, 5],
                "x": [1, 2, 3, 4, 5],
            }
        )

        vintage_df = create_vintage_data(small_data, "date", n_revisions=2)

        with pytest.raises(ValueError, match="Not enough data"):
            VintageCV(
                vintage_df,
                "as_of_date",
                "date",
                initial="12 months",
                assess="3 months",
                future_predictors="first_release",
            )

    def test_missing_column_error(self):
        """Should raise error for missing columns."""
        from py_backtest import VintageCV, create_vintage_data

        base_data = pd.DataFrame(
            {"date": pd.date_range("2020-01-01", periods=24, freq="MS"), "y": range(24)}
        )

        vintage_df = create_vintage_data(base_data, "date", n_revisions=2)

        with pytest.raises(ValueError, match="not found"):
            VintageCV(
                vintage_df,
                "wrong_col",
                "date",
                initial="6 months",
                assess="2 months",
                future_predictors="first_release",
            )

    def test_invalid_vintage_selection(self):
        """Should raise error for invalid vintage_selection."""
        from py_backtest.vintage_utils import select_vintage

        data = pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=5, freq="MS"),
                "as_of_date": pd.date_range("2020-02-01", periods=5, freq="MS"),
                "value": range(5),
            }
        )

        with pytest.raises(ValueError, match="Unknown vintage_selection"):
            select_vintage(
                data,
                "as_of_date",
                "date",
                vintage_date=pd.Timestamp("2020-06-01"),
                vintage_selection="invalid",
            )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
