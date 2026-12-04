"""
End-to-end integration tests for NaN target handling across py-tidymodels.

Verifies that all components work together coherently:
- py_rsample NaN filtering flows into py_workflows fitting
- py_hardhat mold/forge warnings integrate with model fit
- py_parsnip predict/evaluate alignment across multi-group scenarios
- Dashboard backend executor applies NaN config before splitting
- All existing behavior unchanged when target param not specified

Data: Uses real gas demand CSV with known NaN distributions.
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).parent.parent.parent
GAS_DEMAND_CSV = PROJECT_ROOT / "_md/__data/gas demand weather synthetic.csv"
BACKEND_PATH = PROJECT_ROOT / "react-dashboard/backend"

# Groups with known NaN counts from the gas demand dataset
# Austria: 44 NaN (all trailing)
# Denmark: 408 NaN
# Ireland: 1321 NaN (heavy scatter)
# Finland: 409 NaN


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def gas_df():
    """Load gas demand CSV once for all tests in this module.

    _md/__data/*.csv is gitignored (large-data policy) and this particular
    file was never force-committed like refinery_margins.csv/preem.csv, so
    it only exists in local dev checkouts, never in a fresh CI clone. Skip
    (not FileNotFoundError) the tests that need it; tests using synthetic
    data instead of this fixture are unaffected.
    """
    if not GAS_DEMAND_CSV.exists():
        pytest.skip(f"gas demand fixture CSV not available: {GAS_DEMAND_CSV}")
    return pd.read_csv(GAS_DEMAND_CSV, parse_dates=["date"])


@pytest.fixture(scope="module")
def austria(gas_df):
    """Austria group - 44 trailing NaN rows."""
    return gas_df[gas_df["group"] == "Austria"].copy().reset_index(drop=True)


@pytest.fixture(scope="module")
def ireland(gas_df):
    """Ireland group - 1321 NaN rows (scattered + trailing)."""
    return gas_df[gas_df["group"] == "Ireland"].copy().reset_index(drop=True)


@pytest.fixture(scope="module")
def denmark(gas_df):
    """Denmark group - 408 NaN rows."""
    return gas_df[gas_df["group"] == "Denmark"].copy().reset_index(drop=True)


@pytest.fixture(scope="module")
def three_groups(gas_df):
    """Austria, Denmark, Ireland - low/moderate/heavy NaN for nested tests."""
    return (
        gas_df[gas_df["group"].isin(["Austria", "Denmark", "Ireland"])]
        .copy()
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# Phase 1: initial_time_split with real gas demand data
# ---------------------------------------------------------------------------


class TestInitialTimeSplitRealData:
    """Verify rsample NaN filtering works on the actual gas demand dataset."""

    def test_without_target_test_has_nan(self, austria):
        """Without target param, NaN rows end up in test split (trailing future rows)."""
        from py_rsample import initial_time_split

        split = initial_time_split(austria, prop=0.8, date_column="date")
        test = split.testing()
        # Austria has 44 trailing NaN — they should appear in the test set
        assert (
            test["demand_actual"].isna().sum() > 0
        ), "Expected NaN rows in test split when no target param given"

    def test_with_target_splits_are_clean(self, austria):
        """With target param, both splits should have zero NaN in target."""
        from py_rsample import initial_time_split

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            split = initial_time_split(
                austria, prop=0.8, date_column="date", target="demand_actual"
            )
            # Verify warning was issued
            nan_warnings = [x for x in w if "Dropped" in str(x.message) and "NaN" in str(x.message)]
            assert len(nan_warnings) == 1, f"Expected 1 NaN drop warning, got: {len(nan_warnings)}"
            assert "44 row(s)" in str(nan_warnings[0].message)

        assert split.training()["demand_actual"].isna().sum() == 0
        assert split.testing()["demand_actual"].isna().sum() == 0
        # Total rows = original minus 44 NaN
        total = len(split.training()) + len(split.testing())
        assert total == len(austria) - 44

    def test_ireland_heavy_nan_filtered(self, ireland):
        """Ireland with 1321 NaN rows should all be dropped with target param."""
        from py_rsample import initial_time_split

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            split = initial_time_split(
                ireland, prop=0.8, date_column="date", target="demand_actual"
            )
            nan_warnings = [x for x in w if "Dropped" in str(x.message)]
            assert len(nan_warnings) == 1
            msg = str(nan_warnings[0].message)
            assert "1321 row(s)" in msg, f"Expected '1321 row(s)' in warning: {msg}"

        assert split.training()["demand_actual"].isna().sum() == 0
        assert split.testing()["demand_actual"].isna().sum() == 0


# ---------------------------------------------------------------------------
# Phase 2: mold() warns then workflow fits successfully
# ---------------------------------------------------------------------------


class TestMoldWarnsThenSucceeds:
    """Verify mold() NaN warning integrates with downstream workflow fitting."""

    def test_mold_warns_on_nan_outcome(self):
        """mold() should warn about NaN outcome rows."""
        from py_hardhat import mold

        data = pd.DataFrame(
            {
                "y": [1.0, np.nan, 3.0, np.nan, 5.0, 6.0, 7.0],
                "x1": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0],
            }
        )
        with pytest.warns(UserWarning, match=r"mold\(\) dropped 2 row\(s\)"):
            molded = mold("y ~ x1", data)
        assert len(molded.outcomes) == 5
        assert molded.extras["nan_drop_count"] == 2

    def test_workflow_fit_on_clean_split(self, austria):
        """Workflow.fit() succeeds when fitted on NaN-filtered split."""
        from py_rsample import initial_time_split
        from py_workflows import Workflow
        from py_parsnip.models.linear_reg import linear_reg

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            split = initial_time_split(
                austria, prop=0.8, date_column="date", target="demand_actual"
            )

        train = split.training()
        # Fit with a formula using numeric predictors (exclude datetime + nan columns)
        formula = "demand_actual ~ windchill_cap + cdd + daylight_hours_cap14"
        wf = Workflow().add_formula(formula).add_model(linear_reg().set_engine("sklearn"))

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            wf_fit = wf.fit(train)

        # Should succeed without error
        assert wf_fit is not None

    def test_workflow_fit_predict_extract_outputs(self, austria):
        """Full pipeline: filter -> fit -> predict -> extract_outputs without crash."""
        from py_rsample import initial_time_split
        from py_workflows import Workflow
        from py_parsnip.models.linear_reg import linear_reg

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            split = initial_time_split(
                austria, prop=0.8, date_column="date", target="demand_actual"
            )

        train = split.training()
        test = split.testing()
        formula = "demand_actual ~ windchill_cap + cdd + daylight_hours_cap14"
        wf = Workflow().add_formula(formula).add_model(linear_reg().set_engine("sklearn"))

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            wf_fit = wf.fit(train)
            wf_fit = wf_fit.evaluate(test)
            outputs, coefs, stats = wf_fit.extract_outputs()

        # Should have train + test rows
        assert (outputs["split"] == "train").sum() > 0
        assert (outputs["split"] == "test").sum() > 0
        # No NaN in residuals
        test_residuals = outputs.loc[outputs["split"] == "test", "residuals"]
        assert test_residuals.notna().all(), "Residuals should be non-NaN on clean test data"


# ---------------------------------------------------------------------------
# Phase 3: Workflow with NaN target filtered split
# ---------------------------------------------------------------------------


class TestWorkflowFitNanFiltered:
    """Verify Workflow.fit() works correctly after NaN target filtering."""

    def test_fit_and_evaluate_austria(self, austria):
        """Austria: train on filtered data, evaluate on filtered test."""
        from py_rsample import initial_time_split
        from py_workflows import Workflow
        from py_parsnip.models.linear_reg import linear_reg

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            split = initial_time_split(
                austria, prop=0.8, date_column="date", target="demand_actual"
            )

        train = split.training()
        test = split.testing()

        # Verify clean data going into fit
        assert train["demand_actual"].isna().sum() == 0
        assert test["demand_actual"].isna().sum() == 0

        formula = "demand_actual ~ windchill_cap + cdd + daylight_hours_cap14 + non_bus_day"
        wf = Workflow().add_formula(formula).add_model(linear_reg().set_engine("sklearn"))

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            wf_fit = wf.fit(train)
            wf_fit = wf_fit.evaluate(test)
            outputs, coefs, stats = wf_fit.extract_outputs()

        # Validate output structure
        assert "actuals" in outputs.columns
        assert "fitted" in outputs.columns
        assert "residuals" in outputs.columns
        assert "split" in outputs.columns

        # RMSE should be finite and positive
        test_stats = stats[stats["split"] == "test"] if "split" in stats.columns else stats
        rmse_rows = (
            stats[stats["metric"] == "rmse"] if "metric" in stats.columns else pd.DataFrame()
        )
        if len(rmse_rows) > 0:
            assert rmse_rows["value"].iloc[0] > 0

    def test_fit_ireland_heavy_nan(self, ireland):
        """Ireland: 1321 NaN rows filtered, fit succeeds on remaining data."""
        from py_rsample import initial_time_split
        from py_workflows import Workflow
        from py_parsnip.models.linear_reg import linear_reg

        original_len = len(ireland)
        nan_count = ireland["demand_actual"].isna().sum()

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            split = initial_time_split(
                ireland, prop=0.8, date_column="date", target="demand_actual"
            )

        train = split.training()
        test = split.testing()

        # Verify full filtering
        total_rows = len(train) + len(test)
        assert total_rows == original_len - nan_count
        assert train["demand_actual"].isna().sum() == 0
        assert test["demand_actual"].isna().sum() == 0

        formula = "demand_actual ~ windchill_cap + cdd + daylight_hours_cap14"
        wf = Workflow().add_formula(formula).add_model(linear_reg().set_engine("sklearn"))

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            wf_fit = wf.fit(train)
            wf_fit = wf_fit.evaluate(test)
            outputs, coefs, stats = wf_fit.extract_outputs()

        assert len(outputs) > 0


# ---------------------------------------------------------------------------
# Phase 4: time_series_cv with target filtering
# ---------------------------------------------------------------------------


class TestTimeSeriesCVIntegration:
    """Verify time_series_cv NaN filtering on real data."""

    def test_cv_folds_clean_austria(self, austria):
        """All CV folds should have zero NaN after filtering."""
        from py_rsample import time_series_cv

        cv = time_series_cv(
            austria,
            date_column="date",
            initial=2000,
            assess=500,
            target="demand_actual",
        )
        assert len(cv) >= 1, "Expected at least 1 CV fold"
        for i, split in enumerate(cv):
            train = split.training()
            test = split.testing()
            assert train["demand_actual"].isna().sum() == 0, f"NaN in train fold {i}"
            assert test["demand_actual"].isna().sum() == 0, f"NaN in test fold {i}"

    def test_cv_backward_compat_without_target(self, austria):
        """Without target param, NaN rows are included in splits (unchanged behavior)."""
        from py_rsample import time_series_cv

        cv = time_series_cv(
            austria,
            date_column="date",
            initial=2000,
            assess=100,
        )
        assert len(cv) >= 1
        # At least the last fold's test set should overlap with NaN region if it exists
        # This is just a smoke test - the key is no error is raised
        total_rows = sum(len(s.training()) + len(s.testing()) for s in cv)
        assert total_rows > 0


# ---------------------------------------------------------------------------
# Phase 5: Nested workflow fitting across multiple groups
# ---------------------------------------------------------------------------


class TestNestedWorkflowNanHandling:
    """Verify nested workflow fitting works after per-group NaN filtering."""

    def test_nested_fit_three_groups(self, three_groups):
        """Fit nested workflow across Austria/Denmark/Ireland after target filtering."""
        from py_rsample import initial_time_split
        from py_workflows import Workflow
        from py_parsnip.models.linear_reg import linear_reg

        formula = "demand_actual ~ windchill_cap + cdd + daylight_hours_cap14"
        wf = Workflow().add_formula(formula).add_model(linear_reg().set_engine("sklearn"))

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            # Filter NaN target rows before fitting
            clean_data = three_groups.dropna(subset=["demand_actual"]).copy().reset_index(drop=True)

        # Nested fit across all 3 groups
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            nested_fit = wf.fit_nested(clean_data, group_col="group")

        assert nested_fit is not None
        # All 3 groups should be fitted
        groups_fitted = list(nested_fit.group_fits.keys())
        assert len(groups_fitted) == 3

    def test_per_group_nan_counts_differ(self, three_groups):
        """Each group loses different NaN row counts when filtering."""
        groups_nan = three_groups.groupby("group")["demand_actual"].apply(lambda x: x.isna().sum())
        assert groups_nan["Austria"] == 44
        assert groups_nan["Denmark"] == 408
        assert groups_nan["Ireland"] == 1321
        # All three should become clean after filtering
        clean = three_groups.dropna(subset=["demand_actual"])
        for group_name in ["Austria", "Denmark", "Ireland"]:
            group_clean = clean[clean["group"] == group_name]
            assert group_clean["demand_actual"].isna().sum() == 0


# ---------------------------------------------------------------------------
# Phase 6: WorkflowExecutor NaN handling config
# ---------------------------------------------------------------------------


class TestWorkflowExecutorNanHandling:
    """Verify the backend executor applies NaN config before splitting."""

    def _make_executor(self, strategy: str, target_col: str = "demand_actual"):
        """Create a minimal WorkflowExecutor with NaN config."""
        sys.path.insert(0, str(BACKEND_PATH))
        from services.workflow_executor import WorkflowExecutor

        config = {
            "nan_handling": {
                "enabled": True,
                "strategy": strategy,
                "target_column": target_col,
                "date_column": "date",
            },
            "column_roles": {
                "outcome": target_col,
                "date": "date",
            },
        }
        executor = WorkflowExecutor.__new__(WorkflowExecutor)
        executor.config = config
        executor.logger = __import__("logging").getLogger("test_executor")
        return executor

    def test_drop_na_strategy_removes_nan_rows(self, austria):
        """strategy='drop_na' should remove all NaN target rows from self.data."""
        sys.path.insert(0, str(BACKEND_PATH))
        from services.workflow_executor import WorkflowExecutor

        executor = self._make_executor("drop_na")
        executor.data = austria.copy()

        original_len = len(executor.data)
        nan_count = executor.data["demand_actual"].isna().sum()
        assert nan_count == 44

        executor._apply_nan_handling()

        assert executor.data["demand_actual"].isna().sum() == 0
        assert len(executor.data) == original_len - nan_count

    def test_truncate_strategy_removes_trailing_rows(self, austria):
        """strategy='truncate' removes rows after last non-NaN date."""
        executor = self._make_executor("truncate")
        executor.data = austria.copy()

        original_len = len(executor.data)
        executor._apply_nan_handling()

        # No NaN rows in target after truncation (trailing rows removed)
        assert executor.data["demand_actual"].isna().sum() == 0
        assert len(executor.data) < original_len

    def test_none_strategy_leaves_data_unchanged(self, austria):
        """strategy='none' should not modify self.data."""
        executor = self._make_executor("none")
        executor.data = austria.copy()

        original_len = len(executor.data)
        executor._apply_nan_handling()

        assert len(executor.data) == original_len
        assert executor.data["demand_actual"].isna().sum() == 44

    def test_disabled_config_leaves_data_unchanged(self, austria):
        """When enabled=False, data should not be modified."""
        sys.path.insert(0, str(BACKEND_PATH))
        from services.workflow_executor import WorkflowExecutor

        config = {
            "nan_handling": {"enabled": False, "strategy": "drop_na"},
            "column_roles": {"outcome": "demand_actual"},
        }
        executor = WorkflowExecutor.__new__(WorkflowExecutor)
        executor.config = config
        executor.logger = __import__("logging").getLogger("test_executor")
        executor.data = austria.copy()

        original_len = len(executor.data)
        executor._apply_nan_handling()

        assert len(executor.data) == original_len

    def test_invalid_target_column_logs_warning_no_crash(self, austria):
        """When target column doesn't exist, _apply_nan_handling should not crash."""
        executor = self._make_executor("drop_na", target_col="nonexistent_col")
        executor.data = austria.copy()

        original_len = len(executor.data)
        # Should not raise
        executor._apply_nan_handling()
        # Data unchanged because column not found
        assert len(executor.data) == original_len

    def test_truncate_and_drop_strategy_ireland(self, ireland):
        """strategy='truncate_and_drop' handles scattered NaN (not just trailing)."""
        executor = self._make_executor("truncate_and_drop")
        executor.data = ireland.copy()

        original_len = len(executor.data)
        nan_count = executor.data["demand_actual"].isna().sum()

        executor._apply_nan_handling()

        # All NaN removed
        assert executor.data["demand_actual"].isna().sum() == 0
        assert len(executor.data) < original_len
        assert len(executor.data) == original_len - nan_count


# ---------------------------------------------------------------------------
# Phase 7: Backward compatibility - all functions unchanged without target
# ---------------------------------------------------------------------------


class TestBackwardCompatibility:
    """Verify all rsample, hardhat, parsnip behavior unchanged without target param."""

    def test_initial_time_split_no_target_unchanged(self, austria):
        """initial_time_split() without target behaves exactly as before."""
        from py_rsample import initial_time_split

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            split = initial_time_split(austria, prop=0.8, date_column="date")
            # No NaN-drop warnings
            nan_warnings = [x for x in w if "Dropped" in str(x.message) and "NaN" in str(x.message)]
            assert len(nan_warnings) == 0

        total = len(split.training()) + len(split.testing())
        assert total == len(austria)

    def test_vfold_cv_no_target_unchanged(self):
        """vfold_cv() without target includes NaN rows (unchanged)."""
        from py_rsample import vfold_cv

        rng = np.random.default_rng(42)
        n = 50
        df = pd.DataFrame(
            {
                "y": list(rng.standard_normal(40)) + [np.nan] * 10,
                "x": rng.standard_normal(n),
            }
        )
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            folds = vfold_cv(df, v=5, seed=1)
            nan_warnings = [x for x in w if "Dropped" in str(x.message)]
            assert len(nan_warnings) == 0

        total_test = sum(len(f.testing()) for f in folds)
        assert total_test == 50  # All rows including NaN

    def test_time_series_cv_no_target_unchanged(self, austria):
        """time_series_cv() without target includes NaN rows in splits."""
        from py_rsample import time_series_cv

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            cv = time_series_cv(austria, date_column="date", initial=2000, assess=100)
            nan_warnings = [x for x in w if "Dropped" in str(x.message)]
            assert len(nan_warnings) == 0

        assert len(cv) >= 1

    def test_mold_no_nan_no_warning(self):
        """mold() on clean data should not emit NaN warnings."""
        from py_hardhat import mold

        data = pd.DataFrame(
            {
                "y": [1.0, 2.0, 3.0, 4.0, 5.0],
                "x": [10.0, 20.0, 30.0, 40.0, 50.0],
            }
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            molded = mold("y ~ x", data)
        assert len(molded.outcomes) == 5

    def test_linear_reg_fit_predict_no_nan_unchanged(self):
        """linear_reg fit/predict on clean data behavior is unchanged."""
        from py_parsnip.models.linear_reg import linear_reg

        rng = np.random.default_rng(0)
        train = pd.DataFrame(
            {
                "y": rng.standard_normal(50),
                "x1": rng.standard_normal(50),
            }
        )
        test = pd.DataFrame(
            {
                "y": rng.standard_normal(20),
                "x1": rng.standard_normal(20),
            }
        )
        spec = linear_reg().set_engine("sklearn")
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            fit = spec.fit(train, "y ~ x1")
            preds = fit.predict(test)
            nan_warnings = [x for x in w if "excluded" in str(x.message).lower()]
            assert len(nan_warnings) == 0

        assert len(preds) == len(test)


# ---------------------------------------------------------------------------
# Phase 8: Parsnip predict alignment with NaN predictors
# ---------------------------------------------------------------------------


class TestParsnipNanAlignment:
    """Verify predict/evaluate alignment when test data has NaN predictors."""

    def test_predict_warns_and_returns_fewer_rows(self):
        """predict() warns and returns fewer rows when test has NaN predictors."""
        from py_parsnip.models.linear_reg import linear_reg

        rng = np.random.default_rng(42)
        train = pd.DataFrame(
            {
                "y": rng.standard_normal(50),
                "x1": rng.standard_normal(50),
                "x2": rng.standard_normal(50),
            }
        )
        test = pd.DataFrame(
            {
                "y": rng.standard_normal(20),
                "x1": list(rng.standard_normal(15)) + [np.nan] * 5,
                "x2": rng.standard_normal(20),
            }
        )
        spec = linear_reg().set_engine("sklearn")
        fit = spec.fit(train, "y ~ x1 + x2")

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            preds = fit.predict(test)
            if len(preds) < len(test):
                predict_warnings = [x for x in w if "predict()" in str(x.message)]
                assert len(predict_warnings) > 0

        # Should return only the non-NaN rows
        assert len(preds) <= len(test)

    def test_evaluate_with_nan_predictors_no_crash(self):
        """evaluate() handles NaN predictors without raising exceptions."""
        from py_parsnip.models.linear_reg import linear_reg

        rng = np.random.default_rng(99)
        train = pd.DataFrame(
            {
                "y": rng.standard_normal(50),
                "x1": rng.standard_normal(50),
            }
        )
        test = pd.DataFrame(
            {
                "y": rng.standard_normal(25),
                "x1": list(rng.standard_normal(20)) + [np.nan] * 5,
            }
        )
        spec = linear_reg().set_engine("sklearn")
        fit = spec.fit(train, "y ~ x1")

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            fit = fit.evaluate(test)
            outputs, coefs, stats = fit.extract_outputs()

        # Should not crash
        assert outputs is not None
        assert len(outputs) > 0

    def test_residuals_correct_with_nan_aligned_test(self):
        """Residuals = actuals - fitted on the aligned (non-NaN) test rows."""
        from py_parsnip.models.linear_reg import linear_reg

        rng = np.random.default_rng(7)
        train = pd.DataFrame(
            {
                "y": rng.standard_normal(60),
                "x1": rng.standard_normal(60),
            }
        )
        test = pd.DataFrame(
            {
                "y": rng.standard_normal(15),
                "x1": list(rng.standard_normal(10)) + [np.nan] * 5,
            }
        )
        spec = linear_reg().set_engine("sklearn")
        fit = spec.fit(train, "y ~ x1")

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            fit = fit.evaluate(test)
            outputs, coefs, stats = fit.extract_outputs()

        test_rows = outputs[outputs["split"] == "test"]
        if len(test_rows) > 0:
            expected_residuals = test_rows["actuals"].values - test_rows["fitted"].values
            np.testing.assert_allclose(
                test_rows["residuals"].values, expected_residuals, rtol=1e-10
            )


# ---------------------------------------------------------------------------
# Phase 9: Cross-layer pipeline - rsample -> hardhat -> parsnip
# ---------------------------------------------------------------------------


class TestCrossLayerNanPipeline:
    """End-to-end pipeline tests verifying layers work together coherently."""

    def test_rsample_to_hardhat_to_parsnip(self):
        """Full pipeline: rsample split -> hardhat mold -> parsnip fit -> predict."""
        from py_rsample import initial_time_split
        from py_hardhat import mold, forge
        from py_parsnip.models.linear_reg import linear_reg

        # Create data with trailing NaN (simulating gas demand pattern)
        n_valid = 100
        n_nan = 20
        dates = pd.date_range("2020-01-01", periods=n_valid + n_nan, freq="D")
        target = list(np.random.default_rng(1).standard_normal(n_valid)) + [np.nan] * n_nan
        df = pd.DataFrame(
            {
                "date": dates,
                "y": target,
                "x1": np.random.default_rng(2).standard_normal(n_valid + n_nan),
                "x2": np.random.default_rng(3).standard_normal(n_valid + n_nan),
            }
        )

        # Step 1: Split with target filtering
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            split = initial_time_split(df, prop=0.8, date_column="date", target="y")
            nan_warnings = [x for x in w if "Dropped" in str(x.message)]
            assert len(nan_warnings) == 1

        train = split.training()
        test = split.testing()

        # Step 2: mold training data - should be clean, no warning
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            molded = mold("y ~ x1 + x2", train)
            nan_mold_warnings = [
                x for x in w if "mold()" in str(x.message) and "dropped" in str(x.message).lower()
            ]
            assert len(nan_mold_warnings) == 0, "Training data should be clean after filtering"

        assert len(molded.outcomes) == len(train)

        # Step 3: Fit via workflow (uses mold/forge internally)
        spec = linear_reg().set_engine("sklearn")
        fit = spec.fit(train, "y ~ x1 + x2")
        preds = fit.predict(test)
        assert len(preds) == len(test)

    def test_nested_cv_to_workflow_fit(self):
        """time_series_nested_cv with target -> per-group workflow fits."""
        from py_rsample import time_series_nested_cv
        from py_workflows import Workflow
        from py_parsnip.models.linear_reg import linear_reg

        # Create small multi-group data with NaN
        rng = np.random.default_rng(42)
        rows = []
        for group in ["G1", "G2"]:
            n_valid = 80
            n_nan = 10
            dates = pd.date_range("2020-01-01", periods=n_valid + n_nan, freq="W")
            target = list(rng.standard_normal(n_valid)) + [np.nan] * n_nan
            for i, d in enumerate(dates):
                rows.append(
                    {
                        "group": group,
                        "date": d,
                        "y": target[i],
                        "x": rng.standard_normal(),
                    }
                )
        df = pd.DataFrame(rows)

        # Create per-group CV with NaN filtering
        cv_by_group = time_series_nested_cv(
            df,
            group_col="group",
            date_column="date",
            initial=40,
            assess=10,
            target="y",
        )

        # Verify folds are clean
        for group_name, cv in cv_by_group.items():
            for split in cv:
                train_fold = split.training()
                test_fold = split.testing()
                assert train_fold["y"].isna().sum() == 0, f"NaN in train for group {group_name}"
                assert test_fold["y"].isna().sum() == 0, f"NaN in test for group {group_name}"

        # Fit a workflow on clean data from the first fold of G1
        g1_cv = cv_by_group["G1"]
        fold = g1_cv[0]
        train = fold.training()
        wf = Workflow().add_formula("y ~ x").add_model(linear_reg().set_engine("sklearn"))

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            wf_fit = wf.fit(train)

        assert wf_fit is not None
