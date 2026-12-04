"""Tests for StepOutlier - unified outlier detection and treatment."""

import numpy as np
import pandas as pd
import pytest

from py_recipes.steps.outlier import StepOutlier, PreparedStepOutlier

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_data(n=100, seed=42):
    """Create data with clear outliers at known positions."""
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(10, 2, n)
    y = x1 + x2 + rng.normal(0, 0.1, n)
    # Inject obvious outliers
    x1[0] = 100.0  # extreme high
    x1[1] = -100.0  # extreme low
    x2[2] = 1000.0
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y})


def _make_train_test(seed=42):
    """Create separate train and test sets."""
    train = _make_data(100, seed=seed)
    rng = np.random.default_rng(seed + 1)
    x1 = rng.normal(0, 1, 30)
    x2 = rng.normal(10, 2, 30)
    y = x1 + x2 + rng.normal(0, 0.1, 30)
    x1[0] = 50.0  # outlier in test
    x2[1] = -50.0
    test = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
    return train, test


# ===========================================================================
# Detection method tests
# ===========================================================================


class TestIQRMethod:
    def test_detects_known_outliers(self):
        data = _make_data()
        step = StepOutlier(columns=["x1", "x2"], method="iqr", strategy="flag")
        prepared = step.prep(data)
        result = prepared.bake(data)
        # The extreme values should be flagged
        assert result["x1_outlier"].iloc[0]  # 100.0
        assert result["x1_outlier"].iloc[1]  # -100.0
        assert result["x2_outlier"].iloc[2]  # 1000.0

    def test_custom_factor(self):
        data = _make_data()
        # Very large factor means fewer outliers detected
        step = StepOutlier(columns=["x1"], method="iqr", strategy="flag", factor=100.0)
        prepared = step.prep(data)
        result = prepared.bake(data)
        # Even extreme values might not be flagged with factor=100
        # But our 100/-100 values are truly extreme
        assert result["x1_outlier"].sum() <= 2


class TestZScoreMethod:
    def test_detects_known_outliers(self):
        data = _make_data()
        step = StepOutlier(columns=["x1"], method="zscore", strategy="flag", threshold=3.0)
        prepared = step.prep(data)
        result = prepared.bake(data)
        assert result["x1_outlier"].iloc[0]  # 100.0 is extreme
        assert result["x1_outlier"].iloc[1]  # -100.0 is extreme

    def test_custom_threshold(self):
        data = _make_data()
        # Low threshold flags more
        step_low = StepOutlier(columns=["x1"], method="zscore", strategy="flag", threshold=1.0)
        prepared_low = step_low.prep(data)
        result_low = prepared_low.bake(data)

        step_high = StepOutlier(columns=["x1"], method="zscore", strategy="flag", threshold=5.0)
        prepared_high = step_high.prep(data)
        result_high = prepared_high.bake(data)

        assert result_low["x1_outlier"].sum() >= result_high["x1_outlier"].sum()

    def test_zero_variance_column(self):
        data = pd.DataFrame({"x1": [5.0] * 20, "y": range(20)})
        step = StepOutlier(columns=["x1"], method="zscore", strategy="flag")
        prepared = step.prep(data)
        result = prepared.bake(data)
        # All identical values, no outliers
        assert result["x1_outlier"].sum() == 0


class TestIsolationForestMethod:
    def test_detects_outliers(self):
        data = _make_data(200)
        step = StepOutlier(
            columns=["x1"], method="isolation_forest", strategy="flag", contamination=0.05
        )
        prepared = step.prep(data)
        result = prepared.bake(data)
        assert "x1_outlier" in result.columns
        # Should flag at least the two extreme values
        assert result["x1_outlier"].sum() >= 2


class TestLOFMethod:
    def test_detects_outliers(self):
        data = _make_data(200)
        step = StepOutlier(columns=["x1"], method="lof", strategy="flag", n_neighbors=20)
        prepared = step.prep(data)
        result = prepared.bake(data)
        assert "x1_outlier" in result.columns
        assert result["x1_outlier"].sum() >= 1


class TestDBSCANMethod:
    def test_detects_outliers(self):
        data = _make_data(200)
        step = StepOutlier(columns=["x1"], method="dbscan", strategy="flag")
        prepared = step.prep(data)
        result = prepared.bake(data)
        assert "x1_outlier" in result.columns
        # Extreme values should be outside the main cluster
        assert result["x1_outlier"].iloc[0]  # 100.0
        assert result["x1_outlier"].iloc[1]  # -100.0


# ===========================================================================
# Treatment strategy tests
# ===========================================================================


class TestFlagStrategy:
    def test_adds_outlier_columns(self):
        data = _make_data()
        step = StepOutlier(columns=["x1", "x2"], method="iqr", strategy="flag")
        prepared = step.prep(data)
        result = prepared.bake(data)
        assert "x1_outlier" in result.columns
        assert "x2_outlier" in result.columns
        assert result["x1_outlier"].dtype == bool
        assert result["x2_outlier"].dtype == bool

    def test_original_columns_unchanged(self):
        data = _make_data()
        step = StepOutlier(columns=["x1"], method="iqr", strategy="flag")
        prepared = step.prep(data)
        result = prepared.bake(data)
        pd.testing.assert_series_equal(result["x1"], data["x1"], check_names=True)


class TestRemoveStrategy:
    def test_removes_outlier_rows(self):
        data = _make_data()
        step = StepOutlier(columns=["x1", "x2"], method="iqr", strategy="remove")
        prepared = step.prep(data)
        result = prepared.bake(data)
        assert len(result) < len(data)
        # Rows 0, 1, 2 had outliers
        assert len(result) <= len(data) - 3

    def test_index_preserved(self):
        # strategy="remove" must PRESERVE the original surviving index labels
        # (it must not reset_index): downstream CV truth/prediction alignment
        # aligns baked rows back to the source by index. See ultrareview C3.
        data = _make_data()
        step = StepOutlier(columns=["x1"], method="iqr", strategy="remove")
        prepared = step.prep(data)
        result = prepared.bake(data)
        # Surviving labels are the original labels minus the dropped rows,
        # in original order — NOT a fresh 0..n RangeIndex.
        expected = [i for i in data.index if i in set(result.index)]
        assert list(result.index) == expected
        assert set(result.index).issubset(set(data.index))


class TestCapStrategy:
    def test_caps_values_at_boundaries(self):
        data = _make_data()
        step = StepOutlier(columns=["x1"], method="iqr", strategy="cap")
        prepared = step.prep(data)
        result = prepared.bake(data)
        # After capping, the extreme values should be replaced
        col_params = prepared.params["x1"]
        lower = col_params["lower"]
        upper = col_params["upper"]
        assert result["x1"].min() >= lower
        assert result["x1"].max() <= upper

    def test_zscore_cap(self):
        data = _make_data()
        step = StepOutlier(columns=["x1"], method="zscore", strategy="cap", threshold=3.0)
        prepared = step.prep(data)
        result = prepared.bake(data)
        col_params = prepared.params["x1"]
        lower = col_params["lower"]
        upper = col_params["upper"]
        assert result["x1"].min() >= lower - 1e-10
        assert result["x1"].max() <= upper + 1e-10


class TestImputeStrategy:
    def test_replaces_outliers_with_median(self):
        data = _make_data()
        step = StepOutlier(columns=["x1"], method="iqr", strategy="impute")
        prepared = step.prep(data)
        result = prepared.bake(data)
        median_val = prepared.medians["x1"]
        # The extreme values should now equal the median
        assert result["x1"].iloc[0] == pytest.approx(median_val)
        assert result["x1"].iloc[1] == pytest.approx(median_val)

    def test_non_outlier_values_unchanged(self):
        data = _make_data()
        step = StepOutlier(columns=["x1"], method="iqr", strategy="impute")
        prepared = step.prep(data)
        # Detect which are not outliers
        masks = prepared._detect_outliers(data)
        non_outlier_idx = ~masks["x1"]
        result = prepared.bake(data)
        pd.testing.assert_series_equal(
            result["x1"][non_outlier_idx].reset_index(drop=True),
            data["x1"][non_outlier_idx].reset_index(drop=True),
        )


# ===========================================================================
# Method x Strategy combinations
# ===========================================================================


class TestMethodStrategyCombinations:
    @pytest.mark.parametrize("method", ["iqr", "zscore", "isolation_forest", "lof", "dbscan"])
    @pytest.mark.parametrize("strategy", ["flag", "remove", "cap", "impute"])
    def test_all_combinations_run(self, method, strategy):
        data = _make_data(200)
        step = StepOutlier(columns=["x1", "x2"], method=method, strategy=strategy)
        prepared = step.prep(data)
        result = prepared.bake(data)
        assert isinstance(result, pd.DataFrame)
        if strategy == "flag":
            assert "x1_outlier" in result.columns
        elif strategy == "remove":
            assert len(result) <= len(data)
        elif strategy in ("cap", "impute"):
            assert len(result) == len(data)


# ===========================================================================
# Prep/Bake workflow (train on train, apply to test)
# ===========================================================================


class TestPrepBakeWorkflow:
    def test_learn_on_train_apply_to_test(self):
        train, test = _make_train_test()
        step = StepOutlier(columns=["x1", "x2"], method="iqr", strategy="flag")
        prepared = step.prep(train)
        result = prepared.bake(test)
        assert len(result) == len(test)
        assert "x1_outlier" in result.columns
        # Test outlier at index 0 (x1=50.0) should be flagged
        assert result["x1_outlier"].iloc[0]

    def test_boundaries_from_training_only(self):
        train, test = _make_train_test()
        step = StepOutlier(columns=["x1"], method="iqr", strategy="cap")
        prepared = step.prep(train)
        # Boundaries should come from training data
        params = prepared.params["x1"]
        # Verify they were computed from training data (not test)
        train_clean = train["x1"].dropna()
        q1 = train_clean.quantile(0.25)
        q3 = train_clean.quantile(0.75)
        iqr = q3 - q1
        assert params["lower"] == pytest.approx(q1 - 1.5 * iqr)
        assert params["upper"] == pytest.approx(q3 + 1.5 * iqr)


# ===========================================================================
# Missing values handling
# ===========================================================================


class TestMissingValues:
    def test_nan_not_flagged_as_outlier(self):
        data = _make_data()
        data.loc[5, "x1"] = np.nan
        data.loc[6, "x1"] = np.nan
        step = StepOutlier(columns=["x1"], method="iqr", strategy="flag")
        prepared = step.prep(data)
        result = prepared.bake(data)
        assert not result["x1_outlier"].iloc[5]
        assert not result["x1_outlier"].iloc[6]

    def test_nan_preserved_with_cap(self):
        data = _make_data()
        data.loc[5, "x1"] = np.nan
        step = StepOutlier(columns=["x1"], method="iqr", strategy="cap")
        prepared = step.prep(data)
        result = prepared.bake(data)
        assert pd.isna(result["x1"].iloc[5])

    def test_nan_preserved_with_impute(self):
        data = _make_data()
        data.loc[5, "x1"] = np.nan
        step = StepOutlier(columns=["x1"], method="iqr", strategy="impute")
        prepared = step.prep(data)
        result = prepared.bake(data)
        # NaN is not an outlier, so it stays NaN (impute replaces outlier values, not NaN)
        assert pd.isna(result["x1"].iloc[5])


# ===========================================================================
# Edge cases
# ===========================================================================


class TestEdgeCases:
    def test_single_column(self):
        data = _make_data()
        step = StepOutlier(columns=["x1"], method="iqr", strategy="flag")
        prepared = step.prep(data)
        result = prepared.bake(data)
        assert "x1_outlier" in result.columns
        assert "x2_outlier" not in result.columns

    def test_no_outliers_detected(self):
        rng = np.random.default_rng(42)
        data = pd.DataFrame({"x1": rng.normal(0, 1, 100), "y": range(100)})
        # With a huge factor, nothing should be detected
        step = StepOutlier(columns=["x1"], method="iqr", strategy="flag", factor=1000.0)
        prepared = step.prep(data)
        result = prepared.bake(data)
        assert result["x1_outlier"].sum() == 0

    def test_all_outliers(self):
        # Data where everything is the same except two extreme groups
        data = pd.DataFrame(
            {
                "x1": [0.0, 100.0, 0.0, 100.0, 0.0, 100.0],
                "y": range(6),
            }
        )
        step = StepOutlier(columns=["x1"], method="zscore", strategy="remove", threshold=0.5)
        prepared = step.prep(data)
        result = prepared.bake(data)
        # z-scores are all |1| for bimodal data, so with threshold 0.5 all are outliers
        # Result should be empty or very small
        assert isinstance(result, pd.DataFrame)

    def test_empty_columns_list(self):
        data = _make_data()
        step = StepOutlier(columns=[], method="iqr", strategy="flag")
        prepared = step.prep(data)
        result = prepared.bake(data)
        # No outlier columns added
        assert "x1_outlier" not in result.columns
        pd.testing.assert_frame_equal(result, data)

    def test_column_not_in_data(self):
        data = _make_data()
        step = StepOutlier(columns=["nonexistent"], method="iqr", strategy="flag")
        prepared = step.prep(data)
        result = prepared.bake(data)
        assert "nonexistent_outlier" not in result.columns


# ===========================================================================
# Validation
# ===========================================================================


class TestValidation:
    def test_invalid_method_raises(self):
        with pytest.raises(ValueError, match="Unknown method"):
            StepOutlier(method="invalid")

    def test_invalid_strategy_raises(self):
        with pytest.raises(ValueError, match="Unknown strategy"):
            StepOutlier(strategy="invalid")


# ===========================================================================
# Recipe integration
# ===========================================================================


class TestRecipeIntegration:
    def test_step_outlier_on_recipe(self):
        from py_recipes.recipe import Recipe

        data = _make_data()
        rec = Recipe(data, "y ~ x1 + x2")
        rec = rec.step_outlier(["x1", "x2"], method="iqr", strategy="flag")
        prepped = rec.prep(data)
        result = prepped.bake(data)
        assert "x1_outlier" in result.columns
        assert "x2_outlier" in result.columns

    def test_step_outlier_chaining(self):
        from py_recipes.recipe import Recipe

        data = _make_data()
        rec = (
            Recipe(data, "y ~ x1 + x2")
            .step_outlier(["x1"], method="iqr", strategy="cap")
            .step_normalize(["x1", "x2"])
        )
        prepped = rec.prep(data)
        result = prepped.bake(data)
        assert len(result) == len(data)
        assert "x1" in result.columns

    def test_default_columns_selector(self):
        from py_recipes.recipe import Recipe

        data = _make_data()
        # No columns specified: should default to all numeric predictors
        rec = Recipe(data, "y ~ x1 + x2")
        rec = rec.step_outlier(method="iqr", strategy="flag")
        prepped = rec.prep(data)
        result = prepped.bake(data)
        assert "x1_outlier" in result.columns
        assert "x2_outlier" in result.columns


# ===========================================================================
# Import / export checks
# ===========================================================================


class TestImports:
    def test_import_from_steps(self):
        from py_recipes.steps import StepOutlier, PreparedStepOutlier

        assert StepOutlier is not None
        assert PreparedStepOutlier is not None

    def test_import_from_outlier_module(self):
        from py_recipes.steps.outlier import StepOutlier, PreparedStepOutlier

        assert StepOutlier is not None
        assert PreparedStepOutlier is not None
