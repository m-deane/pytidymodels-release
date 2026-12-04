"""Tests for step_impute_mice."""

import pytest
import pandas as pd
import numpy as np

from py_recipes.steps.impute_mice import StepImputeMice, PreparedStepImputeMice


@pytest.fixture
def data_with_missing():
    """Data with missing values."""
    np.random.seed(42)
    n = 100
    x1 = np.random.randn(n)
    x2 = x1 * 0.5 + np.random.randn(n) * 0.5
    x3 = np.random.randn(n)

    # Introduce missing values
    x1_missing = x1.copy()
    x2_missing = x2.copy()
    x1_missing[np.random.choice(n, 15, replace=False)] = np.nan
    x2_missing[np.random.choice(n, 10, replace=False)] = np.nan

    return pd.DataFrame(
        {
            "x1": x1_missing,
            "x2": x2_missing,
            "x3": x3,
            "y": x1 + x2 + np.random.randn(n) * 0.1,
        }
    )


class TestStepImputeMice:
    def test_prep_and_bake(self, data_with_missing):
        step = StepImputeMice(columns=["x1", "x2"])
        prepared = step.prep(data_with_missing)

        assert isinstance(prepared, PreparedStepImputeMice)
        assert prepared.columns == ["x1", "x2"]

        result = prepared.bake(data_with_missing)
        assert result["x1"].isna().sum() == 0
        assert result["x2"].isna().sum() == 0

    def test_default_columns_all_numeric(self, data_with_missing):
        step = StepImputeMice()
        prepared = step.prep(data_with_missing)

        # Should select all numeric columns
        assert len(prepared.columns) > 0

    def test_preserves_non_missing_values(self, data_with_missing):
        step = StepImputeMice(columns=["x3"])
        prepared = step.prep(data_with_missing)
        result = prepared.bake(data_with_missing)

        # x3 had no missing values, should be unchanged (within float tolerance)
        np.testing.assert_array_almost_equal(
            result["x3"].values, data_with_missing["x3"].values, decimal=10
        )

    def test_max_iter_parameter(self, data_with_missing):
        step = StepImputeMice(columns=["x1"], max_iter=5)
        prepared = step.prep(data_with_missing)
        result = prepared.bake(data_with_missing)
        assert result["x1"].isna().sum() == 0

    def test_random_state_reproducibility(self, data_with_missing):
        step1 = StepImputeMice(columns=["x1"], random_state=42)
        prepared1 = step1.prep(data_with_missing)
        result1 = prepared1.bake(data_with_missing)

        step2 = StepImputeMice(columns=["x1"], random_state=42)
        prepared2 = step2.prep(data_with_missing)
        result2 = prepared2.bake(data_with_missing)

        pd.testing.assert_series_equal(result1["x1"], result2["x1"])

    def test_no_missing_data(self):
        data = pd.DataFrame(
            {
                "x1": [1.0, 2.0, 3.0],
                "x2": [4.0, 5.0, 6.0],
            }
        )
        step = StepImputeMice(columns=["x1", "x2"])
        prepared = step.prep(data)
        result = prepared.bake(data)

        np.testing.assert_array_almost_equal(result["x1"].values, data["x1"].values)

    def test_empty_columns(self, data_with_missing):
        step = StepImputeMice(columns=[])
        prepared = step.prep(data_with_missing)
        result = prepared.bake(data_with_missing)
        pd.testing.assert_frame_equal(result, data_with_missing)

    def test_recipe_integration(self, data_with_missing):
        from py_recipes.recipe import Recipe

        rec = Recipe("y ~ x1 + x2 + x3")
        rec = rec.step_impute_mice(["x1", "x2"], random_state=42)

        prepped = rec.prep(data_with_missing)
        baked = prepped.bake(data_with_missing)

        assert baked["x1"].isna().sum() == 0
        assert baked["x2"].isna().sum() == 0

    def test_does_not_modify_input(self, data_with_missing):
        original = data_with_missing.copy()
        step = StepImputeMice(columns=["x1"])
        prepared = step.prep(data_with_missing)
        prepared.bake(data_with_missing)
        pd.testing.assert_frame_equal(data_with_missing, original)

    def test_handles_missing_column_in_new_data(self, data_with_missing):
        step = StepImputeMice(columns=["x1", "x2"])
        prepared = step.prep(data_with_missing)

        new_data = data_with_missing[["x1", "y"]].copy()
        result = prepared.bake(new_data)
        assert "x1" in result.columns

    def test_absent_column_filled_with_nan_not_zero(self, data_with_missing):
        """Regression test: a column structurally absent from the bake batch
        (e.g. dropped upstream, or the outcome missing from new_data) must be
        passed to IterativeImputer as NaN -- its "estimate this" sentinel --
        not a fabricated 0.0. A fabricated 0.0 is silently treated as a real
        OBSERVED value and corrupts the multivariate imputation of the other,
        actually-present columns. See impute_mice.py PreparedStepImputeMice.bake.
        """
        from unittest.mock import patch

        step = StepImputeMice(columns=["x1", "x2", "x3"])
        prepared = step.prep(data_with_missing)

        new_data = data_with_missing.drop(columns=["x2"]).copy()

        captured = {}
        original_transform = prepared.imputer.transform

        def spy_transform(arr):
            captured["arr"] = arr.copy()
            return original_transform(arr)

        with patch.object(prepared.imputer, "transform", side_effect=spy_transform):
            prepared.bake(new_data)

        x2_idx = prepared.columns.index("x2")
        assert np.isnan(captured["arr"][:, x2_idx]).all()

        # Present columns must still carry their real values (not NaN-clobbered).
        x1_idx = prepared.columns.index("x1")
        np.testing.assert_array_equal(captured["arr"][:, x1_idx], data_with_missing["x1"].values)

    def test_absent_column_does_not_corrupt_present_columns(self):
        """End-to-end version of the fabricated-0.0 bug: with the column that
        drives another column's value absent at bake time, the driven
        column's imputed values must reflect an honest "can't fully recover
        this" estimate, not the specific wrong answer a fake observed 0.0
        would produce.
        """
        rng = np.random.default_rng(0)
        n = 200
        b = rng.standard_normal(n)
        c = 10 * b + rng.standard_normal(n) * 0.01
        a = rng.standard_normal(n)
        df = pd.DataFrame({"a": a, "b": b, "c": c})
        df.loc[5:10, "a"] = np.nan
        df.loc[15:20, "b"] = np.nan
        df.loc[25:30, "c"] = np.nan

        step = StepImputeMice(columns=["a", "b", "c"], random_state=0)
        prepared = step.prep(df, training=True)

        baked_missing_b = prepared.bake(df.drop(columns=["b"]))

        # Pre-fix, a fabricated b=0.0 fed into the c ~= 10*b + noise chained
        # regression forced these imputed values to ~1e-3 magnitude, a
        # specific and severely wrong answer. Post-fix, b is NaN (estimated),
        # so the imputed c values are an honest, less certain estimate --
        # not pinned to that same tiny fabricated-zero-driven magnitude.
        imputed_c = baked_missing_b.loc[25:30, "c"].values
        assert not np.allclose(imputed_c, 0.0, atol=1e-2)
