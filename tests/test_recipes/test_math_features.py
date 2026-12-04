"""
Tests for step_math_features() - Cross-column mathematical aggregation features.
"""

import pytest
import pandas as pd
import numpy as np
from py_recipes import recipe
from py_recipes.steps.math_features import StepMathFeatures


@pytest.fixture
def sample_data():
    """Basic numeric dataset."""
    np.random.seed(42)
    n = 100
    return pd.DataFrame(
        {
            "price": np.random.uniform(10, 100, n),
            "quantity": np.random.randint(1, 20, n).astype(float),
            "discount": np.random.uniform(0, 0.5, n),
            "target": np.random.randn(n),
        }
    )


@pytest.fixture
def data_with_nan():
    """Dataset containing NaN values."""
    return pd.DataFrame(
        {
            "a": [1.0, 2.0, np.nan, 4.0, 5.0],
            "b": [10.0, np.nan, 30.0, 40.0, 50.0],
            "c": [100.0, 200.0, 300.0, np.nan, 500.0],
        }
    )


# ── Creation and validation ────────────────────────────────────────


class TestStepMathFeaturesCreation:

    def test_basic_creation(self):
        step = StepMathFeatures(columns=["a", "b"], functions=["sum", "mean"])
        assert step.columns == ["a", "b"]
        assert step.functions == ["sum", "mean"]
        assert step.drop_original is False
        assert step.missing_values == "ignore"

    def test_invalid_function_name(self):
        with pytest.raises(ValueError, match="Unknown aggregation function"):
            StepMathFeatures(columns=["a"], functions=["bad_func"])

    def test_empty_functions(self):
        with pytest.raises(ValueError, match="non-empty list"):
            StepMathFeatures(columns=["a"], functions=[])

    def test_invalid_missing_values(self):
        with pytest.raises(ValueError, match="missing_values must be"):
            StepMathFeatures(columns=["a"], functions=["sum"], missing_values="bad")


# ── Prep ────────────────────────────────────────────────────────────


class TestStepMathFeaturesPrep:

    def test_prep_resolves_columns(self, sample_data):
        step = StepMathFeatures(
            columns=["price", "quantity"],
            functions=["sum"],
        )
        prepped = step.prep(sample_data)
        assert prepped._is_prepared
        assert prepped._resolved_columns == ["price", "quantity"]

    def test_prep_missing_column(self, sample_data):
        step = StepMathFeatures(columns=["price", "nonexistent"], functions=["sum"])
        with pytest.raises(ValueError, match="Columns not found"):
            step.prep(sample_data)

    def test_prep_non_numeric(self):
        data = pd.DataFrame({"cat": ["a", "b", "c"], "num": [1, 2, 3]})
        step = StepMathFeatures(columns=["cat", "num"], functions=["sum"])
        with pytest.raises(ValueError, match="Non-numeric columns"):
            step.prep(data)

    def test_prep_selector_callable(self, sample_data):
        from py_recipes.selectors import all_numeric

        step = StepMathFeatures(columns=all_numeric(), functions=["sum"])
        prepped = step.prep(sample_data)
        assert prepped._is_prepared
        assert len(prepped._resolved_columns) == 4  # all 4 numeric cols

    def test_prep_skip(self, sample_data):
        step = StepMathFeatures(columns=["price"], functions=["sum"], skip=True)
        prepped = step.prep(sample_data)
        assert not prepped._is_prepared


# ── Bake ────────────────────────────────────────────────────────────


class TestStepMathFeaturesBake:

    def test_bake_sum(self, sample_data):
        step = StepMathFeatures(
            columns=["price", "quantity"],
            functions=["sum"],
        )
        prepped = step.prep(sample_data)
        baked = prepped.bake(sample_data)

        expected_col = "price_quantity_sum"
        assert expected_col in baked.columns
        np.testing.assert_allclose(
            baked[expected_col].values,
            sample_data["price"].values + sample_data["quantity"].values,
        )

    def test_bake_multiple_functions(self, sample_data):
        step = StepMathFeatures(
            columns=["price", "quantity", "discount"],
            functions=["sum", "mean", "range"],
            prefix="agg",
        )
        prepped = step.prep(sample_data)
        baked = prepped.bake(sample_data)

        assert "agg_sum" in baked.columns
        assert "agg_mean" in baked.columns
        assert "agg_range" in baked.columns

    def test_bake_with_prefix(self, sample_data):
        step = StepMathFeatures(
            columns=["price", "quantity"],
            functions=["min", "max"],
            prefix="pq",
        )
        prepped = step.prep(sample_data)
        baked = prepped.bake(sample_data)

        assert "pq_min" in baked.columns
        assert "pq_max" in baked.columns

    def test_bake_drop_original(self, sample_data):
        step = StepMathFeatures(
            columns=["price", "quantity"],
            functions=["sum"],
            drop_original=True,
        )
        prepped = step.prep(sample_data)
        baked = prepped.bake(sample_data)

        assert "price" not in baked.columns
        assert "quantity" not in baked.columns
        assert "price_quantity_sum" in baked.columns

    def test_bake_nan_ignore(self, data_with_nan):
        step = StepMathFeatures(
            columns=["a", "b", "c"],
            functions=["sum", "mean"],
            missing_values="ignore",
        )
        prepped = step.prep(data_with_nan)
        baked = prepped.bake(data_with_nan)

        # Row 0: 1+10+100=111
        assert baked["a_b_c_sum"].iloc[0] == pytest.approx(111.0)
        # Row 2: a=NaN => nansum(NaN, 30, 300) = 330
        assert baked["a_b_c_sum"].iloc[2] == pytest.approx(330.0)

    def test_bake_nan_propagate(self, data_with_nan):
        step = StepMathFeatures(
            columns=["a", "b"],
            functions=["sum"],
            missing_values="propagate",
        )
        prepped = step.prep(data_with_nan)
        baked = prepped.bake(data_with_nan)

        # Row 1: b=NaN => sum propagates NaN
        assert np.isnan(baked["a_b_sum"].iloc[1])

    def test_bake_nan_raise(self, data_with_nan):
        step = StepMathFeatures(
            columns=["a", "b"],
            functions=["sum"],
            missing_values="raise",
        )
        prepped = step.prep(data_with_nan)
        with pytest.raises(ValueError, match="Missing values found"):
            prepped.bake(data_with_nan)

    def test_bake_custom_callable(self, sample_data):
        def row_range_ratio(arr):
            """Range divided by mean (coefficient of range)."""
            r = np.nanmax(arr, axis=1) - np.nanmin(arr, axis=1)
            m = np.nanmean(arr, axis=1)
            return r / np.where(m == 0, 1.0, m)

        step = StepMathFeatures(
            columns=["price", "quantity"],
            functions=[row_range_ratio],
            prefix="custom",
        )
        prepped = step.prep(sample_data)
        baked = prepped.bake(sample_data)

        assert "custom_row_range_ratio" in baked.columns
        assert len(baked) == len(sample_data)

    def test_bake_std(self, sample_data):
        step = StepMathFeatures(
            columns=["price", "quantity"],
            functions=["std"],
            prefix="pq",
        )
        prepped = step.prep(sample_data)
        baked = prepped.bake(sample_data)

        assert "pq_std" in baked.columns
        # Std of 2 values = |a - b| / sqrt(2)
        expected = np.abs(sample_data["price"].values - sample_data["quantity"].values) / np.sqrt(2)
        np.testing.assert_allclose(baked["pq_std"].values, expected, rtol=1e-5)

    def test_bake_prod(self, sample_data):
        step = StepMathFeatures(
            columns=["price", "quantity"],
            functions=["prod"],
            prefix="pq",
        )
        prepped = step.prep(sample_data)
        baked = prepped.bake(sample_data)

        expected = sample_data["price"].values * sample_data["quantity"].values
        np.testing.assert_allclose(baked["pq_prod"].values, expected)

    def test_bake_median(self):
        data = pd.DataFrame(
            {
                "a": [1.0, 2.0, 3.0],
                "b": [10.0, 20.0, 30.0],
                "c": [100.0, 200.0, 300.0],
            }
        )
        step = StepMathFeatures(
            columns=["a", "b", "c"],
            functions=["median"],
            prefix="abc",
        )
        prepped = step.prep(data)
        baked = prepped.bake(data)

        # Median of each row: [10, 20, 30]
        np.testing.assert_allclose(baked["abc_median"].values, [10, 20, 30])


# ── Recipe integration ──────────────────────────────────────────────


class TestStepMathFeaturesRecipe:

    def test_recipe_integration(self, sample_data):
        rec = recipe().step_math_features(
            columns=["price", "quantity", "discount"],
            functions=["sum", "mean"],
            prefix="agg",
        )
        prepped = rec.prep(sample_data)
        baked = prepped.bake(sample_data)

        assert "agg_sum" in baked.columns
        assert "agg_mean" in baked.columns
        assert len(baked) == len(sample_data)

    def test_recipe_with_other_steps(self, sample_data):
        rec = (
            recipe()
            .step_math_features(
                columns=["price", "quantity"],
                functions=["sum"],
                prefix="pq",
            )
            .step_normalize(["price", "quantity"])
        )
        prepped = rec.prep(sample_data)
        baked = prepped.bake(sample_data)

        assert "pq_sum" in baked.columns
        # normalized columns have mean ~0
        assert abs(baked["price"].mean()) < 0.01


# ── Edge cases ──────────────────────────────────────────────────────


class TestStepMathFeaturesEdgeCases:

    def test_single_column(self, sample_data):
        step = StepMathFeatures(
            columns=["price"],
            functions=["sum", "mean"],
            prefix="single",
        )
        prepped = step.prep(sample_data)
        baked = prepped.bake(sample_data)

        # sum/mean of a single column = the column itself
        np.testing.assert_allclose(baked["single_sum"].values, sample_data["price"].values)
        np.testing.assert_allclose(baked["single_mean"].values, sample_data["price"].values)

    def test_preserves_other_columns(self, sample_data):
        step = StepMathFeatures(
            columns=["price", "quantity"],
            functions=["sum"],
        )
        prepped = step.prep(sample_data)
        baked = prepped.bake(sample_data)

        # All original columns should still be present
        for col in sample_data.columns:
            assert col in baked.columns

    def test_skip_bake(self, sample_data):
        step = StepMathFeatures(
            columns=["price", "quantity"],
            functions=["sum"],
            skip=True,
        )
        prepped = step.prep(sample_data)
        baked = prepped.bake(sample_data)

        # No new columns added
        assert set(baked.columns) == set(sample_data.columns)

    def test_all_nan_column(self):
        data = pd.DataFrame(
            {
                "a": [np.nan, np.nan, np.nan],
                "b": [1.0, 2.0, 3.0],
            }
        )
        step = StepMathFeatures(
            columns=["a", "b"],
            functions=["sum"],
            missing_values="ignore",
            prefix="ab",
        )
        prepped = step.prep(data)
        baked = prepped.bake(data)

        # nansum treats all NaN as 0 in the NaN column
        np.testing.assert_allclose(baked["ab_sum"].values, [1.0, 2.0, 3.0])

    def test_string_column_arg(self, sample_data):
        """Single string column should work."""
        step = StepMathFeatures(columns="price", functions=["sum"])
        prepped = step.prep(sample_data)
        baked = prepped.bake(sample_data)
        assert "price_sum" in baked.columns


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
