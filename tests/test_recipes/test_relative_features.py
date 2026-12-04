"""
Tests for step_relative_features() - Ratio and difference features relative to a reference.
"""

import pytest
import pandas as pd
import numpy as np
from py_recipes import recipe
from py_recipes.steps.relative_features import StepRelativeFeatures


@pytest.fixture
def sample_data():
    """Basic numeric dataset with a reference column."""
    np.random.seed(42)
    n = 100
    return pd.DataFrame(
        {
            "sales": np.random.uniform(100, 1000, n),
            "cost": np.random.uniform(50, 500, n),
            "units": np.random.randint(1, 50, n).astype(float),
            "baseline": np.random.uniform(50, 200, n),
            "target": np.random.randn(n),
        }
    )


@pytest.fixture
def data_with_zeros():
    """Dataset where reference column has zeros."""
    return pd.DataFrame(
        {
            "a": [10.0, 20.0, 30.0, 40.0],
            "b": [5.0, 10.0, 15.0, 20.0],
            "ref": [2.0, 0.0, 5.0, 0.0],
        }
    )


# ── Creation and validation ────────────────────────────────────────


class TestStepRelativeFeaturesCreation:

    def test_basic_creation(self):
        step = StepRelativeFeatures(columns=["a", "b"], reference="ref", functions=["ratio"])
        assert step.columns == ["a", "b"]
        assert step.reference == "ref"
        assert step.functions == ["ratio"]
        assert step.drop_original is False

    def test_invalid_function(self):
        with pytest.raises(ValueError, match="Unknown function"):
            StepRelativeFeatures(columns=["a"], reference="ref", functions=["bad"])

    def test_empty_functions(self):
        with pytest.raises(ValueError, match="non-empty list"):
            StepRelativeFeatures(columns=["a"], reference="ref", functions=[])

    def test_fill_value(self):
        step = StepRelativeFeatures(
            columns=["a"],
            reference="ref",
            functions=["ratio"],
            fill_value=-999.0,
        )
        assert step.fill_value == -999.0


# ── Prep ────────────────────────────────────────────────────────────


class TestStepRelativeFeaturesPrep:

    def test_prep_resolves_columns(self, sample_data):
        step = StepRelativeFeatures(
            columns=["sales", "cost"],
            reference="baseline",
            functions=["ratio"],
        )
        prepped = step.prep(sample_data)
        assert prepped._is_prepared
        assert prepped._resolved_columns == ["sales", "cost"]

    def test_prep_missing_reference(self, sample_data):
        step = StepRelativeFeatures(columns=["sales"], reference="missing", functions=["ratio"])
        with pytest.raises(ValueError, match="Reference column 'missing' not found"):
            step.prep(sample_data)

    def test_prep_non_numeric_reference(self):
        data = pd.DataFrame(
            {
                "a": [1.0, 2.0],
                "ref": ["x", "y"],
            }
        )
        step = StepRelativeFeatures(columns=["a"], reference="ref", functions=["ratio"])
        with pytest.raises(ValueError, match="must be numeric"):
            step.prep(data)

    def test_prep_missing_column(self, sample_data):
        step = StepRelativeFeatures(
            columns=["nonexistent"],
            reference="baseline",
            functions=["ratio"],
        )
        with pytest.raises(ValueError, match="Columns not found"):
            step.prep(sample_data)

    def test_prep_non_numeric_column(self):
        data = pd.DataFrame(
            {
                "cat": ["a", "b", "c"],
                "ref": [1.0, 2.0, 3.0],
            }
        )
        step = StepRelativeFeatures(columns=["cat"], reference="ref", functions=["ratio"])
        with pytest.raises(ValueError, match="Non-numeric"):
            step.prep(data)

    def test_prep_reference_excluded_from_columns(self, sample_data):
        """If reference is in columns list, it should be excluded."""
        step = StepRelativeFeatures(
            columns=["sales", "baseline"],
            reference="baseline",
            functions=["ratio"],
        )
        prepped = step.prep(sample_data)
        assert "baseline" not in prepped._resolved_columns

    def test_prep_skip(self, sample_data):
        step = StepRelativeFeatures(
            columns=["sales"],
            reference="baseline",
            functions=["ratio"],
            skip=True,
        )
        prepped = step.prep(sample_data)
        assert not prepped._is_prepared

    def test_prep_selector_callable(self, sample_data):
        from py_recipes.selectors import all_numeric

        step = StepRelativeFeatures(
            columns=all_numeric(),
            reference="baseline",
            functions=["ratio"],
        )
        prepped = step.prep(sample_data)
        assert prepped._is_prepared
        # baseline should be excluded
        assert "baseline" not in prepped._resolved_columns


# ── Bake ────────────────────────────────────────────────────────────


class TestStepRelativeFeaturesBake:

    def test_bake_ratio(self, sample_data):
        step = StepRelativeFeatures(
            columns=["sales"],
            reference="baseline",
            functions=["ratio"],
        )
        prepped = step.prep(sample_data)
        baked = prepped.bake(sample_data)

        expected_col = "sales_ratio_baseline"
        assert expected_col in baked.columns
        expected = sample_data["sales"].values / sample_data["baseline"].values
        np.testing.assert_allclose(baked[expected_col].values, expected, rtol=1e-10)

    def test_bake_difference(self, sample_data):
        step = StepRelativeFeatures(
            columns=["sales"],
            reference="baseline",
            functions=["difference"],
        )
        prepped = step.prep(sample_data)
        baked = prepped.bake(sample_data)

        expected_col = "sales_diff_baseline"
        assert expected_col in baked.columns
        expected = sample_data["sales"].values - sample_data["baseline"].values
        np.testing.assert_allclose(baked[expected_col].values, expected)

    def test_bake_pct_diff(self, sample_data):
        step = StepRelativeFeatures(
            columns=["sales"],
            reference="baseline",
            functions=["pct_diff"],
        )
        prepped = step.prep(sample_data)
        baked = prepped.bake(sample_data)

        expected_col = "sales_pctdiff_baseline"
        assert expected_col in baked.columns
        expected = (sample_data["sales"].values - sample_data["baseline"].values) / sample_data[
            "baseline"
        ].values
        np.testing.assert_allclose(baked[expected_col].values, expected, rtol=1e-10)

    def test_bake_multiple_functions(self, sample_data):
        step = StepRelativeFeatures(
            columns=["sales", "cost"],
            reference="baseline",
            functions=["ratio", "difference", "pct_diff"],
        )
        prepped = step.prep(sample_data)
        baked = prepped.bake(sample_data)

        # 2 columns * 3 functions = 6 new columns
        new_cols = [c for c in baked.columns if c not in sample_data.columns]
        assert len(new_cols) == 6

    def test_bake_division_by_zero(self, data_with_zeros):
        step = StepRelativeFeatures(
            columns=["a", "b"],
            reference="ref",
            functions=["ratio"],
        )
        prepped = step.prep(data_with_zeros)
        baked = prepped.bake(data_with_zeros)

        # Row 0: ref=2 => a/ref = 5.0
        assert baked["a_ratio_ref"].iloc[0] == pytest.approx(5.0)
        # Row 1: ref=0 => fill_value (NaN by default)
        assert np.isnan(baked["a_ratio_ref"].iloc[1])

    def test_bake_division_by_zero_custom_fill(self, data_with_zeros):
        step = StepRelativeFeatures(
            columns=["a"],
            reference="ref",
            functions=["ratio"],
            fill_value=-999.0,
        )
        prepped = step.prep(data_with_zeros)
        baked = prepped.bake(data_with_zeros)

        assert baked["a_ratio_ref"].iloc[1] == pytest.approx(-999.0)

    def test_bake_drop_original(self, sample_data):
        step = StepRelativeFeatures(
            columns=["sales", "cost"],
            reference="baseline",
            functions=["ratio"],
            drop_original=True,
        )
        prepped = step.prep(sample_data)
        baked = prepped.bake(sample_data)

        assert "sales" not in baked.columns
        assert "cost" not in baked.columns
        assert "sales_ratio_baseline" in baked.columns
        assert "cost_ratio_baseline" in baked.columns

    def test_bake_preserves_other_columns(self, sample_data):
        step = StepRelativeFeatures(
            columns=["sales"],
            reference="baseline",
            functions=["ratio"],
        )
        prepped = step.prep(sample_data)
        baked = prepped.bake(sample_data)

        for col in sample_data.columns:
            assert col in baked.columns


# ── Recipe integration ──────────────────────────────────────────────


class TestStepRelativeFeaturesRecipe:

    def test_recipe_integration(self, sample_data):
        rec = recipe().step_relative_features(
            columns=["sales", "cost"],
            reference="baseline",
            functions=["ratio", "difference"],
        )
        prepped = rec.prep(sample_data)
        baked = prepped.bake(sample_data)

        assert "sales_ratio_baseline" in baked.columns
        assert "cost_diff_baseline" in baked.columns
        assert len(baked) == len(sample_data)

    def test_recipe_with_other_steps(self, sample_data):
        rec = (
            recipe()
            .step_relative_features(
                columns=["sales"],
                reference="baseline",
                functions=["ratio"],
            )
            .step_normalize(["sales"])
        )
        prepped = rec.prep(sample_data)
        baked = prepped.bake(sample_data)

        assert "sales_ratio_baseline" in baked.columns
        assert abs(baked["sales"].mean()) < 0.01


# ── Edge cases ──────────────────────────────────────────────────────


class TestStepRelativeFeaturesEdgeCases:

    def test_string_column_arg(self, sample_data):
        """Single string column should work."""
        step = StepRelativeFeatures(
            columns="sales",
            reference="baseline",
            functions=["ratio"],
        )
        prepped = step.prep(sample_data)
        baked = prepped.bake(sample_data)
        assert "sales_ratio_baseline" in baked.columns

    def test_skip_bake(self, sample_data):
        step = StepRelativeFeatures(
            columns=["sales"],
            reference="baseline",
            functions=["ratio"],
            skip=True,
        )
        prepped = step.prep(sample_data)
        baked = prepped.bake(sample_data)

        # No new columns
        assert set(baked.columns) == set(sample_data.columns)

    def test_pct_diff_zero_reference(self, data_with_zeros):
        """Percentage diff should handle zero reference."""
        step = StepRelativeFeatures(
            columns=["a"],
            reference="ref",
            functions=["pct_diff"],
            fill_value=0.0,
        )
        prepped = step.prep(data_with_zeros)
        baked = prepped.bake(data_with_zeros)

        # Row 0: (10-2)/2 = 4.0
        assert baked["a_pctdiff_ref"].iloc[0] == pytest.approx(4.0)
        # Row 1: ref=0 => fill_value=0.0
        assert baked["a_pctdiff_ref"].iloc[1] == pytest.approx(0.0)

    def test_no_columns_after_excluding_reference(self):
        """If all columns equal the reference, raise ValueError."""
        data = pd.DataFrame({"ref": [1.0, 2.0, 3.0]})
        step = StepRelativeFeatures(columns=["ref"], reference="ref", functions=["ratio"])
        with pytest.raises(ValueError, match="No columns resolved"):
            step.prep(data)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
