"""Tests for step_target_encode."""

import pytest
import pandas as pd
import numpy as np

from py_recipes.steps.target_encode import StepTargetEncode, PreparedStepTargetEncode


@pytest.fixture
def cat_data():
    """Categorical data with numeric target."""
    np.random.seed(42)
    n = 200
    categories = np.random.choice(["A", "B", "C", "D"], size=n)
    # Target correlated with category
    target = np.where(categories == "A", 10, np.where(categories == "B", 20, 30))
    target = target + np.random.randn(n) * 2
    return pd.DataFrame(
        {
            "cat1": categories,
            "cat2": np.random.choice(["X", "Y"], size=n),
            "num1": np.random.randn(n),
            "y": target,
        }
    )


class TestStepTargetEncode:
    def test_prep_and_bake(self, cat_data):
        step = StepTargetEncode(columns=["cat1"], outcome="y")
        prepared = step.prep(cat_data)

        assert isinstance(prepared, PreparedStepTargetEncode)
        assert prepared.columns == ["cat1"]

        result = prepared.bake(cat_data)
        assert result["cat1"].dtype in [np.float64, np.float32]

    def test_multiple_columns(self, cat_data):
        step = StepTargetEncode(columns=["cat1", "cat2"], outcome="y")
        prepared = step.prep(cat_data)

        result = prepared.bake(cat_data)
        assert result["cat1"].dtype in [np.float64, np.float32]
        assert result["cat2"].dtype in [np.float64, np.float32]

    def test_missing_outcome_raises(self, cat_data):
        step = StepTargetEncode(columns=["cat1"], outcome="nonexistent")
        with pytest.raises(ValueError, match="Outcome column"):
            step.prep(cat_data)

    def test_preserves_other_columns(self, cat_data):
        step = StepTargetEncode(columns=["cat1"], outcome="y")
        prepared = step.prep(cat_data)
        result = prepared.bake(cat_data)

        assert "num1" in result.columns
        assert "y" in result.columns
        pd.testing.assert_series_equal(result["num1"], cat_data["num1"])

    def test_new_data_transform(self, cat_data):
        step = StepTargetEncode(columns=["cat1"], outcome="y")
        prepared = step.prep(cat_data)

        new_data = pd.DataFrame(
            {
                "cat1": ["A", "B", "C"],
                "num1": [1.0, 2.0, 3.0],
                "y": [10.0, 20.0, 30.0],
            }
        )
        result = prepared.bake(new_data)
        assert result["cat1"].dtype in [np.float64, np.float32]
        assert len(result) == 3

    def test_handles_missing_column_in_new_data(self, cat_data):
        step = StepTargetEncode(columns=["cat1", "cat2"], outcome="y")
        prepared = step.prep(cat_data)

        new_data = pd.DataFrame(
            {
                "cat1": ["A", "B"],
                "y": [10.0, 20.0],
            }
        )
        result = prepared.bake(new_data)
        assert "cat1" in result.columns

    def test_empty_columns(self, cat_data):
        step = StepTargetEncode(columns=[], outcome="y")
        prepared = step.prep(cat_data)
        result = prepared.bake(cat_data)
        pd.testing.assert_frame_equal(result, cat_data)

    def test_recipe_integration(self, cat_data):
        from py_recipes.recipe import Recipe

        rec = Recipe("y ~ cat1 + cat2 + num1")
        rec = rec.step_target_encode(["cat1"], outcome="y")

        prepped = rec.prep(cat_data)
        baked = prepped.bake(cat_data)

        assert baked["cat1"].dtype in [np.float64, np.float32]

    def test_smooth_parameter(self, cat_data):
        step = StepTargetEncode(columns=["cat1"], outcome="y", smooth=1.0)
        prepared = step.prep(cat_data)
        result = prepared.bake(cat_data)
        assert result["cat1"].dtype in [np.float64, np.float32]

    def test_encoded_values_differ_by_category(self, cat_data):
        step = StepTargetEncode(columns=["cat1"], outcome="y")
        prepared = step.prep(cat_data)
        result = prepared.bake(cat_data)

        # Different categories should have different encoded values
        mean_by_cat = result.groupby(cat_data["cat1"])["cat1"].mean()
        assert mean_by_cat.nunique() > 1

    def test_callable_selector(self, cat_data):
        step = StepTargetEncode(
            columns=lambda df: [c for c in df.columns if c.startswith("cat")],
            outcome="y",
        )
        prepared = step.prep(cat_data)
        assert set(prepared.columns) == {"cat1", "cat2"}

    def test_string_column(self, cat_data):
        step = StepTargetEncode(columns="cat1", outcome="y")
        prepared = step.prep(cat_data)
        assert prepared.columns == ["cat1"]

    def test_does_not_modify_input(self, cat_data):
        original = cat_data.copy()
        step = StepTargetEncode(columns=["cat1"], outcome="y")
        prepared = step.prep(cat_data)
        prepared.bake(cat_data)
        pd.testing.assert_frame_equal(cat_data, original)

    def test_nan_in_categories(self, cat_data):
        cat_data_with_nan = cat_data.copy()
        cat_data_with_nan.loc[:5, "cat1"] = np.nan

        step = StepTargetEncode(columns=["cat1"], outcome="y")
        prepared = step.prep(cat_data_with_nan)
        result = prepared.bake(cat_data_with_nan)
        assert len(result) == len(cat_data_with_nan)
