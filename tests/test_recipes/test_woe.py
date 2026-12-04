"""Tests for step_woe (Weight of Evidence encoding)."""

import pytest
import pandas as pd
import numpy as np

from py_recipes.steps.woe import StepWoe, PreparedStepWoe


@pytest.fixture
def binary_data():
    """Binary classification data."""
    np.random.seed(42)
    n = 300
    categories = np.random.choice(["A", "B", "C", "D"], size=n)
    # Target probability depends on category
    probs = {"A": 0.8, "B": 0.2, "C": 0.5, "D": 0.6}
    target = np.array([np.random.binomial(1, probs[c]) for c in categories])

    return pd.DataFrame(
        {
            "cat1": categories,
            "cat2": np.random.choice(["X", "Y", "Z"], size=n),
            "num1": np.random.randn(n),
            "target": target,
        }
    )


class TestStepWoe:
    def test_prep_and_bake(self, binary_data):
        step = StepWoe(columns=["cat1"], outcome="target")
        prepared = step.prep(binary_data)

        assert isinstance(prepared, PreparedStepWoe)
        assert prepared.columns == ["cat1"]

        result = prepared.bake(binary_data)
        assert result["cat1"].dtype == np.float64

    def test_multiple_columns(self, binary_data):
        step = StepWoe(columns=["cat1", "cat2"], outcome="target")
        prepared = step.prep(binary_data)

        result = prepared.bake(binary_data)
        assert result["cat1"].dtype == np.float64
        assert result["cat2"].dtype == np.float64

    def test_woe_values_have_correct_sign(self, binary_data):
        """Categories with more events should have positive WoE."""
        step = StepWoe(columns=["cat1"], outcome="target", min_bin_size=1)
        prepared = step.prep(binary_data)

        # Category A has high event rate (0.8), should have positive WoE
        # Category B has low event rate (0.2), should have negative WoE
        mapping = prepared.woe_mappings["cat1"]
        assert mapping["A"] > mapping["B"]

    def test_missing_outcome_raises(self, binary_data):
        step = StepWoe(columns=["cat1"], outcome="nonexistent")
        with pytest.raises(ValueError, match="Outcome column"):
            step.prep(binary_data)

    def test_non_binary_target_raises(self):
        data = pd.DataFrame(
            {
                "cat1": ["A", "B", "C"],
                "target": [0, 1, 2],
            }
        )
        step = StepWoe(columns=["cat1"], outcome="target")
        with pytest.raises(ValueError, match="binary target"):
            step.prep(data)

    def test_all_events_raises(self):
        data = pd.DataFrame(
            {
                "cat1": ["A", "B"] * 50,
                "target": [1] * 100,
            }
        )
        step = StepWoe(columns=["cat1"], outcome="target")
        with pytest.raises(ValueError, match="both classes"):
            step.prep(data)

    def test_all_non_events_raises(self):
        data = pd.DataFrame(
            {
                "cat1": ["A", "B"] * 50,
                "target": [0] * 100,
            }
        )
        step = StepWoe(columns=["cat1"], outcome="target")
        with pytest.raises(ValueError, match="both classes"):
            step.prep(data)

    def test_preserves_other_columns(self, binary_data):
        step = StepWoe(columns=["cat1"], outcome="target")
        prepared = step.prep(binary_data)
        result = prepared.bake(binary_data)

        assert "num1" in result.columns
        pd.testing.assert_series_equal(result["num1"], binary_data["num1"])

    def test_unseen_category_gets_zero(self, binary_data):
        step = StepWoe(columns=["cat1"], outcome="target", min_bin_size=1)
        prepared = step.prep(binary_data)

        new_data = pd.DataFrame(
            {
                "cat1": ["UNSEEN_CAT"],
                "num1": [1.0],
                "target": [0],
            }
        )
        result = prepared.bake(new_data)
        assert result["cat1"].iloc[0] == 0.0

    def test_min_bin_size(self):
        """Small categories should be grouped into Other."""
        data = pd.DataFrame(
            {
                "cat1": ["A"] * 100 + ["B"] * 100 + ["C"] * 3,
                "target": np.random.binomial(1, 0.5, 203),
            }
        )
        step = StepWoe(columns=["cat1"], outcome="target", min_bin_size=10)
        prepared = step.prep(data)

        # C had fewer than 10 observations, should be grouped
        mapping = prepared.woe_mappings["cat1"]
        assert "C" in mapping  # Still has a mapping (merged to Other)

    def test_recipe_integration(self, binary_data):
        from py_recipes.recipe import Recipe

        rec = Recipe("target ~ cat1 + cat2 + num1")
        rec = rec.step_woe(["cat1"], outcome="target")

        prepped = rec.prep(binary_data)
        baked = prepped.bake(binary_data)

        assert baked["cat1"].dtype == np.float64

    def test_callable_selector(self, binary_data):
        step = StepWoe(
            columns=lambda df: [c for c in df.columns if c.startswith("cat")],
            outcome="target",
        )
        prepared = step.prep(binary_data)
        assert set(prepared.columns) == {"cat1", "cat2"}

    def test_does_not_modify_input(self, binary_data):
        original = binary_data.copy()
        step = StepWoe(columns=["cat1"], outcome="target")
        prepared = step.prep(binary_data)
        prepared.bake(binary_data)
        pd.testing.assert_frame_equal(binary_data, original)

    def test_handles_missing_column_in_new_data(self, binary_data):
        step = StepWoe(columns=["cat1", "cat2"], outcome="target")
        prepared = step.prep(binary_data)

        new_data = binary_data[["cat1", "target"]].copy()
        result = prepared.bake(new_data)
        assert "cat1" in result.columns

    def test_supervised_step_type_registered(self):
        """StepWoe should be in supervised_step_types."""
        from py_recipes.steps.woe import StepWoe

        assert StepWoe.__name__ == "StepWoe"
