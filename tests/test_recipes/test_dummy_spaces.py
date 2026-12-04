"""
Tests for step_dummy handling of categorical values with spaces.

Verifies that one-hot encoded column names replace spaces with underscores
so that formulaic can parse them without errors.
"""

import pytest
import pandas as pd
import numpy as np
from py_recipes.recipe import recipe


class TestDummySpacesInValues:
    """Test that step_dummy sanitizes spaces in generated column names."""

    @pytest.fixture
    def data_with_spaces(self):
        """Data with categorical values that contain spaces."""
        return pd.DataFrame(
            {
                "country": [
                    "United Kingdom",
                    "Russian Federation",
                    "United Kingdom",
                    "Russian Federation",
                    "United Kingdom",
                ],
                "value": [10.0, 20.0, 30.0, 40.0, 50.0],
            }
        )

    def test_dummy_replaces_spaces_in_column_names(self, data_with_spaces):
        """Column names from one-hot encoding should not contain spaces."""
        rec = recipe().step_dummy(["country"])
        fitted = rec.prep(data_with_spaces)
        baked = fitted.bake(data_with_spaces)

        # No column name should contain spaces
        for col in baked.columns:
            assert " " not in col, f"Column name '{col}' contains a space"

        # Should have underscores instead
        assert "country_United_Kingdom" in baked.columns
        assert "country_Russian_Federation" in baked.columns

    def test_dummy_spaces_values_correct(self, data_with_spaces):
        """One-hot encoded values should be correct after name sanitization."""
        rec = recipe().step_dummy(["country"])
        fitted = rec.prep(data_with_spaces)
        baked = fitted.bake(data_with_spaces)

        # UK rows should have 1 for UK column, 0 for RF column
        uk_mask = data_with_spaces["country"] == "United Kingdom"
        assert (baked.loc[uk_mask, "country_United_Kingdom"] == 1.0).all()
        assert (baked.loc[uk_mask, "country_Russian_Federation"] == 0.0).all()

    def test_dummy_spaces_new_data(self, data_with_spaces):
        """Baking new data should also produce sanitized column names."""
        train = data_with_spaces.iloc[:3]
        test = data_with_spaces.iloc[3:]

        rec = recipe().step_dummy(["country"])
        fitted = rec.prep(train)
        baked_test = fitted.bake(test)

        for col in baked_test.columns:
            assert " " not in col, f"Column name '{col}' contains a space"

    def test_dummy_no_spaces_unchanged(self):
        """Categories without spaces should work as before."""
        data = pd.DataFrame(
            {"color": ["red", "blue", "green", "red", "blue"], "value": [1.0, 2.0, 3.0, 4.0, 5.0]}
        )
        rec = recipe().step_dummy(["color"])
        fitted = rec.prep(data)
        baked = fitted.bake(data)

        assert "color_red" in baked.columns
        assert "color_blue" in baked.columns
        assert "color_green" in baked.columns

    def test_dummy_multiple_spaces_in_value(self):
        """Values with multiple consecutive spaces should be sanitized."""
        data = pd.DataFrame(
            {"region": ["New  York  City", "San Francisco", "Los Angeles"], "val": [1.0, 2.0, 3.0]}
        )
        rec = recipe().step_dummy(["region"])
        fitted = rec.prep(data)
        baked = fitted.bake(data)

        for col in baked.columns:
            assert " " not in col, f"Column name '{col}' contains a space"
