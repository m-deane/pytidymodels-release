"""
Tests for step_discretize out-of-bounds value handling.

Verifies that test-set values outside training bin edges are clamped to the
nearest edge bin rather than producing NaN labels.
"""

import pytest
import pandas as pd
import numpy as np
from py_recipes.recipe import recipe


class TestDiscretizeOutOfBounds:
    """Test that step_discretize clamps OOB values to edge bins."""

    @pytest.fixture
    def train_data(self):
        """Training data with values in [10, 100] range."""
        return pd.DataFrame({"price": np.linspace(10, 100, 50), "other": range(50)})

    @pytest.fixture
    def test_data_oob(self):
        """Test data with values outside [10, 100] training range."""
        return pd.DataFrame(
            {"price": [5.0, 50.0, 150.0], "other": [1, 2, 3]}  # below, within, above
        )

    def test_oob_values_not_nan(self, train_data, test_data_oob):
        """OOB values should NOT produce NaN bin labels."""
        rec = recipe().step_discretize(columns=["price"], num_breaks=4)
        fitted = rec.prep(train_data)
        baked = fitted.bake(test_data_oob)

        assert (
            baked["price"].isna().sum() == 0
        ), f"Got NaN bins for OOB values: {baked['price'].tolist()}"

    def test_oob_below_gets_first_bin(self, train_data, test_data_oob):
        """Values below lowest edge should get the first bin label."""
        rec = recipe().step_discretize(columns=["price"], num_breaks=4)
        fitted = rec.prep(train_data)
        baked = fitted.bake(test_data_oob)

        # Value 5.0 is below training min of 10 -> should get bin_1
        assert baked["price"].iloc[0] == "bin_1"

    def test_oob_above_gets_last_bin(self, train_data, test_data_oob):
        """Values above highest edge should get the last bin label."""
        rec = recipe().step_discretize(columns=["price"], num_breaks=4)
        fitted = rec.prep(train_data)
        baked = fitted.bake(test_data_oob)

        # Value 150.0 is above training max of 100 -> should get bin_4
        assert baked["price"].iloc[2] == "bin_4"

    def test_within_range_unchanged(self, train_data, test_data_oob):
        """Values within training range should still get correct bins."""
        rec = recipe().step_discretize(columns=["price"], num_breaks=4)
        fitted = rec.prep(train_data)
        baked = fitted.bake(test_data_oob)

        # Value 50.0 is in middle of training range -> should get a valid bin
        mid_bin = baked["price"].iloc[1]
        assert mid_bin in ["bin_1", "bin_2", "bin_3", "bin_4"]

    def test_oob_with_custom_labels(self, train_data, test_data_oob):
        """OOB clamping should also work with custom labels."""
        rec = recipe().step_discretize(
            columns=["price"], num_breaks=3, labels=["low", "medium", "high"]
        )
        fitted = rec.prep(train_data)
        baked = fitted.bake(test_data_oob)

        assert baked["price"].isna().sum() == 0
        assert baked["price"].iloc[0] == "low"
        assert baked["price"].iloc[2] == "high"

    def test_oob_with_width_method(self, train_data, test_data_oob):
        """OOB clamping should work with width binning method too."""
        rec = recipe().step_discretize(columns=["price"], num_breaks=4, method="width")
        fitted = rec.prep(train_data)
        baked = fitted.bake(test_data_oob)

        assert baked["price"].isna().sum() == 0
