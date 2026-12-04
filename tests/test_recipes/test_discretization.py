"""
Tests for discretization preprocessing steps
"""

import pytest
import pandas as pd
import numpy as np
from py_recipes.recipe import recipe


class TestStepPercentile:
    """Test step_percentile functionality"""

    @pytest.fixture
    def numeric_data(self):
        """Create numeric data for percentile testing"""
        np.random.seed(42)
        return pd.DataFrame(
            {
                "value1": np.arange(1, 101),  # 1-100
                "value2": np.random.randn(100) * 10 + 50,
                "category": ["A", "B"] * 50,
            }
        )

    def test_percentile_basic(self, numeric_data):
        """Test basic percentile conversion"""
        rec = recipe().step_percentile(columns=["value1"])
        rec_fit = rec.prep(numeric_data)
        transformed = rec_fit.bake(numeric_data)

        # Check that values are in 0-100 range
        assert transformed["value1"].min() >= 0
        assert transformed["value1"].max() <= 100

        # Check that lowest value becomes 0 and highest becomes 100
        assert transformed.loc[0, "value1"] in [0, 1]  # First value (1) should be near 0
        assert transformed.loc[99, "value1"] in [99, 100]  # Last value (100) should be 100

    def test_percentile_auto_detect(self, numeric_data):
        """Test percentile with auto-detection of numeric columns"""
        rec = recipe().step_percentile()
        rec_fit = rec.prep(numeric_data)
        transformed = rec_fit.bake(numeric_data)

        # Should transform numeric columns only
        assert transformed["value1"].dtype in [np.int32, np.int64]
        assert transformed["value2"].dtype in [np.int32, np.int64]

        # Category column should be unchanged
        assert transformed["category"].tolist() == numeric_data["category"].tolist()

    def test_percentile_integer_output(self, numeric_data):
        """Test that percentiles are integers by default"""
        rec = recipe().step_percentile(columns=["value1"])
        rec_fit = rec.prep(numeric_data)
        transformed = rec_fit.bake(numeric_data)

        # Should be integer type
        assert transformed["value1"].dtype in [np.int32, np.int64]

    def test_percentile_float_output(self, numeric_data):
        """Test percentiles as float values"""
        rec = recipe().step_percentile(columns=["value1"], as_integer=False)
        rec_fit = rec.prep(numeric_data)
        transformed = rec_fit.bake(numeric_data)

        # Should be float type
        assert transformed["value1"].dtype == np.float64

    def test_percentile_num_breaks(self, numeric_data):
        """Test custom number of percentile breaks"""
        rec = recipe().step_percentile(columns=["value1"], num_breaks=10)
        rec_fit = rec.prep(numeric_data)
        transformed = rec_fit.bake(numeric_data)

        # With num_breaks=10, values should be 0-10
        assert transformed["value1"].min() >= 0
        assert transformed["value1"].max() <= 10

    def test_percentile_new_data(self, numeric_data):
        """Test applying percentile to new data"""
        train = numeric_data[:50]
        test = pd.DataFrame(
            {
                "value1": [5, 25, 75, 95],
                "value2": [40, 50, 60, 70],
                "category": ["A", "B", "A", "B"],
            }
        )

        rec = recipe().step_percentile(columns=["value1"])
        rec_fit = rec.prep(train)
        test_transformed = rec_fit.bake(test)

        # Values should be percentile ranks based on training data
        assert test_transformed["value1"].min() >= 0
        assert test_transformed["value1"].max() <= 100

    def test_percentile_preserves_shape(self, numeric_data):
        """Test percentile preserves data shape"""
        rec = recipe().step_percentile(columns=["value1"])
        rec_fit = rec.prep(numeric_data)
        transformed = rec_fit.bake(numeric_data)

        assert transformed.shape == numeric_data.shape
        assert list(transformed.columns) == list(numeric_data.columns)

    def test_percentile_order_preserved(self, numeric_data):
        """Test that relative order is preserved"""
        rec = recipe().step_percentile(columns=["value1"])
        rec_fit = rec.prep(numeric_data)
        transformed = rec_fit.bake(numeric_data)

        # Check that order is preserved
        for i in range(len(transformed) - 1):
            assert transformed.loc[i, "value1"] <= transformed.loc[i + 1, "value1"]

    def test_percentile_identical_values(self):
        """Test percentile with identical values"""
        data = pd.DataFrame({"value": [10, 10, 10, 10, 10]})

        rec = recipe().step_percentile(columns=["value"])
        rec_fit = rec.prep(data)
        transformed = rec_fit.bake(data)

        # All values should map to same percentile
        assert len(transformed["value"].unique()) <= 2  # Might be 0 or 1 due to binning

    def test_percentile_edge_values(self):
        """Test percentile with edge case values"""
        data = pd.DataFrame({"value": [0, 0.5, 1]})

        rec = recipe().step_percentile(columns=["value"])
        rec_fit = rec.prep(data)
        transformed = rec_fit.bake(data)

        # Should handle edge values correctly
        # With 3 values, expect min > 0 and max = 100
        assert transformed["value"].min() >= 0
        assert transformed["value"].max() <= 100
        # Values should be ordered
        assert transformed["value"].iloc[0] < transformed["value"].iloc[2]

    def test_percentile_nan_stays_nan(self):
        """A NaN input must stay NaN after percentile binning, not silently
        become the top percentile bin (searchsorted sorts NaN as greater
        than every finite break)."""
        data = pd.DataFrame({"x": [1.0, 5.0, np.nan, 10.0]})

        # as_integer=True (default) path
        rec_int = recipe().step_percentile(columns=["x"])
        transformed_int = rec_int.prep(data).bake(data)
        assert pd.isna(transformed_int.loc[2, "x"])
        assert not transformed_int.loc[[0, 1, 3], "x"].isna().any()

        # as_integer=False path
        rec_float = recipe().step_percentile(columns=["x"], as_integer=False)
        transformed_float = rec_float.prep(data).bake(data)
        assert pd.isna(transformed_float.loc[2, "x"])
        assert not transformed_float.loc[[0, 1, 3], "x"].isna().any()


class TestStepDiscretizeConstantColumn:
    """Regression tests for step_discretize on a constant numeric column.

    method='width' computes edges via np.linspace(min, max, num_breaks + 1);
    for a constant column min == max so every edge collides. n_bins/labels
    in bake() were sized off that un-deduplicated edges array while
    pd.cut(..., duplicates='drop') silently collapsed the duplicate edges
    at cut time, so pandas raised "Bin labels must be one fewer than the
    number of bin edges" and crashed recipe.prep()/bake() outright.

    prep() now detects a constant (<=1 unique value) column up front and
    builds a single bracketing bin edge pair around it (regardless of
    method), emitting a UserWarning instead of crashing or silently
    producing all-NaN output.
    """

    def test_width_method_constant_column_does_not_raise(self):
        """method='width' on an all-identical column must not raise ValueError."""
        df = pd.DataFrame({"x": [5.0] * 10})

        rec = recipe().step_discretize(["x"], num_breaks=4, method="width")
        # Previously raised: ValueError: Bin labels must be one fewer than
        # the number of bin edges
        with pytest.warns(UserWarning, match="single bin"):
            fitted = rec.prep(df)
        baked = fitted.bake(df)

        assert baked.shape == df.shape
        # Every row collapses to one real bin label, not NaN.
        assert baked["x"].isna().sum() == 0
        assert (baked["x"] == "bin_1").all()

    def test_width_method_constant_column_matches_quantile_behavior(self):
        """'width' and 'quantile' should behave identically on a constant column."""
        df = pd.DataFrame({"x": [5.0] * 10})

        with pytest.warns(UserWarning):
            width_out = (
                recipe().step_discretize(["x"], num_breaks=4, method="width").prep(df).bake(df)
            )
        with pytest.warns(UserWarning):
            quantile_out = (
                recipe().step_discretize(["x"], num_breaks=4, method="quantile").prep(df).bake(df)
            )

        pd.testing.assert_series_equal(width_out["x"], quantile_out["x"], check_names=False)

    def test_width_method_non_constant_column_still_bins_correctly(self):
        """Fix must not regress normal equal-width binning on varying data."""
        df = pd.DataFrame({"x": np.arange(20, dtype=float)})

        rec = recipe().step_discretize(["x"], num_breaks=4, method="width")
        baked = rec.prep(df).bake(df)

        counts = baked["x"].value_counts()
        assert set(counts.index) == {"bin_1", "bin_2", "bin_3", "bin_4"}
        assert counts.sum() == 20
