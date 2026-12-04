"""
Tests for step_quantile_encode() - Quantile-based target encoding for categorical variables.
"""

import pytest
import pandas as pd
import numpy as np
from py_recipes import recipe
from py_recipes.steps.quantile_encode import StepQuantileEncode


@pytest.fixture
def categorical_data():
    """Dataset with categorical predictors and numeric target."""
    np.random.seed(42)
    n = 300

    colors = np.random.choice(["red", "blue", "green", "yellow"], size=n)
    sizes = np.random.choice(["S", "M", "L", "XL"], size=n)

    # Target depends on category
    price = np.where(
        colors == "red",
        np.random.normal(100, 10, n),
        np.where(
            colors == "blue",
            np.random.normal(80, 15, n),
            np.where(
                colors == "green",
                np.random.normal(60, 8, n),
                np.random.normal(40, 20, n),  # yellow - high variance
            ),
        ),
    )

    return pd.DataFrame(
        {"color": colors, "size": sizes, "numeric_feat": np.random.randn(n), "price": price}
    )


@pytest.fixture
def skewed_data():
    """Dataset with skewed target (outlier-heavy)."""
    np.random.seed(123)
    n = 200

    group = np.random.choice(["A", "B", "C"], size=n)
    # Skewed target with outliers
    target = np.where(
        group == "A",
        np.random.exponential(10, n),
        np.where(group == "B", np.random.exponential(50, n), np.random.exponential(100, n)),
    )

    return pd.DataFrame({"group": group, "target": target})


class TestStepQuantileEncodeBasics:
    """Test basic creation and validation."""

    def test_creation_defaults(self):
        """Test step creation with default parameters."""
        step = StepQuantileEncode(outcome="y")
        assert step.outcome == "y"
        assert step.quantile == 0.5
        assert step.smoothing == 1.0
        assert step.handle_unknown == "global"
        assert step.min_samples == 1

    def test_creation_custom_params(self):
        """Test step creation with custom parameters."""
        step = StepQuantileEncode(
            outcome="target",
            quantile=0.75,
            smoothing=5.0,
            handle_unknown="nan",
            min_samples=3,
            columns=["cat1", "cat2"],
        )
        assert step.quantile == 0.75
        assert step.smoothing == 5.0
        assert step.handle_unknown == "nan"
        assert step.min_samples == 3

    def test_invalid_quantile(self):
        """Test validation of quantile parameter."""
        with pytest.raises(ValueError, match="quantile must be in"):
            StepQuantileEncode(outcome="y", quantile=0.0)
        with pytest.raises(ValueError, match="quantile must be in"):
            StepQuantileEncode(outcome="y", quantile=1.0)
        with pytest.raises(ValueError, match="quantile must be in"):
            StepQuantileEncode(outcome="y", quantile=-0.5)

    def test_invalid_smoothing(self):
        """Test validation of smoothing parameter."""
        with pytest.raises(ValueError, match="smoothing must be >= 0"):
            StepQuantileEncode(outcome="y", smoothing=-1.0)

    def test_invalid_handle_unknown(self):
        """Test validation of handle_unknown parameter."""
        with pytest.raises(ValueError, match="handle_unknown must be"):
            StepQuantileEncode(outcome="y", handle_unknown="invalid")

    def test_invalid_min_samples(self):
        """Test validation of min_samples parameter."""
        with pytest.raises(ValueError, match="min_samples must be >= 1"):
            StepQuantileEncode(outcome="y", min_samples=0)


class TestStepQuantileEncodePrep:
    """Test prep() method."""

    def test_prep_basic(self, categorical_data):
        """Test basic prep functionality."""
        step = StepQuantileEncode(outcome="price")
        prepped = step.prep(categorical_data)

        assert prepped._is_prepared
        assert len(prepped._encoding_maps) > 0
        assert "color" in prepped._encoding_maps
        assert "size" in prepped._encoding_maps
        # numeric_feat should NOT be encoded (it's numeric)
        assert "numeric_feat" not in prepped._encoding_maps

    def test_prep_missing_outcome(self, categorical_data):
        """Test error when outcome column not found."""
        step = StepQuantileEncode(outcome="nonexistent")
        with pytest.raises(ValueError, match="Outcome 'nonexistent' not found"):
            step.prep(categorical_data)

    def test_prep_specific_columns(self, categorical_data):
        """Test prep with specific columns."""
        step = StepQuantileEncode(outcome="price", columns=["color"])
        prepped = step.prep(categorical_data)

        assert "color" in prepped._encoding_maps
        assert "size" not in prepped._encoding_maps

    def test_prep_global_quantile(self, categorical_data):
        """Test that global quantile is computed correctly."""
        step = StepQuantileEncode(outcome="price", quantile=0.5)
        prepped = step.prep(categorical_data)

        expected_global = float(categorical_data["price"].quantile(0.5))
        assert abs(prepped._global_quantile - expected_global) < 1e-10

    def test_prep_no_categorical_columns(self):
        """Test error when no categorical columns found."""
        data = pd.DataFrame({"x1": [1.0, 2.0, 3.0], "x2": [4.0, 5.0, 6.0], "y": [7.0, 8.0, 9.0]})
        step = StepQuantileEncode(outcome="y")
        with pytest.raises(ValueError, match="No categorical columns found"):
            step.prep(data)

    def test_prep_smoothing_zero(self, categorical_data):
        """Test prep with no smoothing."""
        step = StepQuantileEncode(outcome="price", smoothing=0.0)
        prepped = step.prep(categorical_data)

        # With smoothing=0, encoding should equal raw category quantile
        for col in prepped._encoding_maps:
            for cat, encoded_val in prepped._encoding_maps[col].items():
                mask = categorical_data[col] == cat
                raw_q = float(categorical_data.loc[mask, "price"].quantile(0.5))
                assert abs(encoded_val - raw_q) < 1e-10

    def test_prep_high_smoothing(self, categorical_data):
        """Test that high smoothing shrinks toward global quantile."""
        step_low = StepQuantileEncode(outcome="price", smoothing=0.0)
        step_high = StepQuantileEncode(outcome="price", smoothing=100.0)

        prepped_low = step_low.prep(categorical_data)
        prepped_high = step_high.prep(categorical_data)

        global_q = prepped_high._global_quantile

        # High smoothing values should be closer to global quantile
        for col in prepped_high._encoding_maps:
            for cat in prepped_high._encoding_maps[col]:
                val_high = prepped_high._encoding_maps[col][cat]
                val_low = prepped_low._encoding_maps[col][cat]
                dist_high = abs(val_high - global_q)
                dist_low = abs(val_low - global_q)
                # High smoothing should be closer to global (or equal if already at global)
                assert dist_high <= dist_low + 1e-10


class TestStepQuantileEncodeBake:
    """Test bake() method."""

    def test_bake_replaces_categories(self, categorical_data):
        """Test that bake replaces categories with numeric values."""
        step = StepQuantileEncode(outcome="price")
        prepped = step.prep(categorical_data)
        baked = prepped.bake(categorical_data)

        # color and size should now be numeric
        assert pd.api.types.is_float_dtype(baked["color"])
        assert pd.api.types.is_float_dtype(baked["size"])
        # numeric_feat should be unchanged
        pd.testing.assert_series_equal(baked["numeric_feat"], categorical_data["numeric_feat"])

    def test_bake_on_new_data(self, categorical_data):
        """Test bake on separate test data."""
        train = categorical_data.iloc[:200]
        test = categorical_data.iloc[200:]

        step = StepQuantileEncode(outcome="price")
        prepped = step.prep(train)
        baked_test = prepped.bake(test)

        assert len(baked_test) == len(test)
        assert pd.api.types.is_float_dtype(baked_test["color"])

    def test_bake_handle_unknown_global(self, categorical_data):
        """Test handle_unknown='global' for unseen categories."""
        step = StepQuantileEncode(outcome="price", handle_unknown="global")
        prepped = step.prep(categorical_data)

        # Create test data with unseen category
        test = pd.DataFrame(
            {
                "color": ["purple", "red"],
                "size": ["S", "XXL"],
                "numeric_feat": [1.0, 2.0],
                "price": [50.0, 60.0],
            }
        )
        baked = prepped.bake(test)

        # 'purple' and 'XXL' should get global quantile
        assert not np.isnan(baked.loc[0, "color"])
        assert abs(baked.loc[0, "color"] - prepped._global_quantile) < 1e-10

    def test_bake_handle_unknown_nan(self, categorical_data):
        """Test handle_unknown='nan' for unseen categories."""
        step = StepQuantileEncode(outcome="price", handle_unknown="nan")
        prepped = step.prep(categorical_data)

        test = pd.DataFrame(
            {"color": ["purple"], "size": ["S"], "numeric_feat": [1.0], "price": [50.0]}
        )
        baked = prepped.bake(test)

        assert np.isnan(baked.loc[0, "color"])

    def test_bake_handle_unknown_raise(self, categorical_data):
        """Test handle_unknown='raise' for unseen categories."""
        step = StepQuantileEncode(outcome="price", handle_unknown="raise")
        prepped = step.prep(categorical_data)

        test = pd.DataFrame(
            {"color": ["purple"], "size": ["S"], "numeric_feat": [1.0], "price": [50.0]}
        )
        with pytest.raises(ValueError, match="Unknown category"):
            prepped.bake(test)

    def test_bake_skip(self, categorical_data):
        """Test that skip=True prevents transformation."""
        step = StepQuantileEncode(outcome="price", skip=True)
        prepped = step.prep(categorical_data)
        baked = prepped.bake(categorical_data)

        # Should be unchanged (copy)
        pd.testing.assert_frame_equal(baked, categorical_data)

    def test_bake_nan_values(self, categorical_data):
        """Test handling of NaN in categorical column."""
        data = categorical_data.copy()
        data.loc[0, "color"] = np.nan

        step = StepQuantileEncode(outcome="price")
        prepped = step.prep(categorical_data)
        baked = prepped.bake(data)

        # NaN input should produce NaN output
        assert np.isnan(baked.loc[0, "color"])


class TestStepQuantileEncodeRecipe:
    """Test recipe integration."""

    def test_recipe_integration(self, categorical_data):
        """Test step_quantile_encode in a recipe."""
        rec = recipe().step_quantile_encode(
            outcome="price", columns=["color", "size"], quantile=0.5
        )
        prepped = rec.prep(categorical_data)
        baked = prepped.bake(categorical_data)

        assert pd.api.types.is_float_dtype(baked["color"])
        assert pd.api.types.is_float_dtype(baked["size"])

    def test_recipe_with_other_steps(self, categorical_data):
        """Test combined with other steps."""
        rec = (
            recipe()
            .step_quantile_encode(outcome="price", columns=["color"])
            .step_normalize(["numeric_feat"])
        )
        prepped = rec.prep(categorical_data)
        baked = prepped.bake(categorical_data)

        assert pd.api.types.is_float_dtype(baked["color"])
        assert len(baked) == len(categorical_data)


class TestStepQuantileEncodeSkewedTarget:
    """Test robustness with skewed targets."""

    def test_median_encoding_robust(self, skewed_data):
        """Test that median encoding is more robust than mean for skewed data."""
        step_median = StepQuantileEncode(outcome="target", quantile=0.5, smoothing=0.0)
        prepped = step_median.prep(skewed_data)
        baked = prepped.bake(skewed_data)

        # Encoded values should be finite
        assert baked["group"].notna().all()
        assert np.isfinite(baked["group"].values).all()

    def test_different_quantiles(self, skewed_data):
        """Test that different quantiles produce different encodings."""
        step_25 = StepQuantileEncode(outcome="target", quantile=0.25, smoothing=0.0)
        step_75 = StepQuantileEncode(outcome="target", quantile=0.75, smoothing=0.0)

        prepped_25 = step_25.prep(skewed_data)
        prepped_75 = step_75.prep(skewed_data)

        # Q75 encodings should be >= Q25 encodings for each category
        for cat in prepped_25._encoding_maps["group"]:
            val_25 = prepped_25._encoding_maps["group"][cat]
            val_75 = prepped_75._encoding_maps["group"][cat]
            assert val_75 >= val_25

    def test_min_samples_threshold(self, categorical_data):
        """Test that categories with few samples fall back to global quantile."""
        # Create data with a rare category
        data = categorical_data.copy()
        data.loc[0, "color"] = "rare_color"

        step = StepQuantileEncode(outcome="price", min_samples=5, smoothing=0.0)
        prepped = step.prep(data)

        # rare_color has only 1 sample, should use global quantile
        assert abs(prepped._encoding_maps["color"]["rare_color"] - prepped._global_quantile) < 1e-10


class TestStepQuantileEncodeAccessors:
    """Test accessor methods."""

    def test_get_encoding_maps(self, categorical_data):
        """Test get_encoding_maps returns correct structure."""
        step = StepQuantileEncode(outcome="price")
        prepped = step.prep(categorical_data)

        maps = prepped.get_encoding_maps()
        assert "color" in maps
        assert isinstance(maps["color"], dict)
        assert "red" in maps["color"]

    def test_get_encoding_maps_before_prep(self):
        """Test error when accessing maps before prep."""
        step = StepQuantileEncode(outcome="y")
        with pytest.raises(ValueError, match="Step must be prepared"):
            step.get_encoding_maps()


class TestStepQuantileEncodeNaNTarget:
    """NaN-target rows must not corrupt min_samples gating or smoothing weight."""

    @pytest.fixture
    def nan_target_data(self):
        return pd.DataFrame(
            {
                "cat": ["a"] * 5 + ["b"] * 5 + ["c"] * 5,
                "y": [np.nan] * 5
                + [10.0, 20.0, 30.0, 40.0, 50.0]
                + [100.0, np.nan, np.nan, np.nan, np.nan],
            }
        )

    def test_all_nan_category_falls_back_to_global(self, nan_target_data):
        """A category whose target is entirely NaN must fall back to the
        global quantile, not compute NaN from an empty quantile()."""
        step = StepQuantileEncode(outcome="y", columns=["cat"], min_samples=1)
        prepped = step.prep(nan_target_data)

        global_q = float(nan_target_data["y"].quantile(0.5))
        assert not np.isnan(prepped._encoding_maps["cat"]["a"])
        assert prepped._encoding_maps["cat"]["a"] == pytest.approx(global_q)

        baked = prepped.bake(nan_target_data)
        assert not baked.loc[nan_target_data["cat"] == "a", "cat"].isna().any()

    def test_partial_nan_category_weight_uses_real_sample_count(self, nan_target_data):
        """The smoothing weight n must reflect only non-NaN target rows,
        not the raw (NaN-inflated) row count."""
        smoothing = 5.0
        step = StepQuantileEncode(outcome="y", columns=["cat"], min_samples=1, smoothing=smoothing)
        prepped = step.prep(nan_target_data)

        global_q = float(nan_target_data["y"].quantile(0.5))
        # Category 'c' has exactly 1 real value (100.0) among 5 rows.
        n_real = 1
        cat_q = 100.0
        expected = (n_real * cat_q + smoothing * global_q) / (n_real + smoothing)

        assert prepped._encoding_maps["cat"]["c"] == pytest.approx(expected)

    def test_all_nan_category_respects_min_samples_gate(self, nan_target_data):
        """min_samples must be compared against the real (non-NaN) sample
        count, not the raw row count -- a category with 1 real value and
        min_samples=2 must still fall back to global, even though it has
        5 raw rows."""
        step = StepQuantileEncode(outcome="y", columns=["cat"], min_samples=2)
        prepped = step.prep(nan_target_data)

        global_q = float(nan_target_data["y"].quantile(0.5))
        # Category 'c' has only 1 real value (< min_samples=2) despite 5 raw rows.
        assert prepped._encoding_maps["cat"]["c"] == pytest.approx(global_q)
        # Category 'b' has 5 real values (>= min_samples=2), so it should NOT fall back.
        assert prepped._encoding_maps["cat"]["b"] != pytest.approx(global_q)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
