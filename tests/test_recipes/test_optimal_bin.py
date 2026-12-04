"""
Tests for step_optimal_bin() - Supervised optimal binning with monotonicity constraints.
"""

import pytest
import pandas as pd
import numpy as np
from py_recipes import recipe
from py_recipes.steps.optimal_bin import StepOptimalBin


@pytest.fixture
def linear_data():
    """Dataset with clear linear relationship."""
    np.random.seed(42)
    n = 300
    x1 = np.random.uniform(0, 100, n)
    x2 = np.random.uniform(-10, 10, n)
    y = 2 * x1 + 3 * x2 + np.random.randn(n) * 5
    return pd.DataFrame({"x1": x1, "x2": x2, "target": y})


@pytest.fixture
def threshold_data():
    """Dataset with threshold relationships."""
    np.random.seed(42)
    n = 400
    x1 = np.random.uniform(0, 100, n)
    x2 = np.random.uniform(0, 50, n)
    # Step function at x1=30 and x1=70
    y = (
        10 * (x1 > 30).astype(float)
        + 20 * (x1 > 70).astype(float)
        + 0.5 * x2
        + np.random.randn(n) * 2
    )
    return pd.DataFrame({"x1": x1, "x2": x2, "target": y})


class TestStepOptimalBinBasics:
    """Test basic creation and validation."""

    def test_creation_defaults(self):
        """Test step creation with default parameters."""
        step = StepOptimalBin(outcome="y")
        assert step.outcome == "y"
        assert step.max_n_bins == 5
        assert step.min_bin_size == 0.05
        assert step.monotonic_trend is None
        assert step.strategy == "cart"
        assert step.output_type == "bin_index"

    def test_creation_custom(self):
        """Test step creation with custom parameters."""
        step = StepOptimalBin(
            outcome="target",
            max_n_bins=10,
            min_bin_size=0.1,
            monotonic_trend="auto",
            strategy="quantile",
            output_type="bin_mean",
        )
        assert step.max_n_bins == 10
        assert step.min_bin_size == 0.1
        assert step.monotonic_trend == "auto"
        assert step.strategy == "quantile"
        assert step.output_type == "bin_mean"

    def test_invalid_max_n_bins(self):
        """Test validation of max_n_bins."""
        with pytest.raises(ValueError, match="max_n_bins must be >= 2"):
            StepOptimalBin(outcome="y", max_n_bins=1)

    def test_invalid_min_bin_size(self):
        """Test validation of min_bin_size."""
        with pytest.raises(ValueError, match="min_bin_size must be in"):
            StepOptimalBin(outcome="y", min_bin_size=0.0)
        with pytest.raises(ValueError, match="min_bin_size must be in"):
            StepOptimalBin(outcome="y", min_bin_size=0.5)

    def test_invalid_strategy(self):
        """Test validation of strategy."""
        with pytest.raises(ValueError, match="strategy must be one of"):
            StepOptimalBin(outcome="y", strategy="invalid")

    def test_invalid_output_type(self):
        """Test validation of output_type."""
        with pytest.raises(ValueError, match="output_type must be one of"):
            StepOptimalBin(outcome="y", output_type="invalid")

    def test_invalid_monotonic_trend(self):
        """Test validation of monotonic_trend."""
        with pytest.raises(ValueError, match="monotonic_trend must be one of"):
            StepOptimalBin(outcome="y", monotonic_trend="invalid")


class TestStepOptimalBinPrep:
    """Test prep() method."""

    def test_prep_basic(self, linear_data):
        """Test basic prep functionality."""
        step = StepOptimalBin(outcome="target")
        prepped = step.prep(linear_data)

        assert prepped._is_prepared
        assert "x1" in prepped._bin_edges
        assert "x2" in prepped._bin_edges
        assert len(prepped._bin_edges["x1"]) >= 2  # At least [-inf, inf]

    def test_prep_missing_outcome(self, linear_data):
        """Test error when outcome not found."""
        step = StepOptimalBin(outcome="missing")
        with pytest.raises(ValueError, match="Outcome 'missing' not found"):
            step.prep(linear_data)

    def test_prep_specific_columns(self, linear_data):
        """Test prep with specific columns."""
        step = StepOptimalBin(outcome="target", columns=["x1"])
        prepped = step.prep(linear_data)

        assert "x1" in prepped._bin_edges
        assert "x2" not in prepped._bin_edges

    def test_prep_cart_strategy(self, threshold_data):
        """Test CART binning strategy finds meaningful splits."""
        step = StepOptimalBin(outcome="target", columns=["x1"], strategy="cart", max_n_bins=5)
        prepped = step.prep(threshold_data)

        edges = prepped._bin_edges["x1"]
        # Should find splits near 30 and 70
        internal_edges = edges[1:-1]  # Remove -inf and inf
        assert len(internal_edges) >= 1

    def test_prep_quantile_strategy(self, linear_data):
        """Test quantile binning strategy."""
        step = StepOptimalBin(outcome="target", columns=["x1"], strategy="quantile", max_n_bins=4)
        prepped = step.prep(linear_data)

        edges = prepped._bin_edges["x1"]
        assert len(edges) >= 2

    def test_prep_uniform_strategy(self, linear_data):
        """Test uniform binning strategy."""
        step = StepOptimalBin(outcome="target", columns=["x1"], strategy="uniform", max_n_bins=3)
        prepped = step.prep(linear_data)

        edges = prepped._bin_edges["x1"]
        assert len(edges) >= 2

    def test_prep_no_numeric_columns(self):
        """Test error when no numeric columns available."""
        data = pd.DataFrame({"cat": ["A", "B", "C"], "target": [1.0, 2.0, 3.0]})
        step = StepOptimalBin(outcome="target")
        with pytest.raises(ValueError, match="No numeric columns found"):
            step.prep(data)

    def test_prep_stores_bin_stats(self, linear_data):
        """Test that prep stores bin statistics."""
        step = StepOptimalBin(outcome="target", columns=["x1"])
        prepped = step.prep(linear_data)

        stats = prepped._bin_stats["x1"]
        assert len(stats) > 0
        for s in stats:
            assert "mean" in s
            assert "count" in s
            assert "lower" in s
            assert "upper" in s


class TestStepOptimalBinBake:
    """Test bake() method."""

    def test_bake_bin_index(self, linear_data):
        """Test bin_index output type."""
        step = StepOptimalBin(
            outcome="target", columns=["x1"], output_type="bin_index", max_n_bins=3
        )
        prepped = step.prep(linear_data)
        baked = prepped.bake(linear_data)

        # Should have integer-like values
        unique_vals = baked["x1"].dropna().unique()
        assert all(v == int(v) for v in unique_vals)

    def test_bake_bin_mean(self, linear_data):
        """Test bin_mean output type."""
        step = StepOptimalBin(
            outcome="target", columns=["x1"], output_type="bin_mean", max_n_bins=3
        )
        prepped = step.prep(linear_data)
        baked = prepped.bake(linear_data)

        # Should have continuous values (mean target per bin)
        assert pd.api.types.is_float_dtype(baked["x1"])
        # Number of unique values should equal number of bins
        n_unique = baked["x1"].nunique()
        n_bins = len(prepped._bin_stats["x1"])
        assert n_unique <= n_bins

    def test_bake_woe(self, linear_data):
        """Test WoE output type."""
        step = StepOptimalBin(outcome="target", columns=["x1"], output_type="woe", max_n_bins=3)
        prepped = step.prep(linear_data)
        baked = prepped.bake(linear_data)

        # WoE should have positive and/or negative values
        assert pd.api.types.is_float_dtype(baked["x1"])

    def test_bake_boundaries(self, linear_data):
        """Test boundaries (one-hot) output type."""
        step = StepOptimalBin(
            outcome="target", columns=["x1"], output_type="boundaries", max_n_bins=3
        )
        prepped = step.prep(linear_data)
        baked = prepped.bake(linear_data)

        # Original column should be removed
        assert "x1" not in baked.columns
        # Should have bin indicator columns
        bin_cols = [c for c in baked.columns if c.startswith("x1_bin_")]
        assert len(bin_cols) > 0
        # Each row should have exactly one bin active
        for _, row in baked[bin_cols].iterrows():
            assert row.sum() == 1.0

    def test_bake_on_new_data(self, linear_data):
        """Test bake on separate test data."""
        train = linear_data.iloc[:200]
        test = linear_data.iloc[200:]

        step = StepOptimalBin(outcome="target", columns=["x1"], max_n_bins=3)
        prepped = step.prep(train)
        baked_test = prepped.bake(test)

        assert len(baked_test) == len(test)

    def test_bake_skip(self, linear_data):
        """Test that skip=True prevents transformation."""
        step = StepOptimalBin(outcome="target", skip=True)
        prepped = step.prep(linear_data)
        baked = prepped.bake(linear_data)

        pd.testing.assert_frame_equal(baked, linear_data)

    def test_bake_preserves_nan(self, linear_data):
        """Test that NaN values are preserved."""
        data = linear_data.copy()
        data.loc[0, "x1"] = np.nan

        step = StepOptimalBin(outcome="target", columns=["x1"], max_n_bins=3)
        prepped = step.prep(linear_data)
        baked = prepped.bake(data)

        assert np.isnan(baked.loc[0, "x1"])

    def test_bake_multiple_columns(self, linear_data):
        """Test binning multiple columns."""
        step = StepOptimalBin(outcome="target", columns=["x1", "x2"], max_n_bins=3)
        prepped = step.prep(linear_data)
        baked = prepped.bake(linear_data)

        # Both columns should be transformed
        for col in ["x1", "x2"]:
            unique_vals = baked[col].dropna().unique()
            assert len(unique_vals) <= 3


class TestStepOptimalBinMonotonicity:
    """Test monotonicity constraint enforcement."""

    def test_monotonic_ascending(self, linear_data):
        """Test ascending monotonicity constraint."""
        step = StepOptimalBin(
            outcome="target",
            columns=["x1"],
            monotonic_trend="ascending",
            output_type="bin_mean",
            max_n_bins=4,
        )
        prepped = step.prep(linear_data)
        baked = prepped.bake(linear_data)

        # Bin means should be non-decreasing
        stats = prepped._bin_stats["x1"]
        means = [s["mean"] for s in stats if s["count"] > 0]
        for i in range(len(means) - 1):
            assert means[i] <= means[i + 1] + 1e-10

    def test_monotonic_descending(self):
        """Test descending monotonicity constraint."""
        np.random.seed(42)
        n = 300
        x = np.random.uniform(0, 100, n)
        y = -2 * x + np.random.randn(n) * 5  # Negative linear relationship

        data = pd.DataFrame({"x": x, "target": y})

        step = StepOptimalBin(
            outcome="target",
            columns=["x"],
            monotonic_trend="descending",
            output_type="bin_mean",
            max_n_bins=4,
        )
        prepped = step.prep(data)

        stats = prepped._bin_stats["x"]
        means = [s["mean"] for s in stats if s["count"] > 0]
        for i in range(len(means) - 1):
            assert means[i] >= means[i + 1] - 1e-10

    def test_monotonic_auto(self, linear_data):
        """Test automatic monotonicity detection."""
        step = StepOptimalBin(
            outcome="target",
            columns=["x1"],
            monotonic_trend="auto",
            output_type="bin_mean",
            max_n_bins=4,
        )
        prepped = step.prep(linear_data)

        # x1 has positive relationship, should detect ascending
        stats = prepped._bin_stats["x1"]
        means = [s["mean"] for s in stats if s["count"] > 0]
        # Should be roughly non-decreasing
        for i in range(len(means) - 1):
            assert means[i] <= means[i + 1] + 1e-10


class TestStepOptimalBinRecipe:
    """Test recipe integration."""

    def test_recipe_integration(self, linear_data):
        """Test step_optimal_bin in a recipe."""
        rec = recipe().step_optimal_bin(outcome="target", columns=["x1", "x2"], max_n_bins=3)
        prepped = rec.prep(linear_data)
        baked = prepped.bake(linear_data)

        assert len(baked) == len(linear_data)

    def test_recipe_with_other_steps(self, linear_data):
        """Test combined with other recipe steps."""
        rec = (
            recipe()
            .step_optimal_bin(outcome="target", columns=["x1"], max_n_bins=3)
            .step_normalize(["x2"])
        )
        prepped = rec.prep(linear_data)
        baked = prepped.bake(linear_data)

        assert len(baked) == len(linear_data)


class TestStepOptimalBinEdgeCases:
    """Test edge cases."""

    def test_constant_predictor(self):
        """Test handling of constant predictor."""
        data = pd.DataFrame({"x": [5.0] * 100, "target": np.random.randn(100)})
        step = StepOptimalBin(outcome="target", columns=["x"])
        prepped = step.prep(data)

        # Should produce single bin
        assert len(prepped._bin_edges["x"]) == 2  # [-inf, inf]

    def test_small_dataset(self):
        """Test handling of very small dataset."""
        data = pd.DataFrame(
            {"x": [1.0, 2.0, 3.0, 4.0, 5.0], "target": [10.0, 20.0, 30.0, 40.0, 50.0]}
        )
        step = StepOptimalBin(outcome="target", columns=["x"], max_n_bins=3)
        prepped = step.prep(data)
        baked = prepped.bake(data)

        assert prepped._is_prepared
        assert len(baked) == 5

    def test_nan_in_predictor(self, linear_data):
        """Test handling of NaN in predictor during prep."""
        data = linear_data.copy()
        data.loc[0:10, "x1"] = np.nan

        step = StepOptimalBin(outcome="target", columns=["x1"], max_n_bins=3)
        prepped = step.prep(data)

        assert prepped._is_prepared
        # NaN rows should not affect bin edges
        assert len(prepped._bin_edges["x1"]) >= 2

    def test_get_bin_info(self, linear_data):
        """Test get_bin_info accessor."""
        step = StepOptimalBin(outcome="target", columns=["x1"])
        prepped = step.prep(linear_data)

        info = prepped.get_bin_info()
        assert "x1" in info
        assert "edges" in info["x1"]
        assert "stats" in info["x1"]

    def test_get_bin_info_before_prep(self):
        """Test error accessing bin info before prep."""
        step = StepOptimalBin(outcome="y")
        with pytest.raises(ValueError, match="Step must be prepared"):
            step.get_bin_info()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
