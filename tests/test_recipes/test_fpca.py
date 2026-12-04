"""
Tests for step_fpca() - Functional PCA for windowed/panel time series features.
"""

import pytest
import pandas as pd
import numpy as np
from py_recipes import recipe
from py_recipes.steps.fpca import StepFPCA


@pytest.fixture
def window_data():
    """Dataset with lagged columns forming a functional window."""
    np.random.seed(42)
    n = 200
    window_len = 12

    # Simulate time series patterns
    t = np.linspace(0, 2 * np.pi, window_len)
    data = {}
    for i in range(n):
        # Each row is a noisy sinusoidal pattern with random amplitude and phase
        amplitude = np.random.uniform(0.5, 2.0)
        phase = np.random.uniform(0, 2 * np.pi)
        row = amplitude * np.sin(t + phase) + np.random.randn(window_len) * 0.1
        for j in range(window_len):
            data.setdefault(f"lag_{j+1}", []).append(row[j])

    df = pd.DataFrame(data)
    df["y"] = np.random.randn(n)  # outcome (not used by FPCA directly)
    df["group"] = ["A"] * 100 + ["B"] * 100  # extra column
    return df


@pytest.fixture
def small_window_data():
    """Small window dataset for edge case testing."""
    np.random.seed(99)
    n = 50
    data = pd.DataFrame(
        {
            "w1": np.random.randn(n),
            "w2": np.random.randn(n),
            "w3": np.random.randn(n),
            "y": np.random.randn(n),
        }
    )
    return data


@pytest.fixture
def trend_data():
    """Dataset where different FPCA modes should be distinguishable."""
    np.random.seed(7)
    n = 300
    window_len = 24
    t = np.linspace(0, 1, window_len)

    data = {}
    for i in range(n):
        # Mix of trend and seasonality
        trend = np.random.randn() * t
        seasonal = np.random.randn() * np.sin(2 * np.pi * t * 2)
        row = trend + seasonal + np.random.randn(window_len) * 0.05
        for j in range(window_len):
            data.setdefault(f"h_{j+1}", []).append(row[j])

    df = pd.DataFrame(data)
    return df


class TestStepFPCABasics:
    """Test basic creation and parameter validation."""

    def test_step_creation_defaults(self):
        step = StepFPCA(columns=["x1", "x2", "x3"])
        assert step.n_components == 3
        assert step.smooth is True
        assert step.n_basis == 15
        assert step.prefix == "FPCA"
        assert step.drop_original is True

    def test_step_creation_custom_params(self):
        step = StepFPCA(
            columns=["a", "b", "c", "d"],
            n_components=2,
            smooth=False,
            n_basis=10,
            prefix="FPC",
            drop_original=False,
        )
        assert step.n_components == 2
        assert step.smooth is False
        assert step.n_basis == 10
        assert step.prefix == "FPC"
        assert step.drop_original is False

    def test_invalid_n_components(self):
        with pytest.raises(ValueError, match="n_components must be >= 1"):
            StepFPCA(columns=["x"], n_components=0)

    def test_invalid_n_basis(self):
        with pytest.raises(ValueError, match="n_basis must be >= 4"):
            StepFPCA(columns=["x"], n_basis=3)


class TestStepFPCAPrep:
    """Test prep() method."""

    def test_prep_basic(self, window_data):
        lag_cols = [f"lag_{i}" for i in range(1, 13)]
        step = StepFPCA(columns=lag_cols, n_components=3)
        prepped = step.prep(window_data)

        assert prepped._is_prepared
        assert prepped._mean_function is not None
        assert prepped._eigenfunctions is not None
        assert prepped._eigenfunctions.shape == (3, 12)
        assert len(prepped._feature_names) == 3

    def test_prep_returns_new_instance(self, window_data):
        lag_cols = [f"lag_{i}" for i in range(1, 13)]
        step = StepFPCA(columns=lag_cols, n_components=2)
        prepped = step.prep(window_data)
        assert not step._is_prepared
        assert prepped._is_prepared

    def test_prep_n_components_clamped(self, small_window_data):
        """n_components clamped to window length."""
        step = StepFPCA(columns=["w1", "w2", "w3"], n_components=10)
        prepped = step.prep(small_window_data)
        assert prepped._n_components_actual == 3  # Only 3 window columns

    def test_prep_skip(self, window_data):
        lag_cols = [f"lag_{i}" for i in range(1, 13)]
        step = StepFPCA(columns=lag_cols, skip=True)
        prepped = step.prep(window_data)
        assert not prepped._is_prepared

    def test_prep_missing_column_error(self, window_data):
        step = StepFPCA(columns=["nonexistent1", "nonexistent2"])
        with pytest.raises(ValueError, match="Columns missing from data"):
            step.prep(window_data)

    def test_prep_too_few_columns(self, window_data):
        step = StepFPCA(columns=["lag_1"])
        with pytest.raises(ValueError, match="FPCA requires at least 2 columns"):
            step.prep(window_data)

    def test_prep_with_smoothing(self, window_data):
        lag_cols = [f"lag_{i}" for i in range(1, 13)]
        step = StepFPCA(columns=lag_cols, smooth=True, n_basis=8)
        prepped = step.prep(window_data)
        assert prepped._basis_matrix is not None

    def test_prep_without_smoothing(self, window_data):
        lag_cols = [f"lag_{i}" for i in range(1, 13)]
        step = StepFPCA(columns=lag_cols, smooth=False)
        prepped = step.prep(window_data)
        assert prepped._basis_matrix is None


class TestStepFPCABake:
    """Test bake() method."""

    def test_bake_output_shape(self, window_data):
        lag_cols = [f"lag_{i}" for i in range(1, 13)]
        step = StepFPCA(columns=lag_cols, n_components=3)
        prepped = step.prep(window_data)
        baked = prepped.bake(window_data)

        assert "FPCA_1" in baked.columns
        assert "FPCA_2" in baked.columns
        assert "FPCA_3" in baked.columns
        # Original lag columns should be dropped
        assert "lag_1" not in baked.columns
        # Non-window columns preserved
        assert "y" in baked.columns
        assert "group" in baked.columns
        assert len(baked) == len(window_data)

    def test_bake_keep_original(self, window_data):
        lag_cols = [f"lag_{i}" for i in range(1, 13)]
        step = StepFPCA(columns=lag_cols, n_components=2, drop_original=False)
        prepped = step.prep(window_data)
        baked = prepped.bake(window_data)

        assert "FPCA_1" in baked.columns
        assert "lag_1" in baked.columns  # kept

    def test_bake_on_new_data(self, window_data):
        lag_cols = [f"lag_{i}" for i in range(1, 13)]
        train = window_data.iloc[:150]
        test = window_data.iloc[150:]

        step = StepFPCA(columns=lag_cols, n_components=3)
        prepped = step.prep(train)
        baked_test = prepped.bake(test)

        assert len(baked_test) == len(test)
        assert "FPCA_1" in baked_test.columns

    def test_bake_custom_prefix(self, window_data):
        lag_cols = [f"lag_{i}" for i in range(1, 13)]
        step = StepFPCA(columns=lag_cols, n_components=2, prefix="FN")
        prepped = step.prep(window_data)
        baked = prepped.bake(window_data)

        assert "FN_1" in baked.columns
        assert "FN_2" in baked.columns

    def test_bake_skip(self, window_data):
        lag_cols = [f"lag_{i}" for i in range(1, 13)]
        step = StepFPCA(columns=lag_cols, skip=True)
        prepped = step.prep(window_data)
        baked = prepped.bake(window_data)
        pd.testing.assert_frame_equal(baked, window_data)

    def test_bake_missing_column_error(self, window_data):
        lag_cols = [f"lag_{i}" for i in range(1, 13)]
        step = StepFPCA(columns=lag_cols)
        prepped = step.prep(window_data)
        bad_data = window_data.drop(columns=["lag_1"])
        with pytest.raises(ValueError, match="Columns missing from data"):
            prepped.bake(bad_data)


class TestStepFPCADimensionality:
    """Test that FPCA correctly reduces dimensionality."""

    def test_reduces_dimensions(self, window_data):
        lag_cols = [f"lag_{i}" for i in range(1, 13)]
        step = StepFPCA(columns=lag_cols, n_components=3)
        prepped = step.prep(window_data)
        baked = prepped.bake(window_data)

        # 12 lag columns -> 3 FPCA columns
        fpca_cols = [c for c in baked.columns if c.startswith("FPCA_")]
        assert len(fpca_cols) == 3
        # No lag columns remain
        lag_cols_remaining = [c for c in baked.columns if c.startswith("lag_")]
        assert len(lag_cols_remaining) == 0

    def test_single_component(self, window_data):
        lag_cols = [f"lag_{i}" for i in range(1, 13)]
        step = StepFPCA(columns=lag_cols, n_components=1)
        prepped = step.prep(window_data)
        baked = prepped.bake(window_data)

        fpca_cols = [c for c in baked.columns if c.startswith("FPCA_")]
        assert len(fpca_cols) == 1

    def test_components_are_orthogonal(self, window_data):
        """FPCA components should be uncorrelated."""
        lag_cols = [f"lag_{i}" for i in range(1, 13)]
        step = StepFPCA(columns=lag_cols, n_components=3)
        prepped = step.prep(window_data)
        baked = prepped.bake(window_data)

        scores = baked[["FPCA_1", "FPCA_2", "FPCA_3"]].values
        corr_matrix = np.corrcoef(scores, rowvar=False)

        # Off-diagonal elements should be near zero
        for i in range(3):
            for j in range(3):
                if i != j:
                    assert (
                        abs(corr_matrix[i, j]) < 0.1
                    ), f"Components {i+1} and {j+1} correlated: r={corr_matrix[i,j]:.3f}"


class TestStepFPCASmoothing:
    """Test smoothing behavior."""

    def test_smoothing_vs_no_smoothing(self):
        """Smoothed and unsmoothed results should differ on noisy data."""
        np.random.seed(42)
        n = 200
        window_len = 12

        # Generate very noisy data where smoothing makes a real difference
        data = {}
        for j in range(window_len):
            data[f"w_{j}"] = np.random.randn(n) * 5  # high noise
        noisy_data = pd.DataFrame(data)

        cols = [f"w_{j}" for j in range(window_len)]
        # Use a small number of basis functions to force strong smoothing
        step_smooth = StepFPCA(columns=cols, n_components=2, smooth=True, n_basis=5)
        step_raw = StepFPCA(columns=cols, n_components=2, smooth=False)

        prepped_smooth = step_smooth.prep(noisy_data)
        prepped_raw = step_raw.prep(noisy_data)

        # Compare the mean functions (smoothed vs raw should differ)
        mf_smooth = prepped_smooth.get_mean_function()
        mf_raw = prepped_raw.get_mean_function()
        diff = np.sum(np.abs(mf_smooth - mf_raw))
        # The mean functions themselves may be similar, but the eigenfunctions
        # should differ due to smoothing
        ef_smooth = prepped_smooth.get_eigenfunctions()
        ef_raw = prepped_raw.get_eigenfunctions()

        # Use cosine similarity to check eigenfunctions differ
        # (they might differ in sign, so compare absolute cosine)
        for k in range(2):
            cos_sim = abs(
                np.dot(ef_smooth[k], ef_raw[k])
                / (np.linalg.norm(ef_smooth[k]) * np.linalg.norm(ef_raw[k]))
            )
            # With aggressive smoothing (5 basis for 12 points), eigenfunctions
            # should differ from the raw ones
            if cos_sim < 0.999:
                break
        else:
            # If eigenfunctions are somehow very similar, check the scores
            baked_smooth = prepped_smooth.bake(noisy_data)
            baked_raw = prepped_raw.bake(noisy_data)
            score_diff = np.sum(np.abs(baked_smooth["FPCA_1"].values - baked_raw["FPCA_1"].values))
            assert score_diff > 0.01, "Smoothing should change FPCA results on noisy data"

    def test_smoothing_with_small_window(self, small_window_data):
        """Smoothing with small window should still work."""
        step = StepFPCA(columns=["w1", "w2", "w3"], n_components=2, smooth=True, n_basis=4)
        prepped = step.prep(small_window_data)
        baked = prepped.bake(small_window_data)
        assert "FPCA_1" in baked.columns


class TestStepFPCAEdgeCases:
    """Test edge cases."""

    def test_two_columns_minimum(self):
        """FPCA should work with exactly 2 columns."""
        np.random.seed(42)
        data = pd.DataFrame(
            {
                "w1": np.random.randn(50),
                "w2": np.random.randn(50),
            }
        )
        step = StepFPCA(columns=["w1", "w2"], n_components=1, smooth=False)
        prepped = step.prep(data)
        baked = prepped.bake(data)
        assert "FPCA_1" in baked.columns

    def test_nan_rows_handled(self):
        """Rows with NaN should be dropped during prep."""
        np.random.seed(42)
        n = 100
        data = pd.DataFrame(
            {
                "w1": np.random.randn(n),
                "w2": np.random.randn(n),
                "w3": np.random.randn(n),
            }
        )
        # Add some NaN rows
        data.loc[0, "w1"] = np.nan
        data.loc[5, "w2"] = np.nan

        step = StepFPCA(columns=["w1", "w2", "w3"], n_components=2, smooth=False)
        prepped = step.prep(data)
        assert prepped._is_prepared

    def test_large_window(self):
        """FPCA should handle large windows."""
        np.random.seed(42)
        n = 100
        window_len = 48
        data = pd.DataFrame(
            np.random.randn(n, window_len), columns=[f"h_{i}" for i in range(window_len)]
        )
        step = StepFPCA(
            columns=[f"h_{i}" for i in range(window_len)], n_components=5, smooth=True, n_basis=20
        )
        prepped = step.prep(data)
        baked = prepped.bake(data)
        assert baked.shape == (100, 5)

    def test_get_mean_function(self, window_data):
        lag_cols = [f"lag_{i}" for i in range(1, 13)]
        step = StepFPCA(columns=lag_cols, n_components=2)
        prepped = step.prep(window_data)
        mf = prepped.get_mean_function()
        assert len(mf) == 12

    def test_get_eigenfunctions(self, window_data):
        lag_cols = [f"lag_{i}" for i in range(1, 13)]
        step = StepFPCA(columns=lag_cols, n_components=3)
        prepped = step.prep(window_data)
        ef = prepped.get_eigenfunctions()
        assert ef.shape == (3, 12)

    def test_get_mean_function_before_prep_raises(self):
        step = StepFPCA(columns=["x", "y"])
        with pytest.raises(ValueError, match="Step must be prepared"):
            step.get_mean_function()

    def test_get_eigenfunctions_before_prep_raises(self):
        step = StepFPCA(columns=["x", "y"])
        with pytest.raises(ValueError, match="Step must be prepared"):
            step.get_eigenfunctions()

    def test_trend_data_captures_modes(self, trend_data):
        """FPCA on data with trend+seasonality should capture both modes."""
        h_cols = [f"h_{i}" for i in range(1, 25)]
        step = StepFPCA(columns=h_cols, n_components=2, smooth=True)
        prepped = step.prep(trend_data)

        # First two eigenfunctions should capture trend and seasonality
        ef = prepped.get_eigenfunctions()
        assert ef.shape == (2, 24)

        baked = prepped.bake(trend_data)
        assert "FPCA_1" in baked.columns
        assert "FPCA_2" in baked.columns
        # Components should not be highly correlated
        corr = abs(np.corrcoef(baked["FPCA_1"].values, baked["FPCA_2"].values)[0, 1])
        assert corr < 0.1


class TestStepFPCARecipe:
    """Test recipe integration."""

    def test_recipe_integration(self, window_data):
        lag_cols = [f"lag_{i}" for i in range(1, 13)]
        rec = recipe().step_fpca(columns=lag_cols, n_components=3)
        prepped = rec.prep(window_data)
        baked = prepped.bake(window_data)
        assert "FPCA_1" in baked.columns
        assert "FPCA_2" in baked.columns
        assert "FPCA_3" in baked.columns
        assert len(baked) == len(window_data)

    def test_recipe_with_other_steps(self, window_data):
        from py_recipes.selectors import all_numeric

        lag_cols = [f"lag_{i}" for i in range(1, 13)]
        rec = recipe().step_fpca(columns=lag_cols, n_components=3).step_normalize(all_numeric())
        prepped = rec.prep(window_data)
        baked = prepped.bake(window_data)
        assert "FPCA_1" in baked.columns
        assert len(baked) == len(window_data)

    def test_recipe_without_smoothing(self, window_data):
        lag_cols = [f"lag_{i}" for i in range(1, 13)]
        rec = recipe().step_fpca(columns=lag_cols, n_components=2, smooth=False)
        prepped = rec.prep(window_data)
        baked = prepped.bake(window_data)
        assert "FPCA_1" in baked.columns
        assert "FPCA_2" in baked.columns


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
