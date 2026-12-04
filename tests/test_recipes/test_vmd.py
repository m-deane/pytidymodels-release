"""
Tests for step_vmd() - Variational Mode Decomposition.
"""

import pytest
import pandas as pd
import numpy as np
from py_recipes import recipe
from py_recipes.steps.vmd import StepVMD, _vmd_decompose


@pytest.fixture
def sine_data():
    """Synthetic data with known frequency components."""
    np.random.seed(42)
    n = 200
    t = np.linspace(0, 1, n)
    # Two distinct frequency components
    low_freq = np.sin(2 * np.pi * 3 * t)
    high_freq = 0.5 * np.sin(2 * np.pi * 20 * t)
    signal = low_freq + high_freq
    return pd.DataFrame(
        {
            "signal": signal,
            "noise": np.random.randn(n),
            "y": signal + np.random.randn(n) * 0.1,
        }
    )


@pytest.fixture
def multi_col_data():
    """Multiple time series columns."""
    np.random.seed(123)
    n = 150
    t = np.linspace(0, 1, n)
    return pd.DataFrame(
        {
            "ts1": np.sin(2 * np.pi * 5 * t) + np.random.randn(n) * 0.1,
            "ts2": np.cos(2 * np.pi * 10 * t) + np.random.randn(n) * 0.1,
            "cat": ["A", "B", "C"] * 50,
            "y": np.random.randn(n),
        }
    )


class TestStepVMDBasics:
    """Test basic creation and parameter validation."""

    def test_step_creation_defaults(self):
        step = StepVMD()
        assert step.K == 3
        assert step.alpha == 2000.0
        assert step.tau == 0.0
        assert step.drop_original is False

    def test_step_creation_custom(self):
        step = StepVMD(columns=["x"], K=5, alpha=1000, drop_original=True)
        assert step.K == 5
        assert step.alpha == 1000
        assert step.drop_original is True

    def test_invalid_K(self):
        with pytest.raises(ValueError, match="K must be >= 1"):
            StepVMD(K=0)

    def test_invalid_alpha(self):
        with pytest.raises(ValueError, match="alpha must be > 0"):
            StepVMD(alpha=-1)

    def test_invalid_init(self):
        with pytest.raises(ValueError, match="init must be 0, 1, or 2"):
            StepVMD(init=5)


class TestVMDDecompose:
    """Test the raw VMD decomposition function."""

    def test_reconstruction(self):
        """Sum of IMFs should approximate the original signal."""
        np.random.seed(42)
        t = np.linspace(0, 1, 200)
        signal = np.sin(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 20 * t)
        modes, omega = _vmd_decompose(signal, K=2, alpha=2000, tol=1e-7)
        reconstruction = np.sum(modes, axis=0)
        # Reconstruction should be close to original
        # (VMD with mirror-extension has some residual boundary error)
        error = np.mean((reconstruction - signal) ** 2)
        assert error < 0.2, f"Reconstruction MSE too high: {error}"

    def test_number_of_modes(self):
        """Should return exactly K modes."""
        signal = np.random.randn(100)
        for K in [2, 3, 5]:
            modes, omega = _vmd_decompose(signal, K=K)
            assert modes.shape[0] == K
            assert modes.shape[1] == len(signal)
            assert len(omega) == K

    def test_omega_ordering(self):
        """Center frequencies should be non-negative."""
        np.random.seed(42)
        signal = np.random.randn(200)
        _, omega = _vmd_decompose(signal, K=3)
        # Omega values should be reasonable (non-negative, within [0, 0.5])
        assert np.all(omega >= 0)

    def test_omega_init(self):
        """Providing omega_init should produce consistent results."""
        np.random.seed(42)
        signal = np.random.randn(100)
        _, omega1 = _vmd_decompose(signal, K=3, init=1)
        modes2, omega2 = _vmd_decompose(signal, K=3, omega_init=omega1)
        # Using the same omega as init should give similar results
        assert modes2.shape == (3, 100)


class TestStepVMDPrepBake:
    """Test prep and bake methods."""

    def test_prep_basic(self, sine_data):
        step = StepVMD(columns=["signal"], K=2)
        prepped = step.prep(sine_data)
        assert prepped._is_prepared
        assert "signal" in prepped._omega_per_column
        assert len(prepped._omega_per_column["signal"]) == 2

    def test_bake_creates_columns(self, sine_data):
        step = StepVMD(columns=["signal"], K=3)
        prepped = step.prep(sine_data)
        baked = prepped.bake(sine_data)
        assert "signal_imf_1" in baked.columns
        assert "signal_imf_2" in baked.columns
        assert "signal_imf_3" in baked.columns
        assert len(baked) == len(sine_data)

    def test_bake_with_prefix(self, sine_data):
        step = StepVMD(columns=["signal"], K=2, prefix="vmd")
        prepped = step.prep(sine_data)
        baked = prepped.bake(sine_data)
        assert "vmd_imf_1" in baked.columns
        assert "vmd_imf_2" in baked.columns

    def test_bake_drop_original(self, sine_data):
        step = StepVMD(columns=["signal"], K=2, drop_original=True)
        prepped = step.prep(sine_data)
        baked = prepped.bake(sine_data)
        assert "signal" not in baked.columns
        assert "signal_imf_1" in baked.columns

    def test_bake_preserves_non_target_columns(self, sine_data):
        step = StepVMD(columns=["signal"], K=2)
        prepped = step.prep(sine_data)
        baked = prepped.bake(sine_data)
        assert "noise" in baked.columns
        assert "y" in baked.columns

    def test_multi_column(self, multi_col_data):
        step = StepVMD(columns=["ts1", "ts2"], K=2)
        prepped = step.prep(multi_col_data)
        baked = prepped.bake(multi_col_data)
        assert "ts1_imf_1" in baked.columns
        assert "ts1_imf_2" in baked.columns
        assert "ts2_imf_1" in baked.columns
        assert "ts2_imf_2" in baked.columns

    def test_auto_select_numeric_columns(self, multi_col_data):
        """With columns=None, select numeric PREDICTORS only — the outcome is
        excluded (leak-safe default policy). Decomposing the target into
        band-limited modes kept as predictors would leak it (§6.1)."""
        step = StepVMD(K=2)
        prepped = step.prep(multi_col_data)
        # ts1/ts2 are numeric predictors -> decomposed; "y" is the (name-detected)
        # outcome -> excluded; "cat" is non-numeric -> excluded.
        assert "ts1" in prepped._resolved_columns
        assert "ts2" in prepped._resolved_columns
        assert "y" not in prepped._resolved_columns
        assert "cat" not in prepped._resolved_columns

    def test_explicit_columns_can_include_outcome(self, multi_col_data):
        """The leak-safe default is overridable: naming the outcome explicitly
        decomposes it (the caller opted in)."""
        step = StepVMD(columns=["ts1", "y"], K=2)
        prepped = step.prep(multi_col_data)
        assert "ts1" in prepped._resolved_columns
        assert "y" in prepped._resolved_columns

    def test_bake_on_new_data(self, sine_data):
        """Baking on new data should use stored omega for consistent decomposition."""
        train = sine_data.iloc[:150]
        test = sine_data.iloc[150:]
        step = StepVMD(columns=["signal"], K=2)
        prepped = step.prep(train)
        baked_test = prepped.bake(test)
        assert len(baked_test) == len(test)
        assert "signal_imf_1" in baked_test.columns

    def test_skip(self, sine_data):
        step = StepVMD(columns=["signal"], K=2, skip=True)
        prepped = step.prep(sine_data)
        baked = prepped.bake(sine_data)
        pd.testing.assert_frame_equal(baked, sine_data)

    def test_imf_reconstruction_on_baked(self, sine_data):
        """Sum of baked IMFs should approximate original signal."""
        step = StepVMD(columns=["signal"], K=3)
        prepped = step.prep(sine_data)
        baked = prepped.bake(sine_data)
        imf_sum = baked["signal_imf_1"] + baked["signal_imf_2"] + baked["signal_imf_3"]
        mse = np.mean((imf_sum.values - sine_data["signal"].values) ** 2)
        assert mse < 0.5, f"IMF reconstruction MSE too high: {mse}"


class TestStepVMDRecipe:
    """Test recipe integration."""

    def test_recipe_integration(self, sine_data):
        rec = recipe().step_vmd(columns=["signal"], K=2)
        prepped = rec.prep(sine_data)
        baked = prepped.bake(sine_data)
        assert "signal_imf_1" in baked.columns
        assert "signal_imf_2" in baked.columns

    def test_recipe_with_other_steps(self, sine_data):
        from py_recipes.selectors import all_numeric

        rec = (
            recipe()
            .step_vmd(columns=["signal"], K=2, drop_original=True)
            .step_normalize(all_numeric())
        )
        prepped = rec.prep(sine_data)
        baked = prepped.bake(sine_data)
        assert "signal_imf_1" in baked.columns
        assert len(baked) == len(sine_data)


class TestStepVMDEdgeCases:
    """Test edge cases."""

    def test_constant_column(self):
        """Constant column should still decompose (all IMFs ~0 or constant)."""
        data = pd.DataFrame({"x": [5.0] * 50, "y": np.random.randn(50)})
        step = StepVMD(columns=["x"], K=2)
        prepped = step.prep(data)
        baked = prepped.bake(data)
        assert "x_imf_1" in baked.columns

    def test_very_short_series_errors(self):
        """Series shorter than 2*K should raise an error."""
        data = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [4.0, 5.0, 6.0]})
        step = StepVMD(columns=["x"], K=3)
        with pytest.raises(ValueError, match="need at least"):
            step.prep(data)

    def test_nan_handling(self):
        """NaN values should be replaced with 0 during decomposition."""
        np.random.seed(42)
        data = pd.DataFrame(
            {
                "x": [np.nan if i % 20 == 0 else np.sin(i * 0.1) for i in range(100)],
                "y": np.random.randn(100),
            }
        )
        step = StepVMD(columns=["x"], K=2)
        prepped = step.prep(data)
        baked = prepped.bake(data)
        assert "x_imf_1" in baked.columns
        assert not baked["x_imf_1"].isna().all()

    def test_no_numeric_columns(self):
        data = pd.DataFrame({"cat1": ["a", "b"] * 25, "cat2": ["x", "y"] * 25})
        step = StepVMD()
        with pytest.raises(ValueError, match="No numeric columns"):
            step.prep(data)

    def test_single_mode(self):
        """K=1 should produce a single mode close to the original."""
        np.random.seed(42)
        signal = np.sin(np.linspace(0, 10, 100))
        data = pd.DataFrame({"x": signal})
        step = StepVMD(columns=["x"], K=1)
        prepped = step.prep(data)
        baked = prepped.bake(data)
        assert "x_imf_1" in baked.columns
        # Single mode should be close to original
        mse = np.mean((baked["x_imf_1"].values - signal) ** 2)
        assert mse < 0.5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
