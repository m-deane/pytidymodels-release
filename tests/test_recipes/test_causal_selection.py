"""
Tests for causal feature selection steps (PCMCI and VARLiNGAM)
"""

import pytest
import pandas as pd
import numpy as np
from py_recipes import MissingOutcomeError, recipe
from py_recipes.steps.causal_selection import _tigramite_numpy2_corrcoef


def test_tigramite_corrcoef_shim_accepts_removed_ddof_and_restores():
    """NumPy 2 dropped corrcoef(ddof=); tigramite 5.2 still passes it."""
    original = np.corrcoef
    x = np.arange(6, dtype=float)
    with _tigramite_numpy2_corrcoef():
        got = np.corrcoef(x, x, ddof=0)
    np.testing.assert_allclose(got, np.corrcoef(x, x))
    assert np.corrcoef is original


# Fixtures for synthetic time series data
@pytest.fixture
def simple_ts_data():
    """Simple time series with known causal structure."""
    np.random.seed(42)
    n = 300

    # Generate data with known causal structure:
    # x2(t) = AR(1) process (independent driver)
    # x1(t) = 0.6 * x2(t-1) + noise
    # y(t) = 0.7 * x1(t-1) + noise
    # x3(t) is independent noise

    x2 = np.zeros(n)
    x1 = np.zeros(n)
    x3 = np.random.randn(n)
    y = np.zeros(n)

    for t in range(1, n):
        x2[t] = 0.5 * x2[t - 1] + np.random.randn() * 0.5
        x1[t] = 0.6 * x2[t - 1] + np.random.randn() * 0.3
        y[t] = 0.7 * x1[t - 1] + np.random.randn() * 0.3

    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3})


@pytest.fixture
def var_data():
    """Vector Autoregressive data with multiple lags."""
    np.random.seed(123)
    n = 250

    # VAR(2) process:
    # y(t) = 0.5*x1(t-1) + 0.3*x2(t-2) + noise
    # x1(t) = 0.4*x1(t-1) + noise
    # x2(t) = 0.3*x2(t-1) + noise
    # x3(t) = noise (independent)

    y = np.zeros(n)
    x1 = np.zeros(n)
    x2 = np.zeros(n)
    x3 = np.random.randn(n)

    for t in range(2, n):
        x1[t] = 0.4 * x1[t - 1] + np.random.randn() * 0.3
        x2[t] = 0.3 * x2[t - 1] + np.random.randn() * 0.3
        y[t] = 0.5 * x1[t - 1] + 0.3 * x2[t - 2] + np.random.randn() * 0.3

    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3})


@pytest.fixture
def non_gaussian_data():
    """Non-Gaussian time series for VARLiNGAM."""
    np.random.seed(456)
    n = 200

    # Use exponential and uniform distributions (non-Gaussian)
    # Causal structure: x1 -> y, x2 -> x1

    x2 = np.random.exponential(1, n)
    x1 = 0.6 * x2 + np.random.uniform(-0.5, 0.5, n)
    y = 0.7 * x1 + np.random.uniform(-0.5, 0.5, n)
    x3 = np.random.exponential(1, n)  # Independent

    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3})


# PCMCI Tests
class TestStepSelectPCMCI:
    """Tests for step_select_pcmci."""

    def test_basic_functionality(self, simple_ts_data):
        """Test basic PCMCI feature selection."""
        rec = recipe().step_select_pcmci(outcome="y", tau_max=3, pc_alpha=0.05, top_n=2)

        prepped = rec.prep(simple_ts_data)
        result = prepped.bake(simple_ts_data)

        # Should reduce features
        assert result.shape[1] <= simple_ts_data.shape[1]
        assert "y" not in result.columns or result.shape[1] < simple_ts_data.shape[1]

    def test_identifies_causal_parents(self, simple_ts_data):
        """Test that PCMCI identifies known causal parents."""
        rec = recipe().step_select_pcmci(
            outcome="y", tau_max=3, pc_alpha=0.1, top_n=10  # More lenient for small sample
        )

        prepped = rec.prep(simple_ts_data)

        # x1 and x2 should be identified as parents (x3 should not)
        # Access the prepared step
        step = prepped.steps[0]
        selected = step.selected_features

        # x1 should definitely be selected (direct cause)
        # x2 might be selected (indirect cause through x1)
        # x3 should likely not be selected (independent)
        assert len(selected) >= 1
        if len(selected) >= 2:
            assert "x3" not in selected or len(selected) > 2

    def test_tau_max_parameter(self, var_data):
        """Test tau_max parameter controls lag depth."""
        # Test with different tau_max values
        rec1 = recipe().step_select_pcmci(outcome="y", tau_max=1, top_n=10)
        rec2 = recipe().step_select_pcmci(outcome="y", tau_max=3, top_n=10)

        prepped1 = rec1.prep(var_data)
        prepped2 = rec2.prep(var_data)

        # Both should complete without error
        result1 = prepped1.bake(var_data)
        result2 = prepped2.bake(var_data)

        assert result1.shape[0] == var_data.shape[0]
        assert result2.shape[0] == var_data.shape[0]

    def test_top_n_parameter(self, simple_ts_data):
        """Test top_n parameter limits selection."""
        rec = recipe().step_select_pcmci(outcome="y", tau_max=2, top_n=1)  # Select only 1 feature

        prepped = rec.prep(simple_ts_data)
        step = prepped.steps[0]

        # Should select at most 1 feature
        assert len(step.selected_features) <= 1

    def test_method_parameter(self, simple_ts_data):
        """Test different conditional independence test methods."""
        methods = ["parcorr", "cmi_knn"]

        # Only test GPDC if dcor is installed
        try:
            import dcor  # noqa: F401

            methods.append("gpdc")
        except ImportError:
            pass

        for method in methods:
            rec = recipe().step_select_pcmci(outcome="y", tau_max=2, method=method, top_n=2)

            prepped = rec.prep(simple_ts_data)
            result = prepped.bake(simple_ts_data)

            # Should complete without error
            assert result.shape[0] == simple_ts_data.shape[0]

    def test_empty_result_handling(self):
        """Test handling when no causal parents found."""
        # Create independent time series
        np.random.seed(789)
        data = pd.DataFrame(
            {"y": np.random.randn(100), "x1": np.random.randn(100), "x2": np.random.randn(100)}
        )

        rec = recipe().step_select_pcmci(
            outcome="y", tau_max=2, pc_alpha=0.001, top_n=5  # Very strict
        )

        prepped = rec.prep(data)
        result = prepped.bake(data)

        # Should handle gracefully (may return empty or original)
        assert result.shape[0] == data.shape[0]

    def test_prep_bake_consistency(self, simple_ts_data):
        """Test that prep/bake are consistent."""
        rec = recipe().step_select_pcmci(outcome="y", tau_max=2, top_n=2)

        prepped = rec.prep(simple_ts_data)

        # Bake on same data
        result1 = prepped.bake(simple_ts_data)
        result2 = prepped.bake(simple_ts_data)

        # Should be identical
        pd.testing.assert_frame_equal(result1, result2)

    def test_bake_on_new_data(self, simple_ts_data):
        """Test baking on new data with same structure."""
        rec = recipe().step_select_pcmci(outcome="y", tau_max=2, top_n=2)

        # Split data
        train = simple_ts_data.iloc[:150]
        test = simple_ts_data.iloc[150:]

        prepped = rec.prep(train)
        result = prepped.bake(test)

        # Should apply same transformation
        assert result.shape[0] == test.shape[0]
        assert result.shape[1] <= test.shape[1]


# VARLiNGAM Tests
class TestStepSelectVARLiNGAM:
    """Tests for step_select_varlingam."""

    def test_basic_functionality(self, non_gaussian_data):
        """Test basic VARLiNGAM feature selection."""
        rec = recipe().step_select_varlingam(outcome="y", lags=1, top_n=2, prune=True)

        prepped = rec.prep(non_gaussian_data)
        result = prepped.bake(non_gaussian_data)

        # Should reduce features
        assert result.shape[1] <= non_gaussian_data.shape[1]

    def test_identifies_causal_structure(self, non_gaussian_data):
        """Test that VARLiNGAM identifies causal relationships."""
        rec = recipe().step_select_varlingam(
            outcome="y", lags=1, top_n=10, prune=False  # Don't prune to see all relationships
        )

        prepped = rec.prep(non_gaussian_data)
        step = prepped.steps[0]

        # Should identify some causal parents
        assert len(step.selected_features) >= 1

        # x1 should be strongly selected (direct cause)
        # Causal order should be discovered
        assert len(step.causal_order) == 4  # y, x1, x2, x3

    def test_lags_parameter(self, non_gaussian_data):
        """Test lags parameter."""
        rec1 = recipe().step_select_varlingam(outcome="y", lags=1, top_n=5)
        rec2 = recipe().step_select_varlingam(outcome="y", lags=3, top_n=5)

        prepped1 = rec1.prep(non_gaussian_data)
        prepped2 = rec2.prep(non_gaussian_data)

        # Both should complete
        result1 = prepped1.bake(non_gaussian_data)
        result2 = prepped2.bake(non_gaussian_data)

        assert result1.shape[0] == non_gaussian_data.shape[0]
        assert result2.shape[0] == non_gaussian_data.shape[0]

    def test_prune_parameter(self, non_gaussian_data):
        """Test pruning of weak edges."""
        rec_prune = recipe().step_select_varlingam(
            outcome="y", lags=1, prune=True, threshold=0.5, top_n=10  # High threshold
        )

        rec_no_prune = recipe().step_select_varlingam(outcome="y", lags=1, prune=False, top_n=10)

        prepped_prune = rec_prune.prep(non_gaussian_data)
        prepped_no_prune = rec_no_prune.prep(non_gaussian_data)

        # Pruned version should select fewer features
        n_pruned = len(prepped_prune.steps[0].selected_features)
        n_no_prune = len(prepped_no_prune.steps[0].selected_features)

        assert n_pruned <= n_no_prune

    def test_top_n_parameter(self, non_gaussian_data):
        """Test top_n parameter limits selection."""
        rec = recipe().step_select_varlingam(
            outcome="y", lags=1, top_n=1, prune=False  # Select only 1
        )

        prepped = rec.prep(non_gaussian_data)
        step = prepped.steps[0]

        # Should select at most 1 feature
        assert len(step.selected_features) <= 1

    def test_causal_matrix_shape(self, non_gaussian_data):
        """Test that causal matrix has correct shape."""
        rec = recipe().step_select_varlingam(outcome="y", lags=2, top_n=10)

        prepped = rec.prep(non_gaussian_data)
        step = prepped.steps[0]

        if step.causal_matrix is not None:
            # Matrix should be (n_vars, n_vars * (1 + lags))
            # 4 variables, 2 lags -> (4, 4 + 4*2) = (4, 12)
            n_vars = 4
            expected_cols = n_vars + n_vars * 2  # contemporaneous + 2 lags
            assert step.causal_matrix.shape[0] == n_vars
            assert step.causal_matrix.shape[1] == expected_cols

    def test_handles_gaussian_data(self, simple_ts_data):
        """Test VARLiNGAM on Gaussian data (suboptimal but should work)."""
        rec = recipe().step_select_varlingam(outcome="y", lags=1, top_n=2)

        # Should complete without error even on Gaussian data
        prepped = rec.prep(simple_ts_data)
        result = prepped.bake(simple_ts_data)

        assert result.shape[0] == simple_ts_data.shape[0]

    def test_prep_bake_consistency(self, non_gaussian_data):
        """Test that prep/bake are consistent."""
        rec = recipe().step_select_varlingam(outcome="y", lags=1, top_n=2)

        prepped = rec.prep(non_gaussian_data)

        # Bake on same data twice
        result1 = prepped.bake(non_gaussian_data)
        result2 = prepped.bake(non_gaussian_data)

        # Should be identical
        pd.testing.assert_frame_equal(result1, result2)

    def test_bake_on_new_data(self, non_gaussian_data):
        """Test baking on new data."""
        rec = recipe().step_select_varlingam(outcome="y", lags=1, top_n=2)

        # Split data
        train = non_gaussian_data.iloc[:150]
        test = non_gaussian_data.iloc[150:]

        prepped = rec.prep(train)
        result = prepped.bake(test)

        # Should apply same transformation
        assert result.shape[0] == test.shape[0]
        assert result.shape[1] <= test.shape[1]


# Integration Tests
class TestCausalSelectionIntegration:
    """Integration tests combining both methods."""

    def test_sequential_application(self, simple_ts_data):
        """Test applying both PCMCI and VARLiNGAM sequentially."""
        rec = (
            recipe()
            .step_select_pcmci(outcome="y", tau_max=2, top_n=3)
            .step_select_varlingam(outcome="y", lags=1, top_n=2)
        )

        prepped = rec.prep(simple_ts_data)
        result = prepped.bake(simple_ts_data)

        # Should apply both steps
        assert len(prepped.steps) == 2
        assert result.shape[0] == simple_ts_data.shape[0]

    def test_with_other_recipe_steps(self, simple_ts_data):
        """Test combining with standard recipe steps."""
        rec = (
            recipe()
            .step_normalize()
            .step_select_pcmci(outcome="y", tau_max=2, top_n=2)
            .step_select_varlingam(outcome="y", lags=1, top_n=1)
        )

        prepped = rec.prep(simple_ts_data)
        result = prepped.bake(simple_ts_data)

        # All steps should execute
        assert len(prepped.steps) == 3
        assert result.shape[0] == simple_ts_data.shape[0]

    def test_comparison_with_workflow(self, simple_ts_data):
        """Test usage in a complete workflow."""
        from py_workflows import workflow
        from py_parsnip import linear_reg

        rec = recipe().step_select_pcmci(outcome="y", tau_max=3, pc_alpha=0.2, top_n=3)

        wf = workflow().add_recipe(rec).add_model(linear_reg())

        # Should work in full workflow
        fit = wf.fit(simple_ts_data)
        predictions = fit.predict(simple_ts_data)

        assert predictions is not None
        assert ".pred" in predictions.columns


# Error Handling Tests
class TestErrorHandling:
    """Test error handling and edge cases."""

    def test_missing_outcome_column(self):
        """Test error when outcome column doesn't exist."""
        data = pd.DataFrame({"x1": [1, 2, 3], "x2": [4, 5, 6]})

        rec = recipe().step_select_pcmci(outcome="y", tau_max=1, top_n=1)

        # Supervised steps raise MissingOutcomeError (a ValueError) before step-level checks (#468).
        with pytest.raises(MissingOutcomeError, match="needs the outcome column"):
            rec.prep(data)

    def test_no_numeric_predictors(self):
        """Test handling when no numeric predictors available."""
        data = pd.DataFrame({"y": [1, 2, 3], "cat": ["a", "b", "c"]})

        rec = recipe().step_select_pcmci(outcome="y", tau_max=1, top_n=1)
        prepped = rec.prep(data)

        # Should handle gracefully
        result = prepped.bake(data)
        assert result.shape[0] == data.shape[0]

    def test_invalid_method(self, simple_ts_data):
        """Test error on invalid method."""
        rec = recipe().step_select_pcmci(outcome="y", tau_max=1, method="invalid_method", top_n=1)

        with pytest.raises(ValueError, match="Unknown method"):
            rec.prep(simple_ts_data)

    def test_zero_top_n(self, simple_ts_data):
        """Test with top_n=0."""
        rec = recipe().step_select_pcmci(outcome="y", tau_max=1, top_n=0)

        prepped = rec.prep(simple_ts_data)
        step = prepped.steps[0]

        # Should select 0 features
        assert len(step.selected_features) == 0

    def test_insufficient_samples_for_tau_max_raises_clear_error(self):
        """tau_max too large relative to n_samples must raise a clear,
        actionable ValueError instead of tigramite's opaque internal
        "need at least one array to concatenate" crash (construct_array
        discards the first 2*tau_max rows as lag burn-in, so n_samples must
        exceed 2*tau_max)."""
        rng = np.random.default_rng(0)
        n = 6
        data = pd.DataFrame(
            {
                "y": rng.normal(size=n),
                "x1": rng.normal(size=n),
                "x2": rng.normal(size=n),
            }
        )

        # tau_max=3 is the class default -- this is not an exotic combination.
        # check_stationarity isn't exposed on the Recipe.step_select_pcmci()
        # wrapper, but that's irrelevant here: the sample-size bound is
        # validated before the (default-on) stationarity check ever runs.
        rec = recipe().step_select_pcmci(outcome="y", tau_max=3)

        with pytest.raises(ValueError, match=r"tau_max=3.*at least 7 rows"):
            rec.prep(data)

    def test_insufficient_samples_scales_with_tau_max(self):
        """The minimum-sample bound scales with tau_max, not just the default."""
        rng = np.random.default_rng(0)
        n = 10
        data = pd.DataFrame(
            {
                "y": rng.normal(size=n),
                "x1": rng.normal(size=n),
                "x2": rng.normal(size=n),
            }
        )

        rec = recipe().step_select_pcmci(outcome="y", tau_max=5)

        with pytest.raises(ValueError, match=r"tau_max=5.*at least 11 rows"):
            rec.prep(data)

    def test_exactly_enough_samples_for_tau_max_does_not_raise(self):
        """The boundary n_samples == 2*tau_max + 1 must still succeed (no
        false-positive rejection of the smallest tigramite-supported size)."""
        rng = np.random.default_rng(0)
        n = 7  # 2 * tau_max + 1 for tau_max=3
        data = pd.DataFrame(
            {
                "y": rng.normal(size=n),
                "x1": rng.normal(size=n),
                "x2": rng.normal(size=n),
            }
        )

        # n=7 is below check_stationarity's own min_samples=20 threshold, so
        # the (default-on) stationarity check is a no-op here too.
        rec = recipe().step_select_pcmci(outcome="y", tau_max=3)
        prepped = rec.prep(data)
        result = prepped.bake(data)

        assert result.shape[0] == data.shape[0]
