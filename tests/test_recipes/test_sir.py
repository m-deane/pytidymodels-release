"""
Tests for step_sir() - Sliced Inverse Regression for supervised dimension reduction.
"""

import pytest
import pandas as pd
import numpy as np
from py_recipes import recipe
from py_recipes.steps.sir import StepSIR


@pytest.fixture
def linear_data():
    """Dataset with a strong linear relationship in a known direction."""
    np.random.seed(42)
    n = 200
    # True signal lives in x1 direction
    x1 = np.random.randn(n)
    x2 = np.random.randn(n)
    x3 = np.random.randn(n)
    y = 5 * x1 + np.random.randn(n) * 0.3

    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": y})


@pytest.fixture
def nonlinear_data():
    """Dataset with a nonlinear relationship."""
    np.random.seed(123)
    n = 300
    x1 = np.random.randn(n)
    x2 = np.random.randn(n)
    x3 = np.random.randn(n)
    # Quadratic relationship with x1
    y = x1**2 + 0.5 * x2 + np.random.randn(n) * 0.3

    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": y})


@pytest.fixture
def many_cols_data():
    """Dataset with many predictors."""
    np.random.seed(7)
    n = 200
    p = 20
    X = np.random.randn(n, p)
    # Only first 2 columns matter
    y = 3 * X[:, 0] + 2 * X[:, 1] + np.random.randn(n) * 0.5
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(p)])
    df["y"] = y
    return df


class TestStepSIRBasics:
    """Test basic creation and parameter validation."""

    def test_step_creation_defaults(self):
        step = StepSIR(outcome="y")
        assert step.outcome == "y"
        assert step.n_directions == 2
        assert step.n_slices == 10
        assert step.standardize is True
        assert step.prefix == "SIR"
        assert step.drop_original is True

    def test_step_creation_custom_params(self):
        step = StepSIR(
            outcome="target",
            n_directions=3,
            n_slices=20,
            standardize=False,
            prefix="MY_SIR",
            drop_original=False,
        )
        assert step.n_directions == 3
        assert step.n_slices == 20
        assert step.standardize is False
        assert step.prefix == "MY_SIR"
        assert step.drop_original is False

    def test_invalid_n_directions(self):
        with pytest.raises(ValueError, match="n_directions must be >= 1"):
            StepSIR(outcome="y", n_directions=0)

    def test_invalid_n_slices(self):
        with pytest.raises(ValueError, match="n_slices must be >= 2"):
            StepSIR(outcome="y", n_slices=1)

    def test_missing_outcome(self, linear_data):
        step = StepSIR(outcome="nonexistent")
        with pytest.raises(ValueError, match="Outcome 'nonexistent' not found"):
            step.prep(linear_data)


class TestStepSIRPrep:
    """Test prep() method."""

    def test_prep_basic(self, linear_data):
        step = StepSIR(outcome="y")
        prepped = step.prep(linear_data)
        assert prepped._is_prepared
        assert prepped._projection_matrix is not None
        assert prepped._projection_matrix.shape == (3, 2)  # 3 predictors, 2 directions
        assert len(prepped._original_columns) == 3
        assert len(prepped._feature_names) == 2

    def test_prep_returns_new_instance(self, linear_data):
        step = StepSIR(outcome="y")
        prepped = step.prep(linear_data)
        # Original should not be modified
        assert not step._is_prepared
        assert prepped._is_prepared

    def test_prep_with_columns(self, linear_data):
        step = StepSIR(outcome="y", columns=["x1", "x2"])
        prepped = step.prep(linear_data)
        assert prepped._original_columns == ["x1", "x2"]
        assert prepped._projection_matrix.shape == (2, 2)

    def test_prep_n_directions_clamped(self, linear_data):
        """n_directions clamped to number of predictors when it exceeds p."""
        step = StepSIR(outcome="y", n_directions=10)
        prepped = step.prep(linear_data)
        # Only 3 predictors, so at most 3 directions
        assert prepped._projection_matrix.shape[1] == 3
        assert len(prepped._feature_names) == 3

    def test_prep_skip(self, linear_data):
        step = StepSIR(outcome="y", skip=True)
        prepped = step.prep(linear_data)
        assert not prepped._is_prepared

    def test_prep_no_numeric_columns(self):
        data = pd.DataFrame({"cat1": ["A", "B"] * 50, "y": np.random.randn(100)})
        step = StepSIR(outcome="y")
        with pytest.raises(ValueError, match="No numeric predictor columns"):
            step.prep(data)

    def test_prep_stores_standardization_params(self, linear_data):
        step = StepSIR(outcome="y", standardize=True)
        prepped = step.prep(linear_data)
        assert prepped._mean is not None
        assert prepped._std is not None
        assert len(prepped._mean) == 3
        assert len(prepped._std) == 3


class TestStepSIRBake:
    """Test bake() method."""

    def test_bake_output_shape(self, linear_data):
        step = StepSIR(outcome="y", n_directions=2)
        prepped = step.prep(linear_data)
        baked = prepped.bake(linear_data)

        # Should have: y + SIR_1 + SIR_2 = 3 columns (original x's dropped)
        assert "SIR_1" in baked.columns
        assert "SIR_2" in baked.columns
        assert "y" in baked.columns
        assert "x1" not in baked.columns
        assert len(baked) == len(linear_data)

    def test_bake_keep_original(self, linear_data):
        step = StepSIR(outcome="y", n_directions=2, drop_original=False)
        prepped = step.prep(linear_data)
        baked = prepped.bake(linear_data)

        # Should keep all original columns plus SIR components
        assert "SIR_1" in baked.columns
        assert "x1" in baked.columns
        assert "x2" in baked.columns
        assert "x3" in baked.columns

    def test_bake_on_new_data(self, linear_data):
        train = linear_data.iloc[:150]
        test = linear_data.iloc[150:]

        step = StepSIR(outcome="y", n_directions=2)
        prepped = step.prep(train)
        baked_test = prepped.bake(test)

        assert len(baked_test) == len(test)
        assert "SIR_1" in baked_test.columns

    def test_bake_custom_prefix(self, linear_data):
        step = StepSIR(outcome="y", n_directions=2, prefix="DR")
        prepped = step.prep(linear_data)
        baked = prepped.bake(linear_data)

        assert "DR_1" in baked.columns
        assert "DR_2" in baked.columns

    def test_bake_skip(self, linear_data):
        step = StepSIR(outcome="y", skip=True)
        prepped = step.prep(linear_data)
        baked = prepped.bake(linear_data)
        pd.testing.assert_frame_equal(baked, linear_data)

    def test_bake_missing_column_error(self, linear_data):
        step = StepSIR(outcome="y")
        prepped = step.prep(linear_data)
        # Remove a column from test data
        bad_data = linear_data.drop(columns=["x1"])
        with pytest.raises(ValueError, match="Columns missing from data"):
            prepped.bake(bad_data)


class TestStepSIRSupervised:
    """Test that SIR actually uses outcome information."""

    def test_different_outcomes_different_projections(self):
        """Different outcomes should yield different projections."""
        np.random.seed(42)
        n = 200
        x1 = np.random.randn(n)
        x2 = np.random.randn(n)
        y1 = 5 * x1 + np.random.randn(n) * 0.3  # Signal in x1
        y2 = 5 * x2 + np.random.randn(n) * 0.3  # Signal in x2

        data1 = pd.DataFrame({"x1": x1, "x2": x2, "y": y1})
        data2 = pd.DataFrame({"x1": x1, "x2": x2, "y": y2})

        step1 = StepSIR(outcome="y", n_directions=1)
        step2 = StepSIR(outcome="y", n_directions=1)

        prepped1 = step1.prep(data1)
        prepped2 = step2.prep(data2)

        # The projection matrices should be different
        proj1 = prepped1._projection_matrix
        proj2 = prepped2._projection_matrix

        # Not equal (up to sign)
        are_equal = np.allclose(proj1, proj2) or np.allclose(proj1, -proj2)
        assert not are_equal, "SIR with different outcomes should produce different projections"

    def test_sir_captures_signal_direction(self):
        """SIR should find the direction of the outcome relationship."""
        np.random.seed(42)
        n = 500
        x1 = np.random.randn(n)
        x2 = np.random.randn(n)
        x3 = np.random.randn(n)
        y = 10 * x1 + np.random.randn(n) * 0.1  # Strong signal in x1 only

        data = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": y})

        step = StepSIR(outcome="y", n_directions=1, n_slices=20)
        prepped = step.prep(data)

        # First direction should load heavily on x1
        proj = prepped._projection_matrix[:, 0]
        # The absolute loading on x1 should be the largest
        assert abs(proj[0]) > abs(proj[1])
        assert abs(proj[0]) > abs(proj[2])

    def test_sir_different_from_pca(self):
        """SIR should differ from PCA when outcome direction != max variance direction."""
        np.random.seed(42)
        n = 300
        # x1 has large variance but no signal
        x1 = np.random.randn(n) * 10
        # x2 has small variance but carries the signal
        x2 = np.random.randn(n) * 0.1
        y = 5 * x2 + np.random.randn(n) * 0.01

        data = pd.DataFrame({"x1": x1, "x2": x2, "y": y})

        # PCA would pick x1 (max variance); SIR should pick x2 (outcome-relevant)
        step = StepSIR(outcome="y", n_directions=1, standardize=False)
        prepped = step.prep(data)

        baked = prepped.bake(data)

        # SIR_1 should correlate strongly with y
        corr = np.corrcoef(baked["SIR_1"].values, data["y"].values)[0, 1]
        assert abs(corr) > 0.8, f"SIR direction should correlate with outcome, got r={corr:.3f}"


class TestStepSIREdgeCases:
    """Test edge cases."""

    def test_single_predictor(self):
        np.random.seed(42)
        data = pd.DataFrame({"x": np.random.randn(100), "y": np.random.randn(100)})
        step = StepSIR(outcome="y", n_directions=1)
        prepped = step.prep(data)
        baked = prepped.bake(data)
        assert "SIR_1" in baked.columns
        assert len(baked) == 100

    def test_few_samples(self):
        np.random.seed(42)
        data = pd.DataFrame(
            {"x1": np.random.randn(10), "x2": np.random.randn(10), "y": np.random.randn(10)}
        )
        step = StepSIR(outcome="y", n_directions=1, n_slices=3)
        prepped = step.prep(data)
        baked = prepped.bake(data)
        assert "SIR_1" in baked.columns

    def test_constant_column(self):
        """Constant column should not cause errors."""
        np.random.seed(42)
        data = pd.DataFrame(
            {"x1": np.random.randn(100), "x2": [1.0] * 100, "y": np.random.randn(100)}  # constant
        )
        step = StepSIR(outcome="y", n_directions=1)
        prepped = step.prep(data)
        baked = prepped.bake(data)
        assert "SIR_1" in baked.columns

    def test_nan_handling(self):
        """NaN rows should be dropped during prep."""
        np.random.seed(42)
        data = pd.DataFrame(
            {
                "x1": [np.nan if i % 20 == 0 else np.random.randn() for i in range(100)],
                "x2": np.random.randn(100),
                "y": np.random.randn(100),
            }
        )
        step = StepSIR(outcome="y", n_directions=1)
        prepped = step.prep(data)
        assert prepped._is_prepared

    def test_many_predictors(self, many_cols_data):
        step = StepSIR(outcome="y", n_directions=3)
        prepped = step.prep(many_cols_data)
        baked = prepped.bake(many_cols_data)
        assert "SIR_1" in baked.columns
        assert "SIR_2" in baked.columns
        assert "SIR_3" in baked.columns
        # Original columns removed
        assert "x0" not in baked.columns

    def test_without_standardization(self, linear_data):
        step = StepSIR(outcome="y", standardize=False)
        prepped = step.prep(linear_data)
        baked = prepped.bake(linear_data)
        assert "SIR_1" in baked.columns


class TestStepSIRRecipe:
    """Test recipe integration."""

    def test_recipe_integration(self, linear_data):
        rec = recipe().step_sir(outcome="y", n_directions=2)
        prepped = rec.prep(linear_data)
        baked = prepped.bake(linear_data)
        assert "SIR_1" in baked.columns
        assert "SIR_2" in baked.columns
        assert len(baked) == len(linear_data)

    def test_recipe_with_other_steps(self, linear_data):
        from py_recipes.selectors import all_numeric

        rec = recipe().step_sir(outcome="y", n_directions=2).step_normalize(all_numeric())
        prepped = rec.prep(linear_data)
        baked = prepped.bake(linear_data)
        assert "SIR_1" in baked.columns
        assert len(baked) == len(linear_data)

    def test_recipe_chaining(self, linear_data):
        """Multiple steps chain correctly."""
        rec = recipe().step_sir(outcome="y", n_directions=2, prefix="D1")
        prepped = rec.prep(linear_data)
        baked = prepped.bake(linear_data)
        assert "D1_1" in baked.columns
        assert "D1_2" in baked.columns


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
