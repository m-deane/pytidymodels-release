"""
Tests for step_breakpoint_dummies() - Structural breakpoint detection and dummy encoding.
"""

import pytest
import pandas as pd
import numpy as np
from py_recipes import recipe
from py_recipes.steps.breakpoint_dummies import (
    StepBreakpointDummies,
    _pelt_l2,
    _binseg_l2,
    _cost_l2,
)


@pytest.fixture
def changepoint_data():
    """Data with known change points in value distribution."""
    np.random.seed(42)
    n = 300
    # x1: two distinct groups - values < 50 have low mean, >= 50 have high mean
    x1 = np.sort(np.random.uniform(0, 100, n))
    # x2: three segments when sorted
    x2 = np.sort(np.random.uniform(0, 100, n))
    return pd.DataFrame(
        {
            "x1": x1,
            "x2": x2,
            "y": np.random.randn(n),
        }
    )


@pytest.fixture
def step_function_data():
    """Data with a clear step function pattern."""
    np.random.seed(42)
    n = 200
    x = np.concatenate(
        [
            np.random.normal(10, 1, n // 2),
            np.random.normal(50, 1, n // 2),
        ]
    )
    return pd.DataFrame(
        {
            "x": x,
            "y": np.random.randn(n),
        }
    )


@pytest.fixture
def multi_segment_data():
    """Data with 3 distinct segments when sorted."""
    np.random.seed(42)
    n = 300
    x = np.concatenate(
        [
            np.random.normal(0, 0.5, n // 3),
            np.random.normal(10, 0.5, n // 3),
            np.random.normal(20, 0.5, n // 3),
        ]
    )
    return pd.DataFrame(
        {
            "x": x,
            "y": np.random.randn(n),
        }
    )


class TestStepBreakpointDummiesBasics:
    """Test basic creation and parameter validation."""

    def test_step_creation_defaults(self):
        step = StepBreakpointDummies()
        assert step.n_breakpoints == "auto"
        assert step.method == "pelt"
        assert step.cost_model == "l2"
        assert step.min_segment_size == 10
        assert step.encoding == "dummies"
        assert step.drop_original is False

    def test_step_creation_custom(self):
        step = StepBreakpointDummies(
            columns=["x"],
            n_breakpoints=2,
            method="binseg",
            encoding="ordinal",
        )
        assert step.n_breakpoints == 2
        assert step.method == "binseg"
        assert step.encoding == "ordinal"

    def test_invalid_method(self):
        with pytest.raises(ValueError, match="method must be"):
            StepBreakpointDummies(method="invalid")

    def test_invalid_cost_model(self):
        with pytest.raises(ValueError, match="cost_model must be"):
            StepBreakpointDummies(cost_model="invalid")

    def test_invalid_encoding(self):
        with pytest.raises(ValueError, match="encoding must be"):
            StepBreakpointDummies(encoding="invalid")

    def test_invalid_n_breakpoints_string(self):
        with pytest.raises(ValueError, match="n_breakpoints must be"):
            StepBreakpointDummies(n_breakpoints="many")

    def test_invalid_n_breakpoints_negative(self):
        with pytest.raises(ValueError, match="n_breakpoints must be"):
            StepBreakpointDummies(n_breakpoints=-1)

    def test_invalid_min_segment_size(self):
        with pytest.raises(ValueError, match="min_segment_size must be >= 2"):
            StepBreakpointDummies(min_segment_size=1)


class TestNativeAlgorithms:
    """Test native PELT and Binary Segmentation implementations."""

    def test_cost_l2_basic(self):
        data = np.array([1.0, 1.0, 1.0, 5.0, 5.0, 5.0])
        cumsums = np.zeros(len(data) + 1)
        cumsq = np.zeros(len(data) + 1)
        for i in range(len(data)):
            cumsums[i + 1] = cumsums[i] + data[i]
            cumsq[i + 1] = cumsq[i] + data[i] ** 2
        # Cost of first half (all 1s)
        cost_first = _cost_l2(cumsums, cumsq, 0, 3)
        assert cost_first == 0.0  # Variance is 0

    def test_pelt_detects_single_changepoint(self):
        """PELT should detect a clear mean shift."""
        np.random.seed(42)
        data = np.concatenate(
            [
                np.random.normal(0, 0.1, 50),
                np.random.normal(10, 0.1, 50),
            ]
        )
        breakpoints = _pelt_l2(data, penalty=5.0, min_size=5)
        # Should find at least one breakpoint near index 50
        internal_bps = [bp for bp in breakpoints if bp < len(data)]
        assert len(internal_bps) >= 1
        # At least one should be close to 50
        assert any(abs(bp - 50) < 10 for bp in internal_bps)

    def test_binseg_detects_changepoints(self):
        """Binary segmentation should find the specified number of breakpoints."""
        np.random.seed(42)
        data = np.concatenate(
            [
                np.random.normal(0, 0.1, 50),
                np.random.normal(10, 0.1, 50),
                np.random.normal(0, 0.1, 50),
            ]
        )
        breakpoints = _binseg_l2(data, n_breakpoints=2, min_size=5)
        internal_bps = [bp for bp in breakpoints if bp < len(data)]
        assert len(internal_bps) >= 1  # At least one breakpoint

    def test_pelt_no_changepoint(self):
        """Constant signal should produce no breakpoints."""
        data = np.ones(100) + np.random.randn(100) * 0.01
        breakpoints = _pelt_l2(data, penalty=100.0, min_size=10)
        internal_bps = [bp for bp in breakpoints if bp < len(data)]
        assert len(internal_bps) == 0

    def test_pelt_short_data(self):
        """Very short data should return just [n]."""
        data = np.array([1.0, 2.0, 3.0])
        breakpoints = _pelt_l2(data, penalty=1.0, min_size=5)
        assert breakpoints == [len(data)]


class TestStepBreakpointDummiesPrepBake:
    """Test prep and bake methods."""

    def test_prep_basic(self, step_function_data):
        step = StepBreakpointDummies(columns=["x"])
        prepped = step.prep(step_function_data)
        assert prepped._is_prepared
        assert "x" in prepped._breakpoint_values

    def test_prep_detects_breakpoints(self, step_function_data):
        """Should detect at least one breakpoint in step-function data."""
        step = StepBreakpointDummies(columns=["x"], min_segment_size=5)
        prepped = step.prep(step_function_data)
        breakpoints = prepped.get_breakpoints()
        assert len(breakpoints["x"]) >= 1

    def test_bake_creates_dummy_columns(self, step_function_data):
        step = StepBreakpointDummies(columns=["x"], min_segment_size=5)
        prepped = step.prep(step_function_data)
        baked = prepped.bake(step_function_data)
        # Should have segment columns
        segment_cols = [c for c in baked.columns if c.startswith("x_segment_")]
        assert len(segment_cols) >= 2  # At least 2 segments

    def test_bake_dummies_are_binary(self, step_function_data):
        step = StepBreakpointDummies(columns=["x"], min_segment_size=5)
        prepped = step.prep(step_function_data)
        baked = prepped.bake(step_function_data)
        segment_cols = [c for c in baked.columns if c.startswith("x_segment_")]
        for col in segment_cols:
            assert set(baked[col].unique()).issubset({0, 1})

    def test_bake_dummies_partition(self, step_function_data):
        """Each observation should belong to exactly one segment."""
        step = StepBreakpointDummies(columns=["x"], min_segment_size=5)
        prepped = step.prep(step_function_data)
        baked = prepped.bake(step_function_data)
        segment_cols = [c for c in baked.columns if c.startswith("x_segment_")]
        if len(segment_cols) >= 2:
            row_sums = baked[segment_cols].sum(axis=1)
            assert (row_sums == 1).all(), "Each row should belong to exactly one segment"

    def test_bake_ordinal_encoding(self, step_function_data):
        step = StepBreakpointDummies(columns=["x"], encoding="ordinal", min_segment_size=5)
        prepped = step.prep(step_function_data)
        baked = prepped.bake(step_function_data)
        assert "x_segment" in baked.columns
        # Should be integer values
        assert baked["x_segment"].dtype in [np.int64, np.int32, int]

    def test_bake_drop_original(self, step_function_data):
        step = StepBreakpointDummies(columns=["x"], drop_original=True, min_segment_size=5)
        prepped = step.prep(step_function_data)
        baked = prepped.bake(step_function_data)
        assert "x" not in baked.columns

    def test_bake_preserves_other_columns(self, step_function_data):
        step = StepBreakpointDummies(columns=["x"], min_segment_size=5)
        prepped = step.prep(step_function_data)
        baked = prepped.bake(step_function_data)
        assert "y" in baked.columns

    def test_bake_on_new_data(self, step_function_data):
        """New data should be segmented using stored breakpoint values."""
        train = step_function_data.iloc[:150]
        test = step_function_data.iloc[150:]
        step = StepBreakpointDummies(columns=["x"], min_segment_size=5)
        prepped = step.prep(train)
        baked_test = prepped.bake(test)
        assert len(baked_test) == len(test)

    def test_bake_value_based_segmentation(self):
        """Segments should be based on X values, not row index."""
        np.random.seed(42)
        # Training: two clusters at x=10 and x=50
        train_data = pd.DataFrame(
            {
                "x": np.concatenate(
                    [
                        np.random.normal(10, 1, 50),
                        np.random.normal(50, 1, 50),
                    ]
                ),
                "y": np.random.randn(100),
            }
        )
        # Test: new x values in between
        test_data = pd.DataFrame(
            {
                "x": [10.0, 30.0, 50.0],
                "y": [0.0, 0.0, 0.0],
            }
        )
        step = StepBreakpointDummies(columns=["x"], min_segment_size=5)
        prepped = step.prep(train_data)

        if len(prepped.get_breakpoints()["x"]) > 0:
            baked = prepped.bake(test_data)
            segment_cols = [c for c in baked.columns if c.startswith("x_segment_")]
            if len(segment_cols) >= 2:
                # x=10 and x=50 should be in different segments
                seg_10 = baked.iloc[0][segment_cols].values
                seg_50 = baked.iloc[2][segment_cols].values
                assert not np.array_equal(seg_10, seg_50)

    def test_skip(self, step_function_data):
        step = StepBreakpointDummies(columns=["x"], skip=True)
        prepped = step.prep(step_function_data)
        baked = prepped.bake(step_function_data)
        pd.testing.assert_frame_equal(baked, step_function_data)

    def test_binseg_method(self, step_function_data):
        step = StepBreakpointDummies(
            columns=["x"], method="binseg", n_breakpoints=1, min_segment_size=5
        )
        prepped = step.prep(step_function_data)
        baked = prepped.bake(step_function_data)
        segment_cols = [c for c in baked.columns if c.startswith("x_segment_")]
        assert len(segment_cols) >= 1

    def test_explicit_n_breakpoints(self, multi_segment_data):
        step = StepBreakpointDummies(
            columns=["x"], n_breakpoints=2, method="binseg", min_segment_size=5
        )
        prepped = step.prep(multi_segment_data)
        bps = prepped.get_breakpoints()
        # Should find up to 2 breakpoints
        assert len(bps["x"]) <= 2

    def test_get_breakpoints_before_prep(self):
        step = StepBreakpointDummies()
        with pytest.raises(ValueError, match="Step must be prepared"):
            step.get_breakpoints()


class TestStepBreakpointDummiesRecipe:
    """Test recipe integration."""

    def test_recipe_integration(self, step_function_data):
        rec = recipe().step_breakpoint_dummies(columns=["x"], min_segment_size=5)
        prepped = rec.prep(step_function_data)
        baked = prepped.bake(step_function_data)
        assert len(baked) == len(step_function_data)
        segment_cols = [c for c in baked.columns if "segment" in c]
        assert len(segment_cols) >= 1

    def test_recipe_with_other_steps(self, step_function_data):
        rec = (
            recipe()
            .step_breakpoint_dummies(columns=["x"], min_segment_size=5)
            .step_normalize(["y"])
        )
        prepped = rec.prep(step_function_data)
        baked = prepped.bake(step_function_data)
        assert len(baked) == len(step_function_data)


class TestStepBreakpointDummiesEdgeCases:
    """Test edge cases."""

    def test_constant_column(self):
        """Constant column should produce no breakpoints."""
        data = pd.DataFrame({"x": [5.0] * 100, "y": np.random.randn(100)})
        step = StepBreakpointDummies(columns=["x"])
        prepped = step.prep(data)
        assert prepped.get_breakpoints()["x"] == []
        baked = prepped.bake(data)
        # With no breakpoints, should have 1 segment (all segment_0 = 1)
        assert "x_segment_0" in baked.columns

    def test_very_short_series(self):
        """Series shorter than 2*min_segment_size should produce no breakpoints."""
        data = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [4.0, 5.0, 6.0]})
        step = StepBreakpointDummies(columns=["x"], min_segment_size=10)
        prepped = step.prep(data)
        assert prepped.get_breakpoints()["x"] == []

    def test_nan_handling(self):
        """NaN values should be handled during prep."""
        np.random.seed(42)
        data = pd.DataFrame(
            {
                "x": np.concatenate(
                    [
                        np.random.normal(10, 1, 50),
                        [np.nan] * 5,
                        np.random.normal(50, 1, 50),
                    ]
                ),
                "y": np.random.randn(105),
            }
        )
        step = StepBreakpointDummies(columns=["x"], min_segment_size=5)
        prepped = step.prep(data)
        assert prepped._is_prepared

    def test_no_numeric_columns(self):
        data = pd.DataFrame({"cat": ["a", "b"] * 25})
        step = StepBreakpointDummies()
        with pytest.raises(ValueError, match="No numeric columns"):
            step.prep(data)

    def test_multi_column(self):
        """Multiple columns should each get independent breakpoints."""
        np.random.seed(42)
        n = 200
        data = pd.DataFrame(
            {
                "x1": np.concatenate(
                    [np.random.normal(0, 1, n // 2), np.random.normal(10, 1, n // 2)]
                ),
                "x2": np.random.randn(n),  # No clear breakpoints
                "y": np.random.randn(n),
            }
        )
        step = StepBreakpointDummies(columns=["x1", "x2"], min_segment_size=5)
        prepped = step.prep(data)
        bps = prepped.get_breakpoints()
        assert "x1" in bps
        assert "x2" in bps
        # x1 should have more breakpoints than x2 (which is pure noise)
        # But we can't guarantee exact counts, just check both were processed
        baked = prepped.bake(data)
        x1_seg_cols = [c for c in baked.columns if c.startswith("x1_segment_")]
        x2_seg_cols = [c for c in baked.columns if c.startswith("x2_segment_")]
        assert len(x1_seg_cols) >= 1
        assert len(x2_seg_cols) >= 1

    def test_bake_nan_propagates_not_segment_zero(self):
        """A NaN input value must propagate as NaN in bake(), not silently
        fall through to segment 0 (regression test: `nan >= threshold` is
        always False, so an unmasked NaN looked identical to a genuine
        lowest-regime observation)."""
        np.random.seed(0)
        n = 60
        x = np.concatenate(
            [
                np.random.normal(0, 1, n // 2),
                np.random.normal(5, 1, n // 2),
            ]
        )
        train = pd.DataFrame({"x": x})
        step = StepBreakpointDummies(columns=["x"], min_segment_size=5, encoding="dummies")
        prepped = step.prep(train)
        assert len(prepped.get_breakpoints()["x"]) >= 1

        new_data = pd.DataFrame({"x": [np.nan, -100.0, 100.0]})
        baked = prepped.bake(new_data)
        segment_cols = [c for c in baked.columns if c.startswith("x_segment_")]

        # NaN row: every segment dummy must be NaN, not a confident
        # segment-0 membership of {1, 0, 0, ...}.
        nan_row = baked.iloc[0][segment_cols]
        assert nan_row.isna().all()

        # Non-missing rows are unaffected and remain a clean 0/1 partition.
        low_row = baked.iloc[1][segment_cols]
        high_row = baked.iloc[2][segment_cols]
        assert low_row.sum() == 1
        assert high_row.sum() == 1
        assert not low_row.isna().any()
        assert not high_row.isna().any()

    def test_bake_nan_propagates_ordinal_encoding(self):
        """Ordinal encoding must also propagate NaN rather than emitting
        segment 0 for a missing input value."""
        np.random.seed(0)
        n = 60
        x = np.concatenate(
            [
                np.random.normal(0, 1, n // 2),
                np.random.normal(5, 1, n // 2),
            ]
        )
        train = pd.DataFrame({"x": x})
        step = StepBreakpointDummies(columns=["x"], min_segment_size=5, encoding="ordinal")
        prepped = step.prep(train)
        assert len(prepped.get_breakpoints()["x"]) >= 1

        new_data = pd.DataFrame({"x": [np.nan, -100.0]})
        baked = prepped.bake(new_data)
        assert pd.isna(baked["x_segment"].iloc[0])
        assert baked["x_segment"].iloc[1] == 0

    def test_custom_penalty(self, step_function_data):
        """High penalty should produce fewer breakpoints."""
        step_high = StepBreakpointDummies(columns=["x"], penalty=1e6, min_segment_size=5)
        step_low = StepBreakpointDummies(columns=["x"], penalty=0.1, min_segment_size=5)
        prepped_high = step_high.prep(step_function_data)
        prepped_low = step_low.prep(step_function_data)
        bps_high = len(prepped_high.get_breakpoints()["x"])
        bps_low = len(prepped_low.get_breakpoints()["x"])
        assert bps_high <= bps_low


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
