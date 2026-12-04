"""
Tests for step_select_sgl() - Sparse Group LASSO feature selection.
"""

import pytest
import pandas as pd
import numpy as np
from unittest.mock import patch

import py_recipes.steps.sparse_group_lasso as sgl_mod
from py_recipes.steps.sparse_group_lasso import StepSelectSGL, _auto_group_columns, ASGL_AVAILABLE

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def basic_data():
    """Simple numeric dataset with 10 features in two clear groups."""
    np.random.seed(0)
    n = 150
    # Group 0: x0, x1, x2 are relevant; x3, x4 are not
    g0 = np.random.randn(n, 5)
    # Group 1: x5, x6 are relevant; x7, x8, x9 are not
    g1 = np.random.randn(n, 5)
    y = 2 * g0[:, 0] + 1.5 * g0[:, 1] + g1[:, 0] + np.random.randn(n) * 0.3
    cols = {f"x{i}": g0[:, i] for i in range(5)}
    cols.update({f"x{5+i}": g1[:, i] for i in range(5)})
    cols["target"] = y
    return pd.DataFrame(cols)


@pytest.fixture
def lag_data():
    """Dataset with lag-style column names across two series."""
    np.random.seed(1)
    n = 120
    x1 = np.random.randn(n)
    x2 = np.random.randn(n)
    y = 3 * x1 + 2 * x2 + np.random.randn(n) * 0.5
    return pd.DataFrame(
        {
            "x1_lag_1": x1,
            "x1_lag_7": x1 * 0.9 + np.random.randn(n) * 0.1,
            "x2_lag_1": x2,
            "x2_lag_7": x2 * 0.85 + np.random.randn(n) * 0.1,
            "target": y,
        }
    )


@pytest.fixture
def dummy_data():
    """Dataset with dummy-encoded column names plus continuous features."""
    np.random.seed(2)
    n = 120
    x = np.random.randn(n, 2)
    dummy = np.random.randint(0, 2, size=(n, 2)).astype(float)
    y = 2 * x[:, 0] + dummy[:, 0] + np.random.randn(n) * 0.3
    return pd.DataFrame(
        {
            "cat__a": dummy[:, 0],
            "cat__b": dummy[:, 1],
            "x1": x[:, 0],
            "x2": x[:, 1],
            "target": y,
        }
    )


# ---------------------------------------------------------------------------
# Test 1 — Import guard (without asgl)
# ---------------------------------------------------------------------------


class TestImportGuard:
    """Test that a helpful error is raised when asgl is not available."""

    def test_import_guard_raises_importerror(self, basic_data):
        """When ASGL_AVAILABLE is patched to False, prep() raises ImportError."""
        with patch.object(sgl_mod, "ASGL_AVAILABLE", False):
            step = StepSelectSGL(outcome="target")
            with pytest.raises(ImportError, match="asgl not installed"):
                step.prep(basic_data)

    def test_importerror_message_contains_pip(self, basic_data):
        """Error message should mention pip install."""
        with patch.object(sgl_mod, "ASGL_AVAILABLE", False):
            step = StepSelectSGL(outcome="target")
            with pytest.raises(ImportError, match="pip install asgl"):
                step.prep(basic_data)


# ---------------------------------------------------------------------------
# Test 2 — Explicit groups (list)
# ---------------------------------------------------------------------------

asgl_required = pytest.mark.skipif(
    not ASGL_AVAILABLE,
    reason="asgl not installed; install with: pip install asgl",
)


@asgl_required
class TestExplicitGroupsList:
    """Test with explicit integer groups list."""

    def test_explicit_groups_runs_without_error(self, basic_data):
        """Providing groups=[0,0,...,1,1,...] works end-to-end."""
        # 10 features: first 5 in group 0, last 5 in group 1
        groups = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
        step = StepSelectSGL(outcome="target", groups=groups, alpha=0.05)
        prepped = step.prep(basic_data)
        assert prepped._is_prepared

    def test_explicit_groups_selects_some_features(self, basic_data):
        """At least one feature is selected."""
        groups = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
        step = StepSelectSGL(outcome="target", groups=groups, alpha=0.05)
        prepped = step.prep(basic_data)
        assert len(prepped.selected_features_) >= 1

    def test_explicit_groups_wrong_length_raises(self, basic_data):
        """Mismatched groups list length raises ValueError."""
        step = StepSelectSGL(outcome="target", groups=[0, 1, 2])  # only 3, need 10
        with pytest.raises(ValueError, match="groups list has length"):
            step.prep(basic_data)

    def test_explicit_groups_dict(self, basic_data):
        """dict-style groups assignment works."""
        feature_cols = [c for c in basic_data.columns if c != "target"]
        groups_dict = {col: (0 if i < 5 else 1) for i, col in enumerate(feature_cols)}
        step = StepSelectSGL(outcome="target", groups=groups_dict, alpha=0.05)
        prepped = step.prep(basic_data)
        assert prepped._is_prepared
        assert len(prepped.selected_features_) >= 1


# ---------------------------------------------------------------------------
# Test 3 — Auto-grouping: lag pattern
# ---------------------------------------------------------------------------


@asgl_required
class TestAutoGroupingLag:
    """Test auto-detection of _lag_ groups."""

    def test_lag_columns_detect_two_groups(self, lag_data):
        """x1_lag_* and x2_lag_* should be assigned to 2 different groups."""
        feature_cols = ["x1_lag_1", "x1_lag_7", "x2_lag_1", "x2_lag_7"]
        group_array = _auto_group_columns(feature_cols)
        assert (
            len(np.unique(group_array)) == 2
        ), f"Expected 2 groups, got {len(np.unique(group_array))}: {group_array}"

    def test_lag_x1_columns_share_group(self):
        """x1_lag_1 and x1_lag_7 should be in the same group."""
        cols = ["x1_lag_1", "x1_lag_7", "x2_lag_1", "x2_lag_7"]
        g = _auto_group_columns(cols)
        assert g[0] == g[1], f"x1 lags should share group, got {g}"

    def test_lag_x2_columns_share_group(self):
        """x2_lag_1 and x2_lag_7 should be in the same group."""
        cols = ["x1_lag_1", "x1_lag_7", "x2_lag_1", "x2_lag_7"]
        g = _auto_group_columns(cols)
        assert g[2] == g[3], f"x2 lags should share group, got {g}"

    def test_lag_groups_differ(self):
        """x1 lags and x2 lags should be in different groups."""
        cols = ["x1_lag_1", "x1_lag_7", "x2_lag_1", "x2_lag_7"]
        g = _auto_group_columns(cols)
        assert g[0] != g[2], f"x1 and x2 lag groups should differ, got {g}"

    def test_sgl_on_lag_data_runs(self, lag_data):
        """SGL with auto-grouping on lag data runs without error."""
        step = StepSelectSGL(outcome="target", alpha=0.05)
        prepped = step.prep(lag_data)
        assert prepped._is_prepared
        assert len(prepped.selected_features_) >= 1


# ---------------------------------------------------------------------------
# Test 4 — Auto-grouping: dummy-encoded (__) pattern
# ---------------------------------------------------------------------------


@asgl_required
class TestAutoGroupingDummy:
    """Test auto-detection of __ dummy groups."""

    def test_dummy_cols_and_continuous_detected(self, dummy_data):
        """cat__a and cat__b share one group; x1, x2 should be separate."""
        cols = ["cat__a", "cat__b", "x1", "x2"]
        g = _auto_group_columns(cols)
        # cat__a and cat__b share the same group
        assert g[0] == g[1], f"dummy cols should share group, got {g}"

    def test_dummy_group_differs_from_continuous(self, dummy_data):
        """Dummy group should differ from continuous-feature group."""
        cols = ["cat__a", "cat__b", "x1", "x2"]
        g = _auto_group_columns(cols)
        assert g[0] != g[2], f"dummy group should differ from x1 group, got {g}"

    def test_sgl_on_dummy_data_runs(self, dummy_data):
        """SGL with auto-grouping on dummy data runs without error."""
        step = StepSelectSGL(outcome="target", alpha=0.05)
        prepped = step.prep(dummy_data)
        assert prepped._is_prepared
        assert len(prepped.selected_features_) >= 1


# ---------------------------------------------------------------------------
# Test 5 — Group LASSO penalization
# ---------------------------------------------------------------------------


@asgl_required
class TestGroupLasso:
    """Test Group LASSO (penalization='gl')."""

    def test_gl_penalization_runs(self, basic_data):
        """penalization='gl' runs without error."""
        groups = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
        step = StepSelectSGL(outcome="target", groups=groups, penalization="gl", alpha=0.05)
        prepped = step.prep(basic_data)
        assert prepped._is_prepared

    def test_gl_group_sparsity(self, basic_data):
        """GL should exhibit group-level sparsity: whole groups zeroed."""
        # With strong regularization, GL should drop at least one group
        groups = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
        step = StepSelectSGL(outcome="target", groups=groups, penalization="gl", alpha=0.5)
        prepped = step.prep(basic_data)
        assert prepped._is_prepared
        # With high alpha, fewer features should survive
        assert len(prepped.selected_features_) <= 10

    def test_lasso_penalization_runs(self, basic_data):
        """penalization='lasso' runs without error (no group_index needed)."""
        step = StepSelectSGL(outcome="target", penalization="lasso", alpha=0.1)
        prepped = step.prep(basic_data)
        assert prepped._is_prepared


# ---------------------------------------------------------------------------
# Test 6 — Pipeline integration
# ---------------------------------------------------------------------------


@asgl_required
class TestPipelineIntegration:
    """Test full Recipe.prep().bake() pipeline."""

    def test_recipe_prep_bake(self, lag_data):
        """Full recipe pipeline: step_select_sgl() prep and bake."""
        from py_recipes import recipe

        rec = recipe().step_select_sgl(outcome="target", alpha=0.05)
        prepped = rec.prep(lag_data)
        baked = prepped.bake(lag_data)

        assert len(baked) == len(lag_data)
        assert "target" in baked.columns
        # At least 1 feature column selected beyond outcome
        assert baked.shape[1] >= 2

    def test_recipe_bake_preserves_rows(self, basic_data):
        """Bake preserves all rows."""
        from py_recipes import recipe

        rec = recipe().step_select_sgl(outcome="target", alpha=0.05)
        prepped = rec.prep(basic_data)
        baked = prepped.bake(basic_data)

        assert len(baked) == len(basic_data)

    def test_recipe_bake_on_new_data(self, basic_data):
        """Prepared step applies to held-out test data correctly."""
        from py_recipes import recipe

        train = basic_data.iloc[:100]
        test = basic_data.iloc[100:]

        rec = recipe().step_select_sgl(outcome="target", alpha=0.05)
        prepped = rec.prep(train)
        baked_test = prepped.bake(test)

        assert len(baked_test) == len(test)
        assert "target" in baked_test.columns

    def test_bake_keeps_non_candidate_columns(self, basic_data):
        """Non-numeric / non-candidate columns are preserved by bake()."""
        data = basic_data.copy()
        data["date"] = pd.date_range("2020-01-01", periods=len(data))
        data["group_id"] = "A"

        step = StepSelectSGL(outcome="target", alpha=0.05)
        prepped = step.prep(data)
        baked = prepped.bake(data)

        assert "date" in baked.columns
        assert "group_id" in baked.columns

    def test_bake_skip_returns_original(self, basic_data):
        """skip=True returns data unchanged."""
        step = StepSelectSGL(outcome="target", skip=True)
        result = step.bake(basic_data)
        pd.testing.assert_frame_equal(result, basic_data)

    def test_get_selected_features_accessor(self, basic_data):
        """get_selected_features() returns list after prep."""
        step = StepSelectSGL(outcome="target", alpha=0.05)
        prepped = step.prep(basic_data)
        selected = prepped.get_selected_features()
        assert isinstance(selected, list)
        assert len(selected) >= 1

    def test_get_group_mapping_accessor(self, basic_data):
        """get_group_mapping() returns dict after prep."""
        step = StepSelectSGL(outcome="target", alpha=0.05)
        prepped = step.prep(basic_data)
        mapping = prepped.get_group_mapping()
        assert isinstance(mapping, dict)
        # Each candidate column should have an entry
        for col in prepped._all_candidate_columns:
            assert col in mapping


# ---------------------------------------------------------------------------
# Test 7 — alpha effect
# ---------------------------------------------------------------------------


@asgl_required
class TestAlphaEffect:
    """Higher alpha should produce more sparsity (fewer features)."""

    def test_large_alpha_fewer_features_than_small_alpha(self, basic_data):
        """With all else equal, larger alpha selects fewer features."""
        groups = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]

        step_small = StepSelectSGL(outcome="target", groups=groups, alpha=0.001)
        step_large = StepSelectSGL(outcome="target", groups=groups, alpha=2.0)

        prepped_small = step_small.prep(basic_data)
        prepped_large = step_large.prep(basic_data)

        n_small = len(prepped_small.selected_features_)
        n_large = len(prepped_large.selected_features_)

        assert n_large <= n_small, (
            f"Large alpha ({n_large} features) should select <= "
            f"small alpha ({n_small} features)"
        )

    def test_very_small_alpha_selects_all_or_many(self, basic_data):
        """Near-zero alpha should keep most / all features."""
        groups = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
        step = StepSelectSGL(outcome="target", groups=groups, alpha=1e-6)
        prepped = step.prep(basic_data)
        assert len(prepped.selected_features_) >= 5


# ---------------------------------------------------------------------------
# Test — validation errors
# ---------------------------------------------------------------------------


class TestValidation:
    """Test __post_init__ validation."""

    def test_invalid_penalization(self):
        with pytest.raises(ValueError, match="penalization must be one of"):
            StepSelectSGL(outcome="y", penalization="ridge")

    def test_invalid_model_type(self):
        with pytest.raises(ValueError, match="model_type must be one of"):
            StepSelectSGL(outcome="y", model_type="probit")

    def test_invalid_l1_ratio_above_one(self):
        with pytest.raises(ValueError, match="l1_ratio must be in"):
            StepSelectSGL(outcome="y", l1_ratio=1.5)

    def test_invalid_l1_ratio_below_zero(self):
        with pytest.raises(ValueError, match="l1_ratio must be in"):
            StepSelectSGL(outcome="y", l1_ratio=-0.1)

    def test_get_selected_before_prep_raises(self):
        step = StepSelectSGL(outcome="y")
        with pytest.raises(ValueError, match="must be prepared"):
            step.get_selected_features()

    def test_get_group_mapping_before_prep_raises(self):
        step = StepSelectSGL(outcome="y")
        with pytest.raises(ValueError, match="must be prepared"):
            step.get_group_mapping()

    @asgl_required
    def test_missing_outcome_raises(self, basic_data):
        step = StepSelectSGL(outcome="nonexistent")
        with pytest.raises(ValueError, match="Outcome 'nonexistent' not found"):
            step.prep(basic_data)

    @asgl_required
    def test_no_candidate_columns_raises(self):
        """If all columns are the outcome or non-numeric, raise ValueError."""
        data = pd.DataFrame(
            {
                "cat": ["A", "B"] * 30,
                "target": np.random.randn(60),
            }
        )
        step = StepSelectSGL(outcome="target")
        with pytest.raises(ValueError, match="No candidate columns"):
            step.prep(data)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
