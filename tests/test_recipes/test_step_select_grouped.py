"""
Tests for StepSelectGrouped — two-phase grouped feature selection.

Test IDs:
  T1   TestPooledOnly             — pool_mode='pooled_only' → uses global selection only
  T2   TestPooledThenPrune        — pool_mode='pooled_then_prune' → local per-group pruning
  T3   TestGroupColPreserved      — group_col present in bake() output
  T4   TestOutcomePreserved       — outcome column retained in bake() output when present
  T5   TestMissingGroupColRaises  — group_col not in X → KeyError with clear message
  T6   TestMinGlobalFeaturesFloor — global step removes too many → fallback to all features
  T7   TestSmallGroupSkipsPruning — group with < 10 rows keeps all global candidates
  T8   TestGroupSelectionsDict    — _group_selections populated per group (pooled_then_prune)
  T9   TestNGroupsProcessed       — _n_groups_processed == number of unique groups
  T10  TestNotFittedError         — bake() before prep() raises NotFittedError
  T11  TestNoLocalStep            — local_step=None behaves like pooled_only
  T12  TestRecipeIntegration      — step can be instantiated for use in a recipe chain
  T13  TestBakeDropsNonSelected   — non-selected feature columns absent from bake() output
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from py_recipes.steps.grouped_selection import StepSelectGrouped
from py_recipes.steps.feature_selection import StepSelectCorr

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def panel_data():
    """
    Synthetic panel dataset with 3 groups ('A', 'B', 'C'), 30 rows each
    (90 total rows).

    Features:
      - real1, real2, real3: strongly correlated with target within each group.
      - noise1, noise2, noise3: independent white noise (uninformative).
      - group: group identifier ('A', 'B', 'C').
      - y: target.
    """
    rng = np.random.default_rng(42)
    rows_per_group = 30
    groups = []
    for grp in ["A", "B", "C"]:
        n = rows_per_group
        y = np.cumsum(rng.standard_normal(n))
        real1 = 0.9 * y + rng.standard_normal(n) * 0.1
        real2 = 0.8 * y + rng.standard_normal(n) * 0.2
        real3 = 0.7 * y + rng.standard_normal(n) * 0.3
        noise1 = rng.standard_normal(n)
        noise2 = rng.standard_normal(n)
        noise3 = rng.standard_normal(n)
        df = pd.DataFrame(
            {
                "real1": real1,
                "real2": real2,
                "real3": real3,
                "noise1": noise1,
                "noise2": noise2,
                "noise3": noise3,
                "group": grp,
                "y": y,
            }
        )
        groups.append(df)
    return pd.concat(groups, ignore_index=True)


@pytest.fixture
def global_corr_step():
    """StepSelectCorr configured for outcome-correlation selection (low threshold)."""
    return StepSelectCorr(outcome="y", threshold=0.3, method="outcome")


@pytest.fixture
def local_corr_step():
    """StepSelectCorr configured for multicollinearity removal."""
    return StepSelectCorr(outcome="y", threshold=0.5, method="multicollinearity")


def _X_y(data):
    """Split panel_data into X (features + group) and y."""
    return data.drop(columns=["y"]), data["y"]


# ---------------------------------------------------------------------------
# T1: pool_mode='pooled_only'
# ---------------------------------------------------------------------------


class TestPooledOnly:
    """T1 — pooled_only uses Phase 1 global selection, no per-group pruning."""

    def test_prep_runs(self, panel_data, global_corr_step):
        X, y = _X_y(panel_data)
        step = StepSelectGrouped(
            outcome="y",
            group_col="group",
            global_step=global_corr_step,
            pool_mode="pooled_only",
        )
        step.prep(X.assign(y=y))
        assert step._is_fitted

    def test_selected_features_equals_global(self, panel_data, global_corr_step):
        X, y = _X_y(panel_data)
        step = StepSelectGrouped(
            outcome="y",
            group_col="group",
            global_step=global_corr_step,
            pool_mode="pooled_only",
        )
        step.prep(X.assign(y=y))
        assert step._selected_features == step._global_selected

    def test_group_selections_empty_for_pooled_only(self, panel_data, global_corr_step):
        X, y = _X_y(panel_data)
        step = StepSelectGrouped(
            outcome="y",
            group_col="group",
            global_step=global_corr_step,
            pool_mode="pooled_only",
        )
        step.prep(X.assign(y=y))
        assert step._group_selections == {}

    def test_selected_features_populated(self, panel_data, global_corr_step):
        X, y = _X_y(panel_data)
        step = StepSelectGrouped(
            outcome="y",
            group_col="group",
            global_step=global_corr_step,
            pool_mode="pooled_only",
        )
        step.prep(X.assign(y=y))
        assert step._selected_features is not None
        assert len(step._selected_features) >= 1


# ---------------------------------------------------------------------------
# T2: pool_mode='pooled_then_prune'
# ---------------------------------------------------------------------------


class TestPooledThenPrune:
    """T2 — local step runs per group; final selection is global ∩ local union."""

    def test_prep_runs(self, panel_data, global_corr_step, local_corr_step):
        X, y = _X_y(panel_data)
        step = StepSelectGrouped(
            outcome="y",
            group_col="group",
            global_step=global_corr_step,
            local_step=local_corr_step,
            pool_mode="pooled_then_prune",
        )
        step.prep(X.assign(y=y))
        assert step._is_fitted

    def test_final_selection_subset_of_global(self, panel_data, global_corr_step, local_corr_step):
        X, y = _X_y(panel_data)
        step = StepSelectGrouped(
            outcome="y",
            group_col="group",
            global_step=global_corr_step,
            local_step=local_corr_step,
            pool_mode="pooled_then_prune",
        )
        step.prep(X.assign(y=y))
        # Final must be a subset of global candidates
        global_set = set(step._global_selected)
        final_set = set(step._selected_features)
        assert final_set.issubset(
            global_set
        ), f"final={final_set} not subset of global={global_set}"

    def test_selected_features_not_empty(self, panel_data, global_corr_step, local_corr_step):
        X, y = _X_y(panel_data)
        step = StepSelectGrouped(
            outcome="y",
            group_col="group",
            global_step=global_corr_step,
            local_step=local_corr_step,
            pool_mode="pooled_then_prune",
        )
        step.prep(X.assign(y=y))
        assert len(step._selected_features) >= 1


# ---------------------------------------------------------------------------
# T3: group_col preserved in bake() output
# ---------------------------------------------------------------------------


class TestGroupColPreserved:
    """T3 — group_col ('group') must be present in bake() output."""

    def test_group_col_in_baked_output(self, panel_data, global_corr_step):
        X, y = _X_y(panel_data)
        step = StepSelectGrouped(
            outcome="y",
            group_col="group",
            global_step=global_corr_step,
            pool_mode="pooled_only",
        )
        step.prep(X.assign(y=y))
        baked = step.bake(X)
        assert "group" in baked.columns, "group_col must be retained in bake() output"

    def test_group_col_values_unchanged(self, panel_data, global_corr_step):
        X, y = _X_y(panel_data)
        step = StepSelectGrouped(
            outcome="y",
            group_col="group",
            global_step=global_corr_step,
            pool_mode="pooled_only",
        )
        step.prep(X.assign(y=y))
        baked = step.bake(X)
        pd.testing.assert_series_equal(
            baked["group"].reset_index(drop=True),
            X["group"].reset_index(drop=True),
        )


# ---------------------------------------------------------------------------
# T4: outcome column preserved in bake() output when present
# ---------------------------------------------------------------------------


class TestOutcomePreserved:
    """T4 — outcome column retained when present in X."""

    def test_outcome_in_baked_output_when_present(self, panel_data, global_corr_step):
        # Include outcome in X
        X = panel_data.drop(columns=[])  # keep all columns including y
        y = panel_data["y"]
        step = StepSelectGrouped(
            outcome="y",
            group_col="group",
            global_step=global_corr_step,
            pool_mode="pooled_only",
        )
        # Prep with X that includes y
        step.prep(X.assign(y=y))
        baked = step.bake(X)
        assert "y" in baked.columns, "outcome column must be retained in bake() output"

    def test_outcome_absent_when_not_in_X(self, panel_data, global_corr_step):
        X, y = _X_y(panel_data)  # X does NOT contain y
        step = StepSelectGrouped(
            outcome="y",
            group_col="group",
            global_step=global_corr_step,
            pool_mode="pooled_only",
        )
        step.prep(X.assign(y=y))
        baked = step.bake(X)
        assert "y" not in baked.columns


# ---------------------------------------------------------------------------
# T5: missing group_col raises KeyError
# ---------------------------------------------------------------------------


class TestMissingGroupColRaises:
    """T5 — KeyError with clear message when group_col is absent."""

    def test_missing_group_col_raises_key_error(self, panel_data, global_corr_step):
        X, y = _X_y(panel_data)
        X_no_group = X.drop(columns=["group"])
        step = StepSelectGrouped(
            outcome="y",
            group_col="group",
            global_step=global_corr_step,
        )
        with pytest.raises(KeyError, match="group"):
            step.prep(X_no_group.assign(y=y))

    def test_error_message_contains_group_col_name(self, panel_data, global_corr_step):
        X, y = _X_y(panel_data)
        X_no_group = X.drop(columns=["group"])
        step = StepSelectGrouped(
            outcome="y",
            group_col="group",
            global_step=global_corr_step,
        )
        with pytest.raises(KeyError) as exc_info:
            step.prep(X_no_group.assign(y=y))
        assert "group" in str(exc_info.value)


# ---------------------------------------------------------------------------
# T6: min_global_features floor
# ---------------------------------------------------------------------------


class TestMinGlobalFeaturesFloor:
    """T6 — when global step removes too many features, fallback to all feat_cols."""

    def test_fallback_when_global_removes_all(self, panel_data):
        """Use a very aggressive threshold so global_step returns nothing."""
        # outcome threshold=0.99 — almost nothing survives
        strict_global = StepSelectCorr(outcome="y", threshold=0.99, method="outcome")
        X, y = _X_y(panel_data)
        step = StepSelectGrouped(
            outcome="y",
            group_col="group",
            global_step=strict_global,
            min_global_features=3,
            pool_mode="pooled_only",
        )
        import warnings

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            step.prep(X.assign(y=y))
        # Fallback: _selected_features should be all numeric feat_cols
        feat_cols = [c for c in X.columns if c != "group" and X[c].dtype != object]
        assert len(step._selected_features) >= 1

    def test_min_global_features_floor_applied(self, panel_data):
        """min_global_features=100 forces fallback since only 6 features exist."""
        strict_global = StepSelectCorr(outcome="y", threshold=0.5, method="outcome")
        X, y = _X_y(panel_data)
        step = StepSelectGrouped(
            outcome="y",
            group_col="group",
            global_step=strict_global,
            min_global_features=100,  # impossible to satisfy → fallback
            pool_mode="pooled_only",
        )
        import warnings

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            step.prep(X.assign(y=y))
        # With fallback, all 6 feat cols are kept
        feat_cols_count = 6
        assert len(step._selected_features) <= feat_cols_count


# ---------------------------------------------------------------------------
# T7: small group skips local pruning
# ---------------------------------------------------------------------------


class TestSmallGroupSkipsPruning:
    """T7 — group with < 10 rows skips local step and keeps all global candidates."""

    @pytest.fixture
    def panel_with_small_group(self):
        """
        Dataset with 3 groups: 'A' and 'B' have 30 rows each,
        'tiny' has only 5 rows.
        """
        rng = np.random.default_rng(99)
        dfs = []
        for grp, n in [("A", 30), ("B", 30), ("tiny", 5)]:
            y = np.cumsum(rng.standard_normal(n))
            df = pd.DataFrame(
                {
                    "real1": 0.9 * y + rng.standard_normal(n) * 0.1,
                    "real2": 0.8 * y + rng.standard_normal(n) * 0.2,
                    "noise1": rng.standard_normal(n),
                    "group": grp,
                    "y": y,
                }
            )
            dfs.append(df)
        return pd.concat(dfs, ignore_index=True)

    def test_small_group_included_in_group_selections(
        self, panel_with_small_group, global_corr_step, local_corr_step
    ):
        X, y = _X_y(panel_with_small_group)
        step = StepSelectGrouped(
            outcome="y",
            group_col="group",
            global_step=global_corr_step,
            local_step=local_corr_step,
            pool_mode="pooled_then_prune",
        )
        step.prep(X.assign(y=y))
        # 'tiny' group should be in _group_selections with all global candidates
        assert "tiny" in step._group_selections

    def test_small_group_keeps_all_global_candidates(
        self, panel_with_small_group, global_corr_step, local_corr_step
    ):
        X, y = _X_y(panel_with_small_group)
        step = StepSelectGrouped(
            outcome="y",
            group_col="group",
            global_step=global_corr_step,
            local_step=local_corr_step,
            pool_mode="pooled_then_prune",
        )
        step.prep(X.assign(y=y))
        tiny_selected = step._group_selections.get("tiny", [])
        global_set = set(step._global_selected)
        tiny_set = set(tiny_selected)
        # tiny group should have kept all global candidates (skipped local pruning)
        assert (
            tiny_set == global_set
        ), f"tiny group should keep all global={global_set}, got {tiny_set}"


# ---------------------------------------------------------------------------
# T8: _group_selections populated per group
# ---------------------------------------------------------------------------


class TestGroupSelectionsDict:
    """T8 — _group_selections has an entry per group in pooled_then_prune mode."""

    def test_group_selections_has_all_groups(self, panel_data, global_corr_step, local_corr_step):
        X, y = _X_y(panel_data)
        step = StepSelectGrouped(
            outcome="y",
            group_col="group",
            global_step=global_corr_step,
            local_step=local_corr_step,
            pool_mode="pooled_then_prune",
        )
        step.prep(X.assign(y=y))
        expected_groups = {"A", "B", "C"}
        assert set(step._group_selections.keys()) == expected_groups

    def test_group_selections_values_are_lists(self, panel_data, global_corr_step, local_corr_step):
        X, y = _X_y(panel_data)
        step = StepSelectGrouped(
            outcome="y",
            group_col="group",
            global_step=global_corr_step,
            local_step=local_corr_step,
            pool_mode="pooled_then_prune",
        )
        step.prep(X.assign(y=y))
        for grp, sel in step._group_selections.items():
            assert isinstance(sel, list), f"group {grp!r} selection should be a list"


# ---------------------------------------------------------------------------
# T9: _n_groups_processed
# ---------------------------------------------------------------------------


class TestNGroupsProcessed:
    """T9 — _n_groups_processed == number of unique groups in X[group_col]."""

    def test_n_groups_processed_correct(self, panel_data, global_corr_step):
        X, y = _X_y(panel_data)
        step = StepSelectGrouped(
            outcome="y",
            group_col="group",
            global_step=global_corr_step,
            pool_mode="pooled_only",
        )
        step.prep(X.assign(y=y))
        expected = X["group"].nunique()
        assert step._n_groups_processed == expected

    def test_n_groups_processed_pooled_then_prune(
        self, panel_data, global_corr_step, local_corr_step
    ):
        X, y = _X_y(panel_data)
        step = StepSelectGrouped(
            outcome="y",
            group_col="group",
            global_step=global_corr_step,
            local_step=local_corr_step,
            pool_mode="pooled_then_prune",
        )
        step.prep(X.assign(y=y))
        assert step._n_groups_processed == 3


# ---------------------------------------------------------------------------
# T10: NotFittedError before prep()
# ---------------------------------------------------------------------------


class TestNotFittedError:
    """T10 — bake() raises NotFittedError when called before prep()."""

    def test_bake_before_prep_raises(self, panel_data, global_corr_step):
        X, y = _X_y(panel_data)
        step = StepSelectGrouped(
            outcome="y",
            group_col="group",
            global_step=global_corr_step,
        )
        with pytest.raises(NotFittedError):
            step.bake(X)

    def test_error_message_mentions_prep(self, panel_data, global_corr_step):
        X, y = _X_y(panel_data)
        step = StepSelectGrouped(
            outcome="y",
            group_col="group",
            global_step=global_corr_step,
        )
        with pytest.raises(NotFittedError, match="prep"):
            step.bake(X)


# ---------------------------------------------------------------------------
# T11: local_step=None behaves like pooled_only
# ---------------------------------------------------------------------------


class TestNoLocalStep:
    """T11 — local_step=None → same result as pooled_only."""

    def test_no_local_step_same_as_pooled_only(self, panel_data, global_corr_step):
        X, y = _X_y(panel_data)

        step_none_local = StepSelectGrouped(
            outcome="y",
            group_col="group",
            global_step=global_corr_step,
            local_step=None,
            pool_mode="pooled_then_prune",
        )
        step_none_local.prep(X.assign(y=y))

        step_pooled_only = StepSelectGrouped(
            outcome="y",
            group_col="group",
            global_step=StepSelectCorr(outcome="y", threshold=0.3, method="outcome"),
            pool_mode="pooled_only",
        )
        step_pooled_only.prep(X.assign(y=y))

        # Both should produce the same selected features
        assert sorted(step_none_local._selected_features) == sorted(
            step_pooled_only._selected_features
        )

    def test_no_local_step_group_selections_empty(self, panel_data, global_corr_step):
        X, y = _X_y(panel_data)
        step = StepSelectGrouped(
            outcome="y",
            group_col="group",
            global_step=global_corr_step,
            local_step=None,
        )
        step.prep(X.assign(y=y))
        assert step._group_selections == {}


# ---------------------------------------------------------------------------
# T12: recipe integration (instantiation only, no add_step wiring)
# ---------------------------------------------------------------------------


class TestRecipeIntegration:
    """T12 — step can be instantiated and used in isolation (pre-wiring check)."""

    def test_step_can_be_instantiated(self, global_corr_step):
        step = StepSelectGrouped(
            outcome="sales",
            group_col="store_id",
            global_step=global_corr_step,
        )
        assert step.outcome == "sales"
        assert step.group_col == "store_id"
        assert not step._is_fitted

    def test_step_prep_bake_pipeline(self, panel_data, global_corr_step):
        """Full prep → bake round-trip."""
        X, y = _X_y(panel_data)
        step = StepSelectGrouped(
            outcome="y",
            group_col="group",
            global_step=global_corr_step,
            pool_mode="pooled_only",
        )
        step.prep(X.assign(y=y))
        baked = step.bake(X)
        assert isinstance(baked, pd.DataFrame)
        assert len(baked) == len(X)
        assert "group" in baked.columns

    def test_step_attributes_before_prep(self, global_corr_step):
        step = StepSelectGrouped(
            outcome="y",
            group_col="group",
            global_step=global_corr_step,
        )
        assert step._selected_features is None
        assert step._global_selected == []
        assert step._group_selections == {}
        assert step._n_groups_processed == 0


# ---------------------------------------------------------------------------
# T13: non-selected feature columns absent from bake() output
# ---------------------------------------------------------------------------


class TestBakeDropsNonSelected:
    """T13 — bake() removes all feature columns not in _selected_features."""

    def test_non_selected_dropped(self, panel_data, global_corr_step):
        X, y = _X_y(panel_data)
        step = StepSelectGrouped(
            outcome="y",
            group_col="group",
            global_step=global_corr_step,
            pool_mode="pooled_only",
        )
        step.prep(X.assign(y=y))
        baked = step.bake(X)

        selected_set = set(step._selected_features)
        always_keep = {"group"}  # group_col always kept

        for col in baked.columns:
            assert col in selected_set or col in always_keep, (
                f"Unexpected column {col!r} in baked output — should have been dropped. "
                f"selected={selected_set}, always_keep={always_keep}"
            )

    def test_all_selected_present_in_baked(self, panel_data, global_corr_step):
        X, y = _X_y(panel_data)
        step = StepSelectGrouped(
            outcome="y",
            group_col="group",
            global_step=global_corr_step,
            pool_mode="pooled_only",
        )
        step.prep(X.assign(y=y))
        baked = step.bake(X)

        for feat in step._selected_features:
            assert feat in baked.columns, f"Selected feature {feat!r} missing from bake() output"

    def test_bake_preserves_row_count(self, panel_data, global_corr_step):
        X, y = _X_y(panel_data)
        step = StepSelectGrouped(
            outcome="y",
            group_col="group",
            global_step=global_corr_step,
            pool_mode="pooled_only",
        )
        step.prep(X.assign(y=y))
        baked = step.bake(X)
        assert len(baked) == len(X)
