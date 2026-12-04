"""
Tests for StepSelectCorrCluster.

Verifies:
- Two highly correlated features → only one representative selected
- Three orthogonal features → all three kept (each in own cluster)
- Order-independence: shuffle column order, assert same features selected
- representative='max_target_corr' picks the feature more correlated with y
- representative='first' picks the lower-index feature deterministically
- bake before prep raises NotFittedError
- _cluster_labels populated after prep
- Recipe method accessible as rec.step_select_corr_cluster(...)
"""

import numpy as np
import pandas as pd
import pytest

from py_recipes.steps.corr_cluster_selection import StepSelectCorrCluster

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_correlated_df(n: int = 100, seed: int = 0) -> pd.DataFrame:
    """x1 and x2 are nearly identical; x3 is orthogonal; y is based on x3."""
    rng = np.random.default_rng(seed)
    x1 = rng.standard_normal(n)
    x2 = x1 + rng.standard_normal(n) * 0.05  # |corr(x1, x2)| ≈ 0.99
    x3 = rng.standard_normal(n)  # independent
    y = x3 * 2.0 + rng.standard_normal(n) * 0.1
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": y})


def _make_orthogonal_df(n: int = 100, seed: int = 0) -> pd.DataFrame:
    """Three independent predictors."""
    rng = np.random.default_rng(seed)
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    x3 = rng.standard_normal(n)
    y = x1 + rng.standard_normal(n) * 0.1
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": y})


# ---------------------------------------------------------------------------
# Test 1: two highly correlated features → one representative kept
# ---------------------------------------------------------------------------


class TestCorrelatedPair:
    def test_one_representative_from_correlated_pair(self):
        df = _make_correlated_df()
        step = StepSelectCorrCluster(outcome="y", threshold=0.8)
        step.prep(df)
        # x1 and x2 are ~0.99 correlated; only one should survive
        selected = step._selected_features
        assert "x3" in selected, "x3 (orthogonal) must be kept"
        # Exactly one of x1 / x2 should appear
        kept_pair = [f for f in selected if f in ("x1", "x2")]
        assert len(kept_pair) == 1, f"Expected exactly one of x1/x2, got: {kept_pair}"

    def test_bake_removes_non_representative(self):
        df = _make_correlated_df()
        step = StepSelectCorrCluster(outcome="y", threshold=0.8)
        step.prep(df)
        baked = step.bake(df)
        selected = step._selected_features
        # All selected features should be present
        for col in selected:
            assert col in baked.columns, f"Selected column {col!r} missing from baked output"
        # Non-selected numeric predictors should be absent
        dropped = [c for c in ("x1", "x2", "x3") if c not in selected]
        for col in dropped:
            assert col not in baked.columns, f"Dropped column {col!r} still present"


# ---------------------------------------------------------------------------
# Test 2: three orthogonal features → all three kept
# ---------------------------------------------------------------------------


class TestOrthogonalFeatures:
    def test_all_orthogonal_features_kept(self):
        df = _make_orthogonal_df()
        step = StepSelectCorrCluster(outcome="y", threshold=0.8)
        step.prep(df)
        selected = set(step._selected_features)
        assert {
            "x1",
            "x2",
            "x3",
        } == selected, f"All orthogonal features should be kept, got: {selected}"

    def test_three_clusters_for_orthogonal(self):
        df = _make_orthogonal_df()
        step = StepSelectCorrCluster(outcome="y", threshold=0.8)
        step.prep(df)
        cluster_ids = set(step._cluster_labels.values())
        assert (
            len(cluster_ids) == 3
        ), f"Expected 3 clusters for orthogonal features, got {len(cluster_ids)}"


# ---------------------------------------------------------------------------
# Test 3: order-independence (key advantage over StepSelectCorr)
# ---------------------------------------------------------------------------


class TestOrderIndependence:
    def test_same_features_regardless_of_column_order(self):
        df = _make_correlated_df()

        # Original column order
        step_orig = StepSelectCorrCluster(outcome="y", threshold=0.8)
        step_orig.prep(df)
        selected_orig = set(step_orig._selected_features)

        # Shuffled column order (swap x1 and x2)
        df_shuffled = df[["x2", "x1", "x3", "y"]]
        step_shuf = StepSelectCorrCluster(outcome="y", threshold=0.8)
        step_shuf.prep(df_shuffled)
        selected_shuf = set(step_shuf._selected_features)

        assert selected_orig == selected_shuf, (
            f"Order-independence violated: original={selected_orig}, " f"shuffled={selected_shuf}"
        )

    def test_permuted_column_order_multiple_shuffles(self):
        """Any permutation of columns should yield identical selected features."""
        df = _make_correlated_df(n=200, seed=42)
        step_ref = StepSelectCorrCluster(outcome="y", threshold=0.8)
        step_ref.prep(df)
        ref_set = set(step_ref._selected_features)

        predictor_cols = ["x1", "x2", "x3"]
        rng = np.random.default_rng(7)
        for _ in range(5):
            perm = rng.permutation(predictor_cols).tolist()
            df_perm = df[perm + ["y"]]
            step_p = StepSelectCorrCluster(outcome="y", threshold=0.8)
            step_p.prep(df_perm)
            assert set(step_p._selected_features) == ref_set, (
                f"Column permutation {perm} changed selection: "
                f"{set(step_p._selected_features)} != {ref_set}"
            )


# ---------------------------------------------------------------------------
# Test 4: representative='max_target_corr' picks higher-correlated feature
# ---------------------------------------------------------------------------


class TestRepresentativeMaxTargetCorr:
    def test_picks_feature_more_correlated_with_y(self):
        """x2 is highly correlated with x1, but x2 is also more correlated with y."""
        rng = np.random.default_rng(99)
        n = 200
        x2 = rng.standard_normal(n)
        # x1 mirrors x2 but with small noise — same cluster
        x1 = x2 + rng.standard_normal(n) * 0.05
        # y is driven by x2 (not x1) — so x2 should be the representative
        y = x2 * 3.0 + rng.standard_normal(n) * 0.1
        df = pd.DataFrame({"x1": x1, "x2": x2, "y": y})

        step = StepSelectCorrCluster(outcome="y", threshold=0.8, representative="max_target_corr")
        step.prep(df)
        assert step._selected_features == ["x2"], (
            f"Expected x2 (higher target corr) to be selected, " f"got: {step._selected_features}"
        )


# ---------------------------------------------------------------------------
# Test 5: representative='first' picks the lower-index feature
# ---------------------------------------------------------------------------


class TestRepresentativeFirst:
    def test_picks_first_column_in_correlated_pair(self):
        df = _make_correlated_df()
        # In df the column order is x1, x2, x3 — so x1 appears before x2
        step = StepSelectCorrCluster(outcome="y", threshold=0.8, representative="first")
        step.prep(df)
        selected = step._selected_features
        # x1 has lower index than x2 → x1 should be kept
        assert "x1" in selected, f"Expected x1 (first column), got: {selected}"
        assert "x2" not in selected, f"x2 should be dropped, got: {selected}"

    def test_first_is_deterministic_across_shuffles(self):
        """With representative='first', the representative is always the
        positionally-earliest column in the *input* DataFrame — so different
        shuffles may yield different columns, but each run on the same input
        is identical."""
        df = _make_correlated_df()
        for _ in range(3):
            step = StepSelectCorrCluster(outcome="y", threshold=0.8, representative="first")
            step.prep(df)
            assert "x1" in step._selected_features


# ---------------------------------------------------------------------------
# Test 5b: representative='max_target_corr' with a missing outcome column
# raises instead of silently falling back to 'first'
# ---------------------------------------------------------------------------


class TestMaxTargetCorrRequiresOutcome:
    def test_missing_outcome_column_raises(self):
        """Docstring states outcome is 'Required for representative=
        max_target_corr'. If the outcome is absent from the data passed to
        prep(), prep() must raise rather than silently degrading to the
        'first' (positional) selection strategy."""
        rng = np.random.default_rng(0)
        n = 50
        x1 = rng.standard_normal(n)
        # predictors-only frame: no outcome column at all
        df = pd.DataFrame(
            {
                "x1": x1,
                "x2": x1 * 2 + rng.standard_normal(n) * 0.01,
                "x3": rng.standard_normal(n),
            }
        )
        step = StepSelectCorrCluster(
            outcome="y_missing", threshold=0.8, representative="max_target_corr"
        )
        with pytest.raises(ValueError, match="y_missing"):
            step.prep(df)

    def test_typo_outcome_name_raises(self):
        """A typo'd outcome name (present columns don't match) must also
        raise rather than silently using positional selection."""
        df = _make_correlated_df()  # has columns x1, x2, x3, y
        step = StepSelectCorrCluster(outcome="yy", threshold=0.8, representative="max_target_corr")
        with pytest.raises(ValueError, match="yy"):
            step.prep(df)

    def test_representative_first_does_not_require_outcome(self):
        """representative='first' has no such requirement and must still
        work fine without the outcome column present."""
        rng = np.random.default_rng(0)
        n = 50
        x1 = rng.standard_normal(n)
        df = pd.DataFrame(
            {
                "x1": x1,
                "x2": x1 * 2 + rng.standard_normal(n) * 0.01,
                "x3": rng.standard_normal(n),
            }
        )
        step = StepSelectCorrCluster(outcome="y_missing", threshold=0.8, representative="first")
        step.prep(df)  # should not raise
        assert "x1" in step._selected_features


# ---------------------------------------------------------------------------
# Test 6: bake before prep raises NotFittedError
# ---------------------------------------------------------------------------


class TestNotFittedError:
    def test_bake_before_prep_raises(self):
        from sklearn.exceptions import NotFittedError

        df = _make_correlated_df()
        step = StepSelectCorrCluster(outcome="y")
        with pytest.raises(NotFittedError):
            step.bake(df)


# ---------------------------------------------------------------------------
# Test 7: _cluster_labels populated after prep
# ---------------------------------------------------------------------------


class TestClusterLabels:
    def test_cluster_labels_populated(self):
        df = _make_correlated_df()
        step = StepSelectCorrCluster(outcome="y", threshold=0.8)
        step.prep(df)
        assert len(step._cluster_labels) == 3, "Expected a cluster label for each of x1, x2, x3"
        assert set(step._cluster_labels.keys()) == {"x1", "x2", "x3"}

    def test_correlated_pair_same_cluster(self):
        df = _make_correlated_df()
        step = StepSelectCorrCluster(outcome="y", threshold=0.8)
        step.prep(df)
        # x1 and x2 should share a cluster id
        assert (
            step._cluster_labels["x1"] == step._cluster_labels["x2"]
        ), "x1 and x2 should be in the same cluster"

    def test_orthogonal_feature_different_cluster(self):
        df = _make_correlated_df()
        step = StepSelectCorrCluster(outcome="y", threshold=0.8)
        step.prep(df)
        # x3 should be in its own cluster, separate from x1/x2
        assert (
            step._cluster_labels["x3"] != step._cluster_labels["x1"]
        ), "x3 (orthogonal) should be in a different cluster from x1/x2"


# ---------------------------------------------------------------------------
# Test 8: recipe method accessible
# ---------------------------------------------------------------------------


class TestRecipeMethod:
    def test_recipe_method_accessible(self):
        from py_recipes.recipe import recipe

        df = _make_correlated_df()
        rec = recipe(df, "y ~ x1 + x2 + x3").step_select_corr_cluster("y", threshold=0.8)
        prepared = rec.prep(df)
        baked = prepared.bake(df)
        # At least one of x1/x2 should be dropped
        assert not (
            {"x1", "x2"}.issubset(baked.columns)
        ), "Both x1 and x2 should not survive — one should be dropped"

    def test_recipe_method_returns_recipe(self):
        from py_recipes.recipe import Recipe

        rec = Recipe()
        result = rec.step_select_corr_cluster("y")
        assert isinstance(result, Recipe)
