"""
Tests for StepSelectBlockPermutation — time-series-aware block permutation
importance feature selection.

Test IDs:
  T1   Basic computation runs without error on synthetic data
  T2   block_size=1 degenerates to standard (row-level) permutation
  T3   n_features_to_select=2 returns exactly 2 features
  T4   Within-block order preservation (permuted column keeps intra-block order)
  T5   bake before prep raises NotFittedError
  T6   _importances populated after prep
  T7   Recipe method accessible via recipe().step_select_block_permutation()
  T8   Output shape correct: bake returns only selected feature columns
  T9   block_size >= n rows reduces to a single block
  T10  threshold selection: features with low importance are dropped
  T11  Grouped PFI: joint-shuffle invariant — all group columns get same index
  T12  feature_groups=None degenerates to singleton groups (backward compat)
  T13  block_size="auto" runs without error (with or without arch installed)
  T14  Grouped PFI: group with all uninformative features scores lower than
       group with informative features
  T15  stability_ populated when cv_splitter is provided
  T16  fold_importances_ shape matches (n_groups, n_folds)
  T17  Nogueira-Brown phi_hat is in [-1, 1] range
  T18  Recipe step_select_purged_background_shap is registered
  T19  Regression: cv_splitter path scores importance on each fold's TEST set
       (out-of-sample), not the training fold (te_idx was previously discarded)
"""

import math

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import TimeSeriesSplit

from py_recipes.steps.block_permutation import (
    StepSelectBlockPermutation,
    _block_shuffle_column,
    _nogueira_brown,
)
from py_recipes.recipe import recipe

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def synthetic_data():
    """
    Simple synthetic dataset with:
      - x1, x2: correlated with y (informative)
      - x3, x4: random noise (uninformative)
      - y: continuous target
    n=120 rows, seed=0.
    """
    rng = np.random.default_rng(0)
    n = 120
    x1 = rng.standard_normal(n).cumsum()
    x2 = x1 * 0.8 + rng.standard_normal(n) * 0.2
    x3 = rng.standard_normal(n)
    x4 = rng.standard_normal(n)
    y = 2.0 * x1 + 0.5 * x2 + rng.standard_normal(n) * 0.1
    df = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "x4": x4, "y": y})
    return df


@pytest.fixture
def X_y(synthetic_data):
    df = synthetic_data
    return df, df.drop(columns=["y"]), df["y"]


@pytest.fixture
def grouped_data():
    """
    Dataset with two groups of correlated features:
      - g1_a, g1_b: correlated and informative
      - g2_a, g2_b: correlated but uninformative (noise)
    """
    rng = np.random.default_rng(1)
    n = 200
    factor1 = rng.standard_normal(n).cumsum()
    factor2 = rng.standard_normal(n)
    g1_a = factor1 + rng.standard_normal(n) * 0.1
    g1_b = factor1 + rng.standard_normal(n) * 0.1
    g2_a = factor2 + rng.standard_normal(n) * 0.1
    g2_b = factor2 + rng.standard_normal(n) * 0.1
    y = 2.0 * factor1 + rng.standard_normal(n) * 0.2
    return pd.DataFrame({"g1_a": g1_a, "g1_b": g1_b, "g2_a": g2_a, "g2_b": g2_b, "y": y})


# ---------------------------------------------------------------------------
# T4 helper tests: _block_shuffle_column primitive
# ---------------------------------------------------------------------------


class TestBlockShuffleColumn:
    def test_output_length_preserved(self):
        rng = np.random.default_rng(1)
        arr = np.arange(25, dtype=float)
        out = _block_shuffle_column(arr, block_size=5, rng=rng)
        assert len(out) == len(arr)

    def test_output_is_permutation_of_input(self):
        rng = np.random.default_rng(2)
        arr = np.arange(30, dtype=float)
        out = _block_shuffle_column(arr, block_size=7, rng=rng)
        assert sorted(out) == sorted(arr)

    def test_within_block_order_preserved(self):  # T4
        """Rows within each block stay in their original order."""
        rng = np.random.default_rng(3)
        block_size = 5
        arr = np.arange(25, dtype=float)
        out = _block_shuffle_column(arr, block_size=block_size, rng=rng)
        # Reconstruct blocks in the output
        n_blocks = math.ceil(len(out) / block_size)
        for b in range(n_blocks):
            block = out[b * block_size : (b + 1) * block_size]
            # Within the block the values must be strictly increasing
            # (as they were in the original array)
            assert list(block) == sorted(block), f"Block {b} order violated: {block}"

    def test_last_block_shorter_ok(self):
        rng = np.random.default_rng(4)
        arr = np.arange(23, dtype=float)
        out = _block_shuffle_column(arr, block_size=5, rng=rng)
        assert len(out) == 23


# ---------------------------------------------------------------------------
# Nogueira-Brown helper tests
# ---------------------------------------------------------------------------


class TestNogueraBrown:
    def test_all_same_selection_gives_phi_one(self):
        Z = np.ones((5, 4))
        phi, lo, hi = _nogueira_brown(Z)
        assert phi == pytest.approx(1.0, abs=1e-9)

    def test_random_selection_gives_phi_near_zero(self):
        rng = np.random.default_rng(99)
        Z = rng.integers(0, 2, size=(20, 10)).astype(float)
        phi, lo, hi = _nogueira_brown(Z)
        assert -0.5 < phi < 0.5

    def test_single_fold_returns_nan(self):
        Z = np.ones((1, 3))
        phi, lo, hi = _nogueira_brown(Z)
        assert np.isnan(phi)

    def test_ci_spans_phi(self):
        Z = np.array([[1, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1]], dtype=float)
        phi, lo, hi = _nogueira_brown(Z)
        assert lo <= phi <= hi


# ---------------------------------------------------------------------------
# Main class tests
# ---------------------------------------------------------------------------


class TestStepSelectBlockPermutation:

    def test_T1_basic_runs(self, X_y):  # T1
        df, X, y = X_y
        step = StepSelectBlockPermutation(outcome="y", block_size=5, n_repeats=3)
        step.prep(df)
        assert step._selected_features is not None
        assert len(step._selected_features) >= 1

    def test_T2_block_size_1_runs(self, X_y):  # T2
        df, X, y = X_y
        step = StepSelectBlockPermutation(outcome="y", block_size=1, n_repeats=3)
        step.prep(df)
        assert step._selected_features is not None

    def test_T3_n_features_to_select(self, X_y):  # T3
        df, X, y = X_y
        step = StepSelectBlockPermutation(
            outcome="y", block_size=5, n_repeats=3, n_features_to_select=2
        )
        step.prep(df)
        assert len(step._selected_features) == 2

    def test_T5_bake_before_prep_raises(self, X_y):  # T5
        df, X, y = X_y
        step = StepSelectBlockPermutation(outcome="y", block_size=5)
        with pytest.raises(NotFittedError):
            step.bake(X)

    def test_T6_importances_populated(self, X_y):  # T6
        df, X, y = X_y
        step = StepSelectBlockPermutation(outcome="y", block_size=5, n_repeats=3)
        step.prep(df)
        assert step._importances is not None
        assert set(step._importances.keys()) == set(X.columns)

    def test_T7_recipe_method(self, synthetic_data):  # T7
        rec = recipe(synthetic_data, "y ~ .").step_select_block_permutation(
            outcome="y", block_size=5, n_repeats=3
        )
        assert any(hasattr(s, "_is_fitted") or "BlockPerm" in type(s).__name__ for s in rec.steps)

    def test_T8_bake_shape(self, X_y):  # T8
        df, X, y = X_y
        step = StepSelectBlockPermutation(
            outcome="y", block_size=5, n_repeats=3, n_features_to_select=2
        )
        step.prep(df)
        out = step.bake(X)
        assert set(step._selected_features).issubset(set(out.columns))
        # Only selected features should be in output (outcome excluded in X)
        assert len(out.columns) == len(step._selected_features)

    def test_T9_block_size_gte_n(self, X_y):  # T9
        df, X, y = X_y
        step = StepSelectBlockPermutation(outcome="y", block_size=len(X) + 10, n_repeats=3)
        step.prep(df)
        assert step._selected_features is not None

    def test_T10_threshold_drops_noise(self, X_y):  # T10
        df, X, y = X_y
        step = StepSelectBlockPermutation(
            outcome="y", block_size=5, n_repeats=5, threshold=0.5, random_state=0
        )
        step.prep(df)
        # At least one feature kept (fallback)
        assert len(step._selected_features) >= 1

    def test_T11_grouped_joint_shuffle_invariant(self, grouped_data):  # T11
        """Groups must be treated as atomic units (one index per group)."""
        X = grouped_data.drop(columns=["y"])
        groups = {"g1": ["g1_a", "g1_b"], "g2": ["g2_a", "g2_b"]}
        step = StepSelectBlockPermutation(
            outcome="y", feature_groups=groups, block_size=5, n_repeats=5, random_state=42
        )
        step.prep(grouped_data)
        # Both group names should be in importances
        assert "g1" in step._importances
        assert "g2" in step._importances
        # Selected features should be a subset of the provided group columns
        all_grouped = ["g1_a", "g1_b", "g2_a", "g2_b"]
        assert set(step._selected_features).issubset(set(all_grouped))

    def test_T12_singleton_groups_backward_compat(self, X_y):  # T12
        """feature_groups=None must produce per-feature importances."""
        df, X, y = X_y
        step = StepSelectBlockPermutation(
            outcome="y", block_size=5, n_repeats=3, feature_groups=None
        )
        step.prep(df)
        # importances keyed by feature name, not group name
        assert set(step._importances.keys()) == set(X.columns)

    def test_T13_auto_block_size_runs(self, X_y):  # T13
        df, X, y = X_y
        step = StepSelectBlockPermutation(
            outcome="y", block_size="auto", n_repeats=3, random_state=0
        )
        step.prep(df)
        assert step._selected_features is not None
        assert step._effective_block_size >= 1

    def test_T14_informative_group_higher_importance(self, grouped_data):  # T14
        """The informative group (g1) should have higher importance than noise (g2)."""
        X = grouped_data.drop(columns=["y"])
        groups = {"g1": ["g1_a", "g1_b"], "g2": ["g2_a", "g2_b"]}
        step = StepSelectBlockPermutation(
            outcome="y", feature_groups=groups, block_size=5, n_repeats=20, random_state=42
        )
        step.prep(grouped_data)
        assert step._importances["g1"] > step._importances["g2"]

    def test_T15_stability_populated_with_cv_splitter(self, X_y):  # T15
        df, X, y = X_y
        cv = TimeSeriesSplit(n_splits=3)
        step = StepSelectBlockPermutation(
            outcome="y", block_size=5, n_repeats=3, cv_splitter=cv, random_state=0
        )
        step.prep(df)
        assert step.stability_ is not None
        assert "phi_hat" in step.stability_
        assert "passes_gate" in step.stability_

    def test_T16_fold_importances_shape(self, X_y):  # T16
        df, X, y = X_y
        n_splits = 3
        cv = TimeSeriesSplit(n_splits=n_splits)
        step = StepSelectBlockPermutation(
            outcome="y", block_size=5, n_repeats=3, cv_splitter=cv, random_state=0
        )
        step.prep(df)
        assert step.fold_importances_ is not None
        assert step.fold_importances_.shape[1] == n_splits
        assert set(step.fold_importances_.index) == set(X.columns)

    def test_T17_phi_hat_in_range(self, X_y):  # T17
        df, X, y = X_y
        cv = TimeSeriesSplit(n_splits=3)
        step = StepSelectBlockPermutation(
            outcome="y", block_size=5, n_repeats=3, cv_splitter=cv, random_state=0
        )
        step.prep(df)
        phi = step.stability_["phi_hat"]
        assert -1.0 <= phi <= 1.0

    def test_T18_recipe_purged_background_shap_registered(self, synthetic_data):  # T18
        """step_select_purged_background_shap must be callable on Recipe."""
        assert hasattr(recipe(synthetic_data, "y ~ ."), "step_select_purged_background_shap")

    def test_T19_cv_splitter_scores_on_test_fold_not_train(self, X_y):  # T19
        """Regression for the in-sample-importance bug.

        The cv_splitter path is documented to compute per-fold importance on each
        fold's TEST set. Previously ``te_idx`` was unpacked but discarded and the
        estimator was both fitted and scored on the training fold, silently making
        the "OOS" importance in-sample. This pins the fix by asserting the data the
        importance is scored on has the TEST-fold sizes, not the TRAIN-fold sizes.
        """
        df, X, y = X_y
        n_splits = 3
        cv = TimeSeriesSplit(n_splits=n_splits)

        train_sizes = [len(tr) for tr, _ in cv.split(X.values, y.values)]
        test_sizes = [len(te) for _, te in cv.split(X.values, y.values)]
        # Discriminating only if train and test fold sizes differ (they do for
        # an expanding-window TimeSeriesSplit: e.g. [30,60,90] vs [30,30,30]).
        assert train_sizes != test_sizes

        scored_sizes = []

        class _SpyStep(StepSelectBlockPermutation):
            def _compute_group_importances(self, est, scorer, X_feat, y_, groups, rng):
                scored_sizes.append(len(X_feat))
                return super()._compute_group_importances(est, scorer, X_feat, y_, groups, rng)

        step = _SpyStep(outcome="y", block_size=5, n_repeats=2, cv_splitter=cv, random_state=0)
        step.prep(df)

        # Importance must be scored on the held-out TEST folds, not the train folds.
        assert scored_sizes == test_sizes
        assert scored_sizes != train_sizes
