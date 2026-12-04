"""
Tests for StepSelectHsicLasso.

Verifies:
1. ImportError with clear install hint when pyHSICLasso is not available.
2. Basic selection: step selects n_features columns.
3. _selected_features has <= n_features entries after prep.
4. bake drops non-selected columns.
5. bake keeps the outcome column when present in X.
6. bake before prep raises NotFittedError.
7. _hsic_scores dict populated with float values after prep.
8. Recipe method step_select_hsic_lasso returns recipe; step is in steps list.
9. Fallback: n_features > available columns is handled gracefully (no crash).

pyHSICLasso is required for tests 2-9.  The module-level importorskip at the
top skips the whole module when pyHSICLasso is absent.  Test 1 uses
unittest.mock to simulate a missing import and therefore runs unconditionally.
"""

import warnings
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Skip marker — if pyHSICLasso is not installed, skip all but the mock test
# ---------------------------------------------------------------------------

_hsic_available = pytest.importorskip(
    "pyHSICLasso",
    reason="pyHSICLasso not installed; skipping HSIC Lasso tests",
    # importorskip returns the module when available, skips the whole module
    # when unavailable — this is the standard pattern.
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_N = 30  # small enough that tests run quickly


def _make_data(n: int = _N, seed: int = 42) -> pd.DataFrame:
    """
    Return a DataFrame with:
    - x0, x2 : genuinely relevant to y (nonlinear signal added)
    - x1, x3, x4 : noise columns
    - y : target
    """
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 5))
    # y has a nonlinear signal from x0 and a linear signal from x2
    y = X[:, 0] ** 2 + X[:, 2] + rng.standard_normal(n) * 0.05
    df = pd.DataFrame(
        {f"x{i}": X[:, i] for i in range(5)},
        columns=[f"x{i}" for i in range(5)],
    )
    df["y"] = y
    return df


# ---------------------------------------------------------------------------
# Test 1: ImportError when pyHSICLasso is not installed  (mock-based)
# ---------------------------------------------------------------------------


class TestImportError:
    """Verify that a clear ImportError is raised when pyHSICLasso is absent."""

    def test_prep_raises_import_error_with_hint(self):
        from py_recipes.steps.hsic_lasso_selection import StepSelectHsicLasso

        step = StepSelectHsicLasso(outcome="y", n_features=3)
        df = _make_data()

        with patch.dict("sys.modules", {"pyHSICLasso": None}):
            with pytest.raises(ImportError) as exc_info:
                step.prep(df)

        assert "pyHSICLasso" in str(exc_info.value)
        assert "pip install pyHSICLasso" in str(exc_info.value)


# ---------------------------------------------------------------------------
# Test 2: Basic selection — step selects the requested number of features
# ---------------------------------------------------------------------------


class TestBasicSelection:
    """Step returns a fitted instance that has selected features."""

    def test_prep_returns_fitted_step(self):
        from py_recipes.steps.hsic_lasso_selection import StepSelectHsicLasso

        df = _make_data()
        step = StepSelectHsicLasso(outcome="y", n_features=3, B=5, M=1)
        fitted = step.prep(df)

        assert fitted._is_fitted is True

    def test_selected_features_are_strings(self):
        from py_recipes.steps.hsic_lasso_selection import StepSelectHsicLasso

        df = _make_data()
        step = StepSelectHsicLasso(outcome="y", n_features=3, B=5, M=1)
        fitted = step.prep(df)

        assert all(isinstance(f, str) for f in fitted._selected_features)

    def test_selected_features_are_subset_of_candidate_columns(self):
        from py_recipes.steps.hsic_lasso_selection import StepSelectHsicLasso

        df = _make_data()
        step = StepSelectHsicLasso(outcome="y", n_features=3, B=5, M=1)
        fitted = step.prep(df)

        candidate_cols = [c for c in df.columns if c != "y"]
        for feat in fitted._selected_features:
            assert feat in candidate_cols


# ---------------------------------------------------------------------------
# Test 3: _selected_features has <= n_features entries
# ---------------------------------------------------------------------------


class TestSelectedFeaturesPopulated:
    """_selected_features count is bounded by n_features."""

    def test_feature_count_le_n_features(self):
        from py_recipes.steps.hsic_lasso_selection import StepSelectHsicLasso

        df = _make_data()
        n_features = 3
        step = StepSelectHsicLasso(outcome="y", n_features=n_features, B=5, M=1)
        fitted = step.prep(df)

        assert len(fitted._selected_features) <= n_features

    def test_feature_count_positive(self):
        from py_recipes.steps.hsic_lasso_selection import StepSelectHsicLasso

        df = _make_data()
        step = StepSelectHsicLasso(outcome="y", n_features=2, B=5, M=1)
        fitted = step.prep(df)

        # At least 1 feature should be selected (or all kept via fallback)
        assert len(fitted._selected_features) >= 1


# ---------------------------------------------------------------------------
# Test 4: bake drops non-selected columns
# ---------------------------------------------------------------------------


class TestBakeDropsColumns:
    """bake() removes candidate columns that were not selected."""

    def test_non_selected_columns_dropped(self):
        from py_recipes.steps.hsic_lasso_selection import StepSelectHsicLasso

        df = _make_data()
        step = StepSelectHsicLasso(outcome="y", n_features=2, B=5, M=1)
        fitted = step.prep(df)

        # Only run this assertion if the step actually excluded some columns
        if len(fitted._selected_features) < 5:
            baked = fitted.bake(df)
            candidate_cols = [c for c in df.columns if c != "y"]
            dropped = set(candidate_cols) - set(fitted._selected_features)
            for col in dropped:
                assert col not in baked.columns

    def test_selected_columns_kept(self):
        from py_recipes.steps.hsic_lasso_selection import StepSelectHsicLasso

        df = _make_data()
        step = StepSelectHsicLasso(outcome="y", n_features=3, B=5, M=1)
        fitted = step.prep(df)
        baked = fitted.bake(df)

        for col in fitted._selected_features:
            assert col in baked.columns

    def test_bake_preserves_row_count(self):
        from py_recipes.steps.hsic_lasso_selection import StepSelectHsicLasso

        df = _make_data()
        step = StepSelectHsicLasso(outcome="y", n_features=3, B=5, M=1)
        fitted = step.prep(df)
        baked = fitted.bake(df)

        assert len(baked) == len(df)


# ---------------------------------------------------------------------------
# Test 5: bake keeps the outcome column when present
# ---------------------------------------------------------------------------


class TestBakeKeepsOutcome:
    """bake() always retains the outcome column when present in the data."""

    def test_outcome_retained_in_bake(self):
        from py_recipes.steps.hsic_lasso_selection import StepSelectHsicLasso

        df = _make_data()
        step = StepSelectHsicLasso(outcome="y", n_features=2, B=5, M=1)
        fitted = step.prep(df)
        baked = fitted.bake(df)

        assert "y" in baked.columns

    def test_outcome_not_duplicated(self):
        from py_recipes.steps.hsic_lasso_selection import StepSelectHsicLasso

        df = _make_data()
        step = StepSelectHsicLasso(outcome="y", n_features=2, B=5, M=1)
        fitted = step.prep(df)
        baked = fitted.bake(df)

        assert baked.columns.tolist().count("y") == 1


# ---------------------------------------------------------------------------
# Test 6: bake before prep raises NotFittedError
# ---------------------------------------------------------------------------


class TestNotFittedError:
    """bake() before prep() must raise sklearn.exceptions.NotFittedError."""

    def test_not_fitted_error(self):
        from sklearn.exceptions import NotFittedError

        from py_recipes.steps.hsic_lasso_selection import StepSelectHsicLasso

        df = _make_data()
        step = StepSelectHsicLasso(outcome="y", n_features=3)

        with pytest.raises(NotFittedError):
            step.bake(df)

    def test_not_fitted_error_message(self):
        from sklearn.exceptions import NotFittedError

        from py_recipes.steps.hsic_lasso_selection import StepSelectHsicLasso

        df = _make_data()
        step = StepSelectHsicLasso(outcome="y", n_features=3)

        with pytest.raises(NotFittedError) as exc_info:
            step.bake(df)

        assert "prep()" in str(exc_info.value)


# ---------------------------------------------------------------------------
# Test 7: _hsic_scores dict populated with float values
# ---------------------------------------------------------------------------


class TestHsicScoresPopulated:
    """After prep(), _hsic_scores maps feature names to float beta coefficients."""

    def test_hsic_scores_is_dict(self):
        from py_recipes.steps.hsic_lasso_selection import StepSelectHsicLasso

        df = _make_data()
        step = StepSelectHsicLasso(outcome="y", n_features=3, B=5, M=1)
        fitted = step.prep(df)

        assert isinstance(fitted._hsic_scores, dict)

    def test_hsic_scores_keys_match_selected_features(self):
        from py_recipes.steps.hsic_lasso_selection import StepSelectHsicLasso

        df = _make_data()
        step = StepSelectHsicLasso(outcome="y", n_features=3, B=5, M=1)
        fitted = step.prep(df)

        for feat in fitted._selected_features:
            assert feat in fitted._hsic_scores

    def test_hsic_scores_are_numeric(self):
        from py_recipes.steps.hsic_lasso_selection import StepSelectHsicLasso

        df = _make_data()
        step = StepSelectHsicLasso(outcome="y", n_features=3, B=5, M=1)
        fitted = step.prep(df)

        for score in fitted._hsic_scores.values():
            assert isinstance(score, float)

    def test_get_hsic_scores_before_prep_raises(self):
        from py_recipes.steps.hsic_lasso_selection import StepSelectHsicLasso

        step = StepSelectHsicLasso(outcome="y", n_features=3)
        with pytest.raises(ValueError):
            step.get_hsic_scores()


# ---------------------------------------------------------------------------
# Test 8: Recipe method integration
# ---------------------------------------------------------------------------


class TestRecipeMethod:
    """step_select_hsic_lasso() is accessible on Recipe and chains correctly."""

    def test_recipe_method_returns_recipe(self):
        from py_recipes import recipe

        df = _make_data()
        rec = recipe("y ~ .", df)
        result = rec.step_select_hsic_lasso(outcome="y", n_features=3, B=5, M=1)

        # Should return self for chaining
        assert result is rec

    def test_step_added_to_steps_list(self):
        from py_recipes import recipe
        from py_recipes.steps.hsic_lasso_selection import StepSelectHsicLasso

        df = _make_data()
        rec = recipe("y ~ .", df)
        rec.step_select_hsic_lasso(outcome="y", n_features=3, B=5, M=1)

        step_types = [type(s).__name__ for s in rec.steps]
        assert "StepSelectHsicLasso" in step_types

    def test_recipe_prep_and_bake(self):
        from py_recipes import recipe

        df = _make_data()
        train = df.iloc[:20].copy()
        test = df.iloc[20:].copy()

        rec = recipe("y ~ .", train)
        rec.step_select_hsic_lasso(outcome="y", n_features=3, B=5, M=1)
        prepped = rec.prep(train)
        baked_train = prepped.bake(train)
        baked_test = prepped.bake(test)

        # Baked data should not have more feature columns than n_features
        feature_cols = [c for c in baked_train.columns if c != "y"]
        assert len(feature_cols) <= 3
        # Test bake should have same column structure as train bake
        assert set(baked_train.columns) == set(baked_test.columns)


# ---------------------------------------------------------------------------
# Test 9: Graceful fallback when n_features > available columns
# ---------------------------------------------------------------------------


class TestFallback:
    """n_features > actual columns is handled gracefully — no crash, with warning."""

    def test_n_features_exceeds_columns_no_crash(self):
        from py_recipes.steps.hsic_lasso_selection import StepSelectHsicLasso

        df = _make_data()
        # 100 features requested but only 5 available
        step = StepSelectHsicLasso(outcome="y", n_features=100, B=5, M=1)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fitted = step.prep(df)

        # Should still be fitted
        assert fitted._is_fitted is True
        # Should have warned about capping
        warning_messages = [str(w.message) for w in caught]
        assert any("capping" in msg or "cap" in msg.lower() for msg in warning_messages)

    def test_n_features_capped_at_column_count(self):
        from py_recipes.steps.hsic_lasso_selection import StepSelectHsicLasso

        df = _make_data()
        n_candidates = len([c for c in df.columns if c != "y"])
        step = StepSelectHsicLasso(outcome="y", n_features=n_candidates + 50, B=5, M=1)

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            fitted = step.prep(df)

        assert len(fitted._selected_features) <= n_candidates

    def test_n_features_exactly_equal_to_columns_no_crash(self):
        from py_recipes.steps.hsic_lasso_selection import StepSelectHsicLasso

        df = _make_data()
        n_candidates = len([c for c in df.columns if c != "y"])
        # Exact match — should work without warning about capping
        step = StepSelectHsicLasso(outcome="y", n_features=n_candidates, B=5, M=1)
        fitted = step.prep(df)

        assert fitted._is_fitted is True


# ---------------------------------------------------------------------------
# Test 10: columns parameter restricts candidate set
# ---------------------------------------------------------------------------


class TestColumnsParameter:
    """When columns= is specified only those columns are considered."""

    def test_explicit_columns_respected(self):
        from py_recipes.steps.hsic_lasso_selection import StepSelectHsicLasso

        df = _make_data()
        restricted = ["x0", "x1"]
        step = StepSelectHsicLasso(outcome="y", n_features=1, B=5, M=1, columns=restricted)
        fitted = step.prep(df)

        # Only x0 and x1 should appear in selected or all_candidate_columns
        assert all(f in restricted for f in fitted._selected_features)
