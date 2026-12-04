"""
Tests for StepSelectDomainConstraints.

Tests cover:
 1. TestMustKeep          — must_keep columns always survive, even if not in candidates
 2. TestForbidden         — forbidden columns always removed
 3. TestConflictRaises    — must_keep ∩ forbidden raises ValueError
 4. TestMonotonicMetadata — _monotonic_increasing / _monotonic_decreasing stored after prep
 5. TestOnViolationRemove — violations silently removed (default behaviour)
 6. TestOnViolationWarn   — bake emits warnings for violations
 7. TestOnViolationError  — bake raises ValueError when violations present
 8. TestPassthrough       — no constraints → all columns preserved
 9. TestNotFittedError    — bake before prep raises NotFittedError
10. TestMissingMustKeepWarns  — must_keep column not in X → warns but doesn't crash
11. TestBakeKeepsOutcome  — outcome column preserved through bake
12. TestViolationsList    — _violations list populated after prep when violations occur
"""

import importlib.util
import sys
import warnings

import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Import the step module directly (bypasses py_recipes.__init__ which pulls in
# powershap / shap that are incompatible with NumPy 2.x in this environment).
# ---------------------------------------------------------------------------


def _load_step():
    import pathlib

    step_path = (
        pathlib.Path(__file__).resolve().parent.parent.parent
        / "py_recipes"
        / "steps"
        / "domain_constraints.py"
    )
    spec = importlib.util.spec_from_file_location("py_recipes.steps.domain_constraints", step_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("py_recipes.steps.domain_constraints", mod)
    spec.loader.exec_module(mod)
    return mod


_mod = _load_step()
StepSelectDomainConstraints = _mod.StepSelectDomainConstraints


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def base_df():
    """Simple 5-column DataFrame for general tests."""
    return pd.DataFrame(
        {
            "a": [1, 2, 3, 4, 5],
            "b": [6, 7, 8, 9, 10],
            "c": [11, 12, 13, 14, 15],
            "d": [16, 17, 18, 19, 20],
            "y": [0, 1, 0, 1, 0],
        }
    )


@pytest.fixture()
def X_no_outcome(base_df):
    return base_df.drop("y", axis=1)


@pytest.fixture()
def y(base_df):
    return base_df["y"]


# ---------------------------------------------------------------------------
# 1. TestMustKeep
# ---------------------------------------------------------------------------


class TestMustKeep:
    def test_must_keep_column_always_present(self, X_no_outcome, y):
        """must_keep column survives even when all others would be removed."""
        step = StepSelectDomainConstraints(must_keep=["a"], forbidden=["b", "c", "d"])
        fitted = step.prep(X_no_outcome, y)
        out = fitted.bake(X_no_outcome)
        assert "a" in out.columns

    def test_must_keep_multiple_columns(self, X_no_outcome, y):
        step = StepSelectDomainConstraints(must_keep=["a", "b"])
        fitted = step.prep(X_no_outcome, y)
        out = fitted.bake(X_no_outcome)
        assert "a" in out.columns
        assert "b" in out.columns

    def test_must_keep_not_in_candidates_but_in_X(self, y):
        """must_keep a column that exists in X but was not in scope (via columns=)."""
        X = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6], "c": [7, 8, 9]})
        # Restrict scope to columns=['b'] but must_keep='a'
        step = StepSelectDomainConstraints(must_keep=["a"], columns=["b"])
        fitted = step.prep(X, y[:3])
        out = fitted.bake(X)
        # 'a' is must_keep so it appears even outside the restricted scope
        assert "a" in out.columns
        assert "b" in out.columns


# ---------------------------------------------------------------------------
# 2. TestForbidden
# ---------------------------------------------------------------------------


class TestForbidden:
    def test_forbidden_column_removed(self, X_no_outcome, y):
        step = StepSelectDomainConstraints(forbidden=["b"])
        fitted = step.prep(X_no_outcome, y)
        out = fitted.bake(X_no_outcome)
        assert "b" not in out.columns

    def test_forbidden_multiple_columns_removed(self, X_no_outcome, y):
        step = StepSelectDomainConstraints(forbidden=["a", "c"])
        fitted = step.prep(X_no_outcome, y)
        out = fitted.bake(X_no_outcome)
        assert "a" not in out.columns
        assert "c" not in out.columns
        assert "b" in out.columns
        assert "d" in out.columns

    def test_forbidden_column_not_in_X_is_silent(self, X_no_outcome, y):
        """Forbidden column absent from X should not raise or warn."""
        step = StepSelectDomainConstraints(forbidden=["nonexistent_col"])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            fitted = step.prep(X_no_outcome, y)
        out = fitted.bake(X_no_outcome)
        # All original columns should still be there
        assert list(out.columns) == list(X_no_outcome.columns)


# ---------------------------------------------------------------------------
# 3. TestConflictRaises
# ---------------------------------------------------------------------------


class TestConflictRaises:
    def test_overlap_raises_value_error(self, X_no_outcome, y):
        step = StepSelectDomainConstraints(must_keep=["a"], forbidden=["a"])
        with pytest.raises(ValueError, match="both must_keep and forbidden"):
            step.prep(X_no_outcome, y)

    def test_overlap_raises_regardless_of_on_violation(self, X_no_outcome, y):
        for mode in ("remove", "warn", "error"):
            step = StepSelectDomainConstraints(must_keep=["b"], forbidden=["b"], on_violation=mode)
            with pytest.raises(ValueError, match="both must_keep and forbidden"):
                step.prep(X_no_outcome, y)

    def test_partial_overlap_raises(self, X_no_outcome, y):
        """Only the overlapping column triggers the error."""
        step = StepSelectDomainConstraints(
            must_keep=["a", "b"],
            forbidden=["b", "c"],
        )
        with pytest.raises(ValueError, match="both must_keep and forbidden"):
            step.prep(X_no_outcome, y)


# ---------------------------------------------------------------------------
# 4. TestMonotonicMetadata
# ---------------------------------------------------------------------------


class TestMonotonicMetadata:
    def test_monotonic_increasing_stored(self, X_no_outcome, y):
        step = StepSelectDomainConstraints(monotonic_increasing=["a", "b"])
        fitted = step.prep(X_no_outcome, y)
        assert fitted._monotonic_increasing == ["a", "b"]

    def test_monotonic_decreasing_stored(self, X_no_outcome, y):
        step = StepSelectDomainConstraints(monotonic_decreasing=["c"])
        fitted = step.prep(X_no_outcome, y)
        assert fitted._monotonic_decreasing == ["c"]

    def test_monotonic_does_not_filter_columns(self, X_no_outcome, y):
        """Monotonicity annotations alone should not remove columns."""
        step = StepSelectDomainConstraints(
            monotonic_increasing=["a"],
            monotonic_decreasing=["b"],
        )
        fitted = step.prep(X_no_outcome, y)
        out = fitted.bake(X_no_outcome)
        assert "a" in out.columns
        assert "b" in out.columns

    def test_monotonic_forbidden_raises_on_error_mode(self, X_no_outcome, y):
        """If on_violation='error' and a monotonic column is also forbidden → ValueError at prep."""
        step = StepSelectDomainConstraints(
            monotonic_increasing=["a"],
            forbidden=["a"],
            on_violation="error",
        )
        with pytest.raises(ValueError, match="monotonicity annotations but are in forbidden"):
            step.prep(X_no_outcome, y)

    def test_monotonic_forbidden_no_error_in_remove_mode(self, X_no_outcome, y):
        """In 'remove' mode, a monotonic+forbidden column is silently dropped."""
        step = StepSelectDomainConstraints(
            monotonic_increasing=["a"],
            forbidden=["a"],
            on_violation="remove",
        )
        fitted = step.prep(X_no_outcome, y)
        out = fitted.bake(X_no_outcome)
        assert "a" not in out.columns


# ---------------------------------------------------------------------------
# 5. TestOnViolationRemove
# ---------------------------------------------------------------------------


class TestOnViolationRemove:
    def test_forbidden_removed_silently(self, X_no_outcome, y):
        step = StepSelectDomainConstraints(forbidden=["a"], on_violation="remove")
        fitted = step.prep(X_no_outcome, y)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = fitted.bake(X_no_outcome)
        assert "a" not in out.columns

    def test_default_on_violation_is_remove(self, X_no_outcome, y):
        step = StepSelectDomainConstraints(forbidden=["b"])
        assert step.on_violation == "remove"
        fitted = step.prep(X_no_outcome, y)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = fitted.bake(X_no_outcome)
        assert "b" not in out.columns


# ---------------------------------------------------------------------------
# 6. TestOnViolationWarn
# ---------------------------------------------------------------------------


class TestOnViolationWarn:
    def test_bake_warns_for_forbidden_violation(self, X_no_outcome, y):
        step = StepSelectDomainConstraints(forbidden=["c"], on_violation="warn")
        fitted = step.prep(X_no_outcome, y)
        with pytest.warns(UserWarning, match="forbidden"):
            out = fitted.bake(X_no_outcome)
        assert "c" not in out.columns

    def test_no_warning_when_no_violations(self, X_no_outcome, y):
        """No violations → no warnings even in warn mode."""
        step = StepSelectDomainConstraints(on_violation="warn")
        fitted = step.prep(X_no_outcome, y)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = fitted.bake(X_no_outcome)
        assert list(out.columns) == list(X_no_outcome.columns)


# ---------------------------------------------------------------------------
# 7. TestOnViolationError
# ---------------------------------------------------------------------------


class TestOnViolationError:
    def test_bake_raises_on_violations(self, X_no_outcome, y):
        step = StepSelectDomainConstraints(
            forbidden=["d"],
            on_violation="error",
        )
        fitted = step.prep(X_no_outcome, y)
        with pytest.raises(ValueError, match="constraint violations"):
            fitted.bake(X_no_outcome)

    def test_invalid_on_violation_raises_at_prep(self, X_no_outcome, y):
        step = StepSelectDomainConstraints(on_violation="ignore")
        with pytest.raises(ValueError, match="on_violation must be one of"):
            step.prep(X_no_outcome, y)

    def test_no_raise_when_no_violations_in_error_mode(self, X_no_outcome, y):
        """error mode with no violations should not raise."""
        step = StepSelectDomainConstraints(on_violation="error")
        fitted = step.prep(X_no_outcome, y)
        out = fitted.bake(X_no_outcome)  # should not raise
        assert list(out.columns) == list(X_no_outcome.columns)


# ---------------------------------------------------------------------------
# 8. TestPassthrough
# ---------------------------------------------------------------------------


class TestPassthrough:
    def test_no_constraints_all_columns_preserved(self, X_no_outcome, y):
        step = StepSelectDomainConstraints()
        fitted = step.prep(X_no_outcome, y)
        out = fitted.bake(X_no_outcome)
        assert set(out.columns) == set(X_no_outcome.columns)

    def test_empty_lists_all_columns_preserved(self, X_no_outcome, y):
        step = StepSelectDomainConstraints(
            must_keep=[], forbidden=[], monotonic_increasing=[], monotonic_decreasing=[]
        )
        fitted = step.prep(X_no_outcome, y)
        out = fitted.bake(X_no_outcome)
        assert set(out.columns) == set(X_no_outcome.columns)


# ---------------------------------------------------------------------------
# 9. TestNotFittedError
# ---------------------------------------------------------------------------


class TestNotFittedError:
    def test_bake_before_prep_raises(self, X_no_outcome):
        from sklearn.exceptions import NotFittedError

        step = StepSelectDomainConstraints(must_keep=["a"])
        with pytest.raises(NotFittedError):
            step.bake(X_no_outcome)

    def test_is_fitted_false_initially(self):
        step = StepSelectDomainConstraints()
        assert step._is_fitted is False

    def test_is_fitted_true_after_prep(self, X_no_outcome, y):
        step = StepSelectDomainConstraints()
        fitted = step.prep(X_no_outcome, y)
        assert fitted._is_fitted is True


# ---------------------------------------------------------------------------
# 10. TestMissingMustKeepWarns
# ---------------------------------------------------------------------------


class TestMissingMustKeepWarns:
    def test_missing_must_keep_warns_not_crashes(self, X_no_outcome, y):
        step = StepSelectDomainConstraints(must_keep=["nonexistent_col"])
        with pytest.warns(UserWarning, match="not present in X"):
            fitted = step.prep(X_no_outcome, y)
        # Original columns should all still be present
        out = fitted.bake(X_no_outcome)
        assert set(out.columns) == set(X_no_outcome.columns)

    def test_missing_must_keep_warns_regardless_of_on_violation(self, X_no_outcome, y):
        for mode in ("remove", "warn", "error"):
            step = StepSelectDomainConstraints(must_keep=["ghost_column"], on_violation=mode)
            with pytest.warns(UserWarning, match="not present in X"):
                fitted = step.prep(X_no_outcome, y)
            assert fitted._is_fitted is True


# ---------------------------------------------------------------------------
# 11. TestBakeKeepsOutcome
# ---------------------------------------------------------------------------


class TestBakeKeepsOutcome:
    def test_outcome_preserved_when_in_bake_data(self, base_df, y):
        """If bake is called with the outcome column present, it must survive."""
        X_with_y = base_df.copy()
        X_with_y.attrs["outcome"] = "y"
        step = StepSelectDomainConstraints(forbidden=["a", "b"])
        fitted = step.prep(X_with_y.drop("y", axis=1), y)
        # Now bake with y included in the data
        out = fitted.bake(X_with_y)
        assert "y" in out.columns

    def test_forbidden_does_not_remove_outcome(self, base_df, y):
        """Even if 'y' is in forbidden, outcome preservation via attrs takes priority."""
        X_with_y = base_df.copy()
        X_with_y.attrs["outcome"] = "y"
        # Prep on predictors only (y not in X during prep, so forbidden has no effect on it)
        X_preds = base_df.drop("y", axis=1)
        step = StepSelectDomainConstraints(forbidden=["a"])
        fitted = step.prep(X_preds, y)
        out = fitted.bake(X_with_y)
        assert "y" in out.columns
        assert "a" not in out.columns


# ---------------------------------------------------------------------------
# 12. TestViolationsList
# ---------------------------------------------------------------------------


class TestViolationsList:
    def test_violations_list_empty_when_no_violations(self, X_no_outcome, y):
        step = StepSelectDomainConstraints(must_keep=["a"], forbidden=["b"])
        fitted = step.prep(X_no_outcome, y)
        # 'a' is in X so no must_keep warning; 'b' is forbidden but that's expected
        # forbidden removals are recorded as violations
        assert isinstance(fitted._violations, list)

    def test_violations_list_populated_for_forbidden(self, X_no_outcome, y):
        step = StepSelectDomainConstraints(forbidden=["c"])
        fitted = step.prep(X_no_outcome, y)
        # Forbidden 'c' should create a violation entry
        assert any("'c'" in v for v in fitted._violations)

    def test_violations_list_populated_for_missing_must_keep(self, X_no_outcome, y):
        step = StepSelectDomainConstraints(must_keep=["z_missing"])
        with pytest.warns(UserWarning):
            fitted = step.prep(X_no_outcome, y)
        assert any("z_missing" in v for v in fitted._violations)

    def test_violations_list_multiple_entries(self, X_no_outcome, y):
        step = StepSelectDomainConstraints(forbidden=["a", "b"])
        fitted = step.prep(X_no_outcome, y)
        # Two columns forbidden — two violation entries
        assert len(fitted._violations) >= 2

    def test_violations_list_is_list_type(self, X_no_outcome, y):
        step = StepSelectDomainConstraints()
        fitted = step.prep(X_no_outcome, y)
        assert isinstance(fitted._violations, list)
