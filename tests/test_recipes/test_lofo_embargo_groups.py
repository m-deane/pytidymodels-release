"""
Tests for StepSelectLofo embargo / feature_groups (Fix A) and
StepPvalue BY-FDR default (Fix B).

Article: "Three Silent Bugs in Feature Selection" 2026-05-11
Fixes:   Fix 3 (PurgedWalkForwardCV for LOFO) + Fix 6b (BY-FDR default).
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_recipes.steps.advanced_selection import StepPvalue, StepSelectLofo

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_df(n: int = 30, seed: int = 0) -> pd.DataFrame:
    """Minimal synthetic regression DataFrame with 4 predictors + outcome."""
    rng = np.random.default_rng(seed)
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    x3 = 0.9 * x1 + 0.1 * rng.standard_normal(n)  # correlated with x1
    x4 = rng.standard_normal(n)
    y = 2.0 * x1 + 1.0 * x2 + rng.standard_normal(n)
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "x4": x4, "y": y})


# ---------------------------------------------------------------------------
# Fix A: StepSelectLofo — embargo parameter
# ---------------------------------------------------------------------------


class TestLofoEmbargoParameter:
    """Test embargo parameter construction and validation."""

    def test_lofo_embargo_parameter_accepted(self):
        """StepSelectLofo(outcome='y', top_n=2, embargo=3) constructs without error."""
        step = StepSelectLofo(outcome="y", top_n=2, embargo=3)
        assert step.embargo == 3

    def test_lofo_embargo_zero_is_default(self):
        """Default embargo is 0 (backward compat)."""
        step = StepSelectLofo(outcome="y", top_n=2)
        assert step.embargo == 0

    def test_lofo_embargo_rejects_negative(self):
        """embargo=-1 raises ValueError."""
        with pytest.raises(ValueError, match="embargo must be >= 0"):
            StepSelectLofo(outcome="y", top_n=2, embargo=-1)

    def test_lofo_embargo_zero_runs_unchanged(self):
        """embargo=0 produces same behaviour as before (backward compat)."""
        df = _make_df(n=40)
        step_default = StepSelectLofo(outcome="y", top_n=2, cv_folds=3, random_state=7)
        step_zero = StepSelectLofo(outcome="y", top_n=2, embargo=0, cv_folds=3, random_state=7)
        prepped_default = step_default.prep(df)
        prepped_zero = step_zero.prep(df)
        # Same selected features when embargo=0 (explicit) vs default
        assert prepped_default._selected_features == prepped_zero._selected_features

    def test_lofo_embargo_positive_runs(self):
        """embargo=3 completes without error on a small dataset."""
        df = _make_df(n=50)
        step = StepSelectLofo(outcome="y", top_n=2, embargo=3, cv_folds=3, random_state=42)
        prepped = step.prep(df)
        assert prepped._is_prepared
        assert len(prepped._selected_features) > 0

    def test_lofo_embargo_result_is_subset_of_predictors(self):
        """Selected features must be a subset of predictors (not outcome)."""
        df = _make_df(n=50)
        step = StepSelectLofo(outcome="y", top_n=2, embargo=2, cv_folds=3, random_state=0)
        prepped = step.prep(df)
        predictor_cols = {"x1", "x2", "x3", "x4"}
        assert set(prepped._selected_features).issubset(predictor_cols)


# ---------------------------------------------------------------------------
# Fix A: StepSelectLofo — feature_groups parameter
# ---------------------------------------------------------------------------


class TestLofoFeatureGroups:
    """Test feature_groups parameter construction and prep."""

    def test_lofo_feature_groups_accepted(self):
        """feature_groups={'g1': ['x1','x2']} constructs without error."""
        step = StepSelectLofo(
            outcome="y",
            top_n=2,
            feature_groups={"g1": ["x1", "x2"]},
        )
        assert step.feature_groups == {"g1": ["x1", "x2"]}

    def test_lofo_feature_groups_none_is_default(self):
        """Default feature_groups is None (backward compat)."""
        step = StepSelectLofo(outcome="y", top_n=2)
        assert step.feature_groups is None

    def test_lofo_feature_groups_runs_and_selects(self):
        """Group-level LOFO completes and returns a non-empty selection."""
        df = _make_df(n=50)
        step = StepSelectLofo(
            outcome="y",
            top_n=2,
            cv_folds=3,
            feature_groups={"correlated": ["x1", "x3"], "independent": ["x2", "x4"]},
            random_state=0,
        )
        prepped = step.prep(df)
        assert prepped._is_prepared
        assert len(prepped._selected_features) > 0

    def test_lofo_feature_groups_importances_split_equally(self):
        """Group importance is split equally among group members."""
        df = _make_df(n=50)
        step = StepSelectLofo(
            outcome="y",
            threshold=0.0,  # keep any non-negative importance
            cv_folds=3,
            feature_groups={"correlated": ["x1", "x3"]},
            random_state=1,
        )
        prepped = step.prep(df)
        # x1 and x3 must have the same importance (split equally)
        if "x1" in prepped._importances and "x3" in prepped._importances:
            assert abs(prepped._importances["x1"] - prepped._importances["x3"]) < 1e-10

    def test_lofo_ungrouped_features_still_evaluated(self):
        """Predictors not covered by any group are evaluated per-feature."""
        df = _make_df(n=50)
        step = StepSelectLofo(
            outcome="y",
            threshold=0.0,
            cv_folds=3,
            # Only group x1+x3; x2 and x4 are ungrouped
            feature_groups={"correlated": ["x1", "x3"]},
            random_state=2,
        )
        prepped = step.prep(df)
        # All 4 predictors should have an importance entry
        assert "x2" in prepped._importances
        assert "x4" in prepped._importances


# ---------------------------------------------------------------------------
# Fix B: StepPvalue — BY-FDR default
# ---------------------------------------------------------------------------


class TestStepPvalueByDefault:
    """Test that StepPvalue now defaults to fdr_method='by'."""

    def test_step_pvalue_default_is_by(self):
        """StepPvalue(outcome='y', threshold=0.05).fdr_method == 'by'."""
        step = StepPvalue(outcome="y", threshold=0.05)
        assert step.fdr_method == "by"

    def test_step_pvalue_by_explicit_no_warning(self):
        """Explicitly passing fdr_method='by' raises no warnings."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            step = StepPvalue(outcome="y", threshold=0.05, fdr_method="by")
        assert step.fdr_method == "by"

    def test_step_pvalue_bh_warns(self):
        """StepPvalue(..., fdr_method='bh') emits DeprecationWarning."""
        with pytest.warns(DeprecationWarning, match="fdr_method='bh'"):
            StepPvalue(outcome="y", threshold=0.05, fdr_method="bh")

    def test_step_pvalue_invalid_raises(self):
        """fdr_method='bonferroni' raises ValueError."""
        with pytest.raises(ValueError, match="fdr_method must be 'bh', 'by', or None"):
            StepPvalue(outcome="y", threshold=0.05, fdr_method="bonferroni")

    def test_step_pvalue_none_accepted(self):
        """fdr_method=None disables FDR correction and is valid."""
        step = StepPvalue(outcome="y", threshold=0.05, fdr_method=None)
        assert step.fdr_method is None

    def test_step_pvalue_by_default_prep_runs(self):
        """prep() with default fdr_method='by' runs without error."""
        df = _make_df(n=40)
        step = StepPvalue(outcome="y", threshold=0.05, model_type="linear")
        prepped = step.prep(df)
        assert prepped._is_prepared

    def test_step_pvalue_by_adjusted_pvalues_populated(self):
        """After prep, _adjusted_pvalues are populated (BY correction applied)."""
        df = _make_df(n=40)
        step = StepPvalue(outcome="y", threshold=0.05, model_type="linear")
        prepped = step.prep(df)
        assert len(prepped._adjusted_pvalues) > 0
