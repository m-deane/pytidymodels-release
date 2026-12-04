"""Regression tests for R-1 (ultra review 2026-06-10) — StepPls unit behavior.

StepPls (a) was not registered as supervised, so nested/per-group prep stripped
the outcome before prep, and (b) silently returned a no-op prepared step when
the outcome was missing — so ``fit()`` and ``fit_nested()`` silently fit
different models.

Fix: ``StepPls.is_supervised = True`` (ARCH-02 class-attribute contract) and a
loud ``ValueError`` when the outcome is unknown/missing at prep.
"""

import numpy as np
import pandas as pd
import pytest

from py_recipes import recipe
from py_recipes.steps.reduction import StepPls


@pytest.fixture
def df():
    rng = np.random.default_rng(42)
    x1 = rng.normal(size=40)
    x2 = rng.normal(size=40)
    x3 = rng.normal(size=40)
    y = 2 * x1 - x2 + 0.5 * x3 + rng.normal(scale=0.1, size=40)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3})


class TestStepPlsSupervisedContract:
    def test_is_supervised_class_attribute(self):
        assert StepPls.is_supervised is True

    def test_workflow_detects_supervised(self):
        from py_workflows.workflow import _step_is_supervised

        step = StepPls(columns=["x1", "x2"], outcome="y")
        assert _step_is_supervised(step) is True


class TestStepPlsLoudMissingOutcome:
    def test_prep_raises_when_outcome_column_missing(self, df):
        step = StepPls(columns=["x1", "x2", "x3"], outcome="y")
        predictors_only = df.drop(columns=["y"])
        with pytest.raises(ValueError, match="outcome column 'y'"):
            step.prep(predictors_only)

    def test_prep_raises_when_outcome_unknown(self, df):
        step = StepPls(columns=["x1", "x2", "x3"])  # no outcome, no context
        with pytest.raises(ValueError, match="requires an outcome"):
            step.prep(df.drop(columns=["y"]))

    def test_prep_uses_recipe_formula_context(self, df):
        """outcome=None falls back to the recipe's formula outcome."""
        rec = recipe("y ~ x1 + x2 + x3", df).step_pls(num_comp=2)
        baked = rec.prep(df).bake(df)
        assert "PLS1" in baked.columns and "PLS2" in baked.columns
        assert "x1" not in baked.columns

    def test_prep_fits_pls_when_outcome_present(self, df):
        step = StepPls(columns=["x1", "x2", "x3"], outcome="y", num_comp=2)
        prepared = step.prep(df)
        assert prepared.transformer is not None
        assert prepared.feature_names == ["PLS1", "PLS2"]
        baked = prepared.bake(df)
        assert "PLS1" in baked.columns
        assert "x1" not in baked.columns
        # Outcome preserved
        assert "y" in baked.columns
