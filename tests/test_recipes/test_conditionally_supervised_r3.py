"""Regression tests for R-3 (ultra review 2026-06-10).

StepLagAuto(method='ccf') and StepTsfresh(select_features=True) require the
outcome during prep but inherited ``is_supervised=False`` and were absent from
the workflow allowlist — under nested/per-group prep the outcome was stripped
and CCF/tsfresh-selection silently degraded.

Fix: ``is_supervised`` is now a property reflecting the configuration.
"""

import pandas as pd
import pytest

from py_recipes.steps.timeseries_auto import StepLagAuto
from py_recipes.steps.tsfresh_integration import StepTsfresh
from py_workflows.workflow import Workflow, _step_is_supervised


class TestStepLagAutoSupervision:
    def test_ccf_is_supervised(self):
        step = StepLagAuto(outcome="y", method="ccf")
        assert step.is_supervised is True
        assert _step_is_supervised(step) is True

    @pytest.mark.parametrize("method", ["acf", "pacf"])
    def test_acf_pacf_unsupervised(self, method):
        step = StepLagAuto(method=method)
        assert step.is_supervised is False
        assert _step_is_supervised(step) is False


class TestStepTsfreshSupervision:
    def test_select_features_is_supervised(self):
        step = StepTsfresh(outcome="y", select_features=True)
        assert step.is_supervised is True
        assert _step_is_supervised(step) is True

    def test_extraction_only_unsupervised(self):
        step = StepTsfresh(select_features=False)
        assert step.is_supervised is False
        assert _step_is_supervised(step) is False


class TestWorkflowRecipeRequiresOutcome:
    def test_recipe_with_ccf_lag_auto_requires_outcome(self):
        from py_recipes import recipe

        df = pd.DataFrame({"y": range(30), "x1": range(30)}, dtype=float)
        rec = recipe("y ~ x1", df).add_step(StepLagAuto(outcome="y", method="ccf", max_lag=5))
        wf = Workflow(preprocessor=rec)
        assert wf._recipe_requires_outcome(rec) is True

    def test_recipe_with_acf_lag_auto_does_not_require_outcome(self):
        from py_recipes import recipe

        df = pd.DataFrame({"y": range(30), "x1": range(30)}, dtype=float)
        rec = recipe("y ~ x1", df).add_step(StepLagAuto(method="acf", max_lag=5))
        wf = Workflow(preprocessor=rec)
        assert wf._recipe_requires_outcome(rec) is False
