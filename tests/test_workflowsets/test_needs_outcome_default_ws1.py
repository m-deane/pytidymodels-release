"""Regression test for WS-1 (ultra review 2026-06-10).

``WorkflowSet._pre_prep_recipes_for_groups`` wrapped
``wf._recipe_requires_outcome(recipe_obj)`` in ``except Exception:
needs_outcome = False`` — if the supervised check itself errored, supervised
recipes were silently prepped predictors-only (supervised steps no-op with
zero signal).

Fix: default to True on failure (safe direction — worst case the outcome is
present during prep) and emit a UserWarning naming the failure.
"""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_recipes import recipe
from py_workflows import workflow
from py_workflows.workflow import Workflow
from py_workflowsets import WorkflowSet


class FakeSplit:
    def __init__(self, df):
        self._df = df

    def training(self):
        return self._df


@pytest.fixture
def df():
    rng = np.random.default_rng(3)
    n = 40
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = 2 * x1 - x2 + rng.normal(scale=0.1, size=n)
    return pd.DataFrame({"group": "a", "y": y, "x1": x1, "x2": x2})


def _make_ws(df):
    rec = recipe("y ~ x1 + x2", df.drop(columns=["group"])).step_pls(
        columns=["x1", "x2"], outcome="y", num_comp=1
    )
    wf = workflow().add_recipe(rec).add_model(linear_reg())
    return WorkflowSet.from_workflows([("wf1", wf)])


def test_needs_outcome_check_failure_defaults_to_true(df, monkeypatch):
    """If _recipe_requires_outcome raises, the recipe must be prepped WITH the
    outcome (pre-fix: silently prepped predictors-only -> StepPls degraded)."""
    ws = _make_ws(df)

    def boom(self, recipe_obj):
        raise RuntimeError("synthetic failure in supervised check")

    monkeypatch.setattr(Workflow, "_recipe_requires_outcome", boom)

    resamples = {"a": [FakeSplit(df)]}
    with pytest.warns(UserWarning, match="Assuming it does"):
        prepped = ws._pre_prep_recipes_for_groups(resamples, group_col="group")

    prepared = prepped["a"]["wf1"]
    # The supervised StepPls must have actually fitted (outcome was present).
    pls_steps = [s for s in prepared.prepared_steps if type(s).__name__ == "PreparedStepPls"]
    assert pls_steps, "PreparedStepPls missing from prepared recipe"
    assert (
        pls_steps[0].transformer is not None
    ), "StepPls was prepped without the outcome (WS-1 regression)"


def test_needs_outcome_normal_path_unaffected(df):
    ws = _make_ws(df)
    resamples = {"a": [FakeSplit(df)]}
    prepped = ws._pre_prep_recipes_for_groups(resamples, group_col="group")
    prepared = prepped["a"]["wf1"]
    pls_steps = [s for s in prepared.prepared_steps if type(s).__name__ == "PreparedStepPls"]
    assert pls_steps and pls_steps[0].transformer is not None
