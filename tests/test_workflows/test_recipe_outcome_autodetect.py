"""Recipe workflows with no formula must keep a conventional outcome.

Regression: ``step_pca`` (columns omitted) treated every numeric column as a
predictor when the recipe had no formula, so ``y`` was replaced by principal
components and ``Workflow.fit`` raised "Could not auto-detect outcome column".
"""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_recipes import recipe
from py_workflows import workflow


def _frame(outcome_name="y", n=80):
    rng = np.random.default_rng(0)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x3 = rng.normal(size=n)
    x4 = rng.normal(size=n)
    x5 = rng.normal(size=n)
    outcome = 1.5 * x1 - 0.7 * x2 + 0.2 * x3 + rng.normal(scale=0.05, size=n)
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "x4": x4, "x5": x5, outcome_name: outcome})


@pytest.mark.parametrize("outcome_name", ["y", "target", "outcome"])
def test_pca_without_formula_preserves_conventional_outcome(outcome_name):
    df = _frame(outcome_name)
    baked = recipe().step_normalize().step_pca(num_comp=3).prep(df).bake(df)

    assert outcome_name in baked.columns
    assert list(df[outcome_name]) == pytest.approx(list(baked[outcome_name]))
    assert "x1" not in baked.columns
    assert {"PC1", "PC2", "PC3"} <= set(baked.columns)


def test_workflow_fit_autodetects_outcome_after_pca():
    df = _frame("y")
    wf = (
        workflow()
        .add_recipe(recipe().step_normalize().step_pca(num_comp=3))
        .add_model(linear_reg())
    )
    fit = wf.fit(df)

    assert fit.formula.split("~", 1)[0].strip() == "y"
    preds = fit.predict(df)
    assert ".pred" in preds.columns
    assert len(preds) == len(df)
    assert not preds[".pred"].isna().any()


def test_explicit_formula_outcome_wins_over_conventional_name():
    """A formula outcome is not replaced by a column literally named ``y``."""
    df = _frame("y")
    df["sales"] = df["y"] * 2
    baked = recipe("sales ~ x1 + x2 + x3 + x4 + x5").step_pca(num_comp=2).prep(df).bake(df)

    assert "sales" in baked.columns
    assert "y" not in baked.columns
