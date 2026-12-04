"""forge() must not demand the parent of an unquoted dotted column.

formulaic looks ``feat.one`` up as a column at fit time, so the design matrix
is correct, but ``model_spec.required_variables`` reports ``{'feat'}``. forge()
then refused predict with ``Required base columns missing: {'feat'}``.

#572 / #575 quoted rebuilt formulas and ``y ~ .`` expansion. Explicit formulas
and ``recipe_tune`` (which joins raw column names) still hit this path.
"""

import numpy as np
import pandas as pd
import pytest

from py_hardhat import forge, mold
from py_parsnip import linear_reg
from py_recipes import recipe
from py_skills_ai import run_workflow
from py_workflows import workflow


def _dotted_frame(n=40, seed=0):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "feat.one": rng.normal(size=n),
            "feat.two": rng.normal(size=n),
        }
    )
    frame["y"] = 2 * frame["feat.one"] - frame["feat.two"] + 0.05 * rng.normal(size=n)
    return frame


def test_mold_forge_explicit_dotted_predictors():
    frame = _dotted_frame()
    molded = mold("y ~ feat.one + feat.two", frame)
    assert molded.blueprint.model_spec.required_variables == {"feat"}
    forged = forge(frame.drop(columns="y"), molded.blueprint)
    assert len(forged.predictors) == len(frame)
    assert "feat.one" in forged.predictors.columns
    assert "feat.two" in forged.predictors.columns


def test_model_spec_explicit_dotted_formula_predicts():
    frame = _dotted_frame()
    pred = linear_reg().fit(frame, "y ~ feat.one + feat.two").predict(frame.drop(columns="y"))
    assert len(pred) == len(frame)
    assert np.isfinite(pred[".pred"]).all()


def test_workflow_explicit_dotted_formula_predicts():
    frame = _dotted_frame()
    rec = recipe("y ~ feat.one + feat.two", frame)
    pred = workflow().add_recipe(rec).add_model(linear_reg()).fit(frame).predict(frame)
    assert len(pred) == len(frame)
    assert np.isfinite(pred[".pred"]).all()


def test_recipe_tune_dotted_predictors_scores_held_out_rows():
    frame = _dotted_frame(n=60)
    result = run_workflow(
        "recipe_tune",
        frame=frame,
        outcome="y",
        grid=[{"penalty": 0.1}],
        folds=2,
    )
    assert np.isfinite(result["scores"]["rmse"]).all()
    assert result["scores"]["n_assess"].iloc[0] == len(frame) - result["train_rows"]


def test_dotted_predictor_still_required_when_absent():
    frame = _dotted_frame()
    molded = mold("y ~ feat.one + feat.two", frame)
    with pytest.raises(ValueError, match="feat.one"):
        forge(pd.DataFrame({"feat.two": [0.0, 1.0]}), molded.blueprint)
