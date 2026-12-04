"""A story can read a fit's sensitivity. An OptimizeResult needs decision_note."""

import numpy as np
import pandas as pd
import pytest

from py_optimize import optimize_inputs
from py_optimize.result_access import decision_note
from py_parsnip import linear_reg
from py_story import ModelStory
from py_workflows import workflow


def test_story_scores_the_fit_and_cannot_summarise_the_decision():
    rng = np.random.default_rng(0)
    x = rng.normal(1.0, 0.4, 25)
    z = rng.normal(0.0, 0.4, 25)
    frame = pd.DataFrame({"x": x, "z": z, "y": 2.0 * x + 0.5 * z})
    fit = workflow().add_formula("y ~ x + z").add_model(linear_reg()).fit(frame)
    story = ModelStory(fit, frame, target_col="y")
    importance = story.analyze_importance()
    assert "feature" in importance.columns
    assert set(importance["feature"]) >= {"x", "z"}
    assert isinstance(story.sensitivity_caveats(), list)

    found = optimize_inputs(
        fit,
        {"x": 0.0, "z": 0.0},
        {"x": {"low": 0.0, "high": 3.0}},
        objective="maximize",
        method="linprog",
        seed=1,
    )
    held = ModelStory(found, frame, target_col="y")
    with pytest.raises(AttributeError, match="extract_outputs"):
        held.generate_executive_summary()
    note = decision_note(found)
    assert "x" in note
    assert found.method in note
