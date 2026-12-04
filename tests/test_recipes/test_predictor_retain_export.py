"""StepPredictorRetain is a top-level py_recipes export."""

import py_recipes
from py_recipes.steps.predictor_retain import StepPredictorRetain


def test_importable_and_listed():
    from py_recipes import StepPredictorRetain as top

    assert top is StepPredictorRetain
    assert "StepPredictorRetain" in py_recipes.__all__
    assert py_recipes.__all__.count("StepPredictorRetain") == 1
