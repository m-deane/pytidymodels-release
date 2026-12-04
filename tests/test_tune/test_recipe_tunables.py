"""tune() discovery and application for recipe-step fields."""

import warnings

import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_recipes import recipe
from py_tune import tune, tunable
from py_tune.tune import _discover_tunables_from_workflow, _update_workflow_params
from py_workflows import workflow


def _workflow():
    rec = recipe().step_pca(columns=["x1", "x2"], num_comp=tune())
    spec = linear_reg(penalty=tune())
    return workflow().add_recipe(rec).add_model(spec), rec


def test_discover_recipe_and_model_tunables():
    wf, _rec = _workflow()
    found = _discover_tunables_from_workflow(wf)
    assert "penalty" in found
    assert "recipe_0_num_comp" in found
    assert found["recipe_0_num_comp"]["type"] == "int"


def test_tunable_declares_recipe_and_model_args():
    """tunable() lists the dials-style args, including ones not marked tune()."""
    wf, _rec = _workflow()
    table = tunable(wf)
    assert list(table.columns) == ["name", "call_info", "source", "component", "component_id"]
    penalty = table[table["name"] == "penalty"].iloc[0]
    assert penalty["source"] == "model_spec"
    assert penalty["component"] == "linear_reg"
    assert penalty["call_info"]["fun"] == "penalty"
    num_comp = table[table["name"] == "num_comp"].iloc[0]
    assert num_comp["source"] == "recipe"
    assert num_comp["component_id"] == "step_0"


def test_discover_recipe_only_tunable():
    rec = recipe().step_pca(num_comp=tune())
    wf = workflow().add_recipe(rec).add_model(linear_reg())
    found = _discover_tunables_from_workflow(wf)
    assert list(found) == ["recipe_0_num_comp"]


def test_update_applies_recipe_key_without_mutating_original():
    wf, rec = _workflow()
    updated = _update_workflow_params(wf, {"penalty": 0.2, "recipe_0_num_comp": 2})
    assert updated.spec.args["penalty"] == 0.2
    assert updated.preprocessor.steps[0].num_comp == 2
    assert rec.steps[0].num_comp != 2
    assert wf.preprocessor.steps[0].num_comp != 2
    assert wf.spec.args["penalty"] != 0.2


def test_unknown_recipe_field_warns_when_another_tunable_is_known():
    rec = recipe().step_log(base=tune(), inplace=True).step_pca(num_comp=tune())
    wf = workflow().add_recipe(rec).add_model(linear_reg())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        found = _discover_tunables_from_workflow(wf)
    assert "recipe_1_num_comp" in found
    assert any("recipe_0_base" in str(item.message) for item in caught)


def test_no_tunables_raises():
    wf = workflow().add_recipe(recipe().step_pca(num_comp=2)).add_model(linear_reg())
    with pytest.raises(ValueError, match="no tunable"):
        _discover_tunables_from_workflow(wf)


def test_recipe_index_out_of_range():
    wf, _rec = _workflow()
    with pytest.raises(ValueError, match="out of range"):
        _update_workflow_params(wf, {"recipe_3_num_comp": 2})
