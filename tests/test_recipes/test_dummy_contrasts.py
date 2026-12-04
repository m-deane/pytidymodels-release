"""step_dummy contrasts match R contr.* and column selectors still resolve."""

import numpy as np
import pandas as pd
import pytest

from py_recipes.recipe import Recipe
from py_recipes.selectors import one_of
from py_recipes.steps.causal_selection_advanced import StepSelectDoWhy, StepSelectIV
from py_recipes.steps.domain_constraints import StepSelectDomainConstraints
from py_recipes.steps.grouped_selection import StepSelectGrouped


def _factor_frame():
    color = pd.Series(["a", "b", "c", "a", "b", "c"], dtype="category")
    return pd.DataFrame({"color": color, "y": [1.0, 2.0, 3.0, 1.5, 2.5, 3.5]})


def _coded(contrasts):
    data = _factor_frame()
    prepared = Recipe("y ~ .").step_dummy(["color"], contrasts=contrasts).steps[-1].prep(data)
    baked = prepared.bake(data)
    return baked.filter(like="color_").to_numpy()


def test_treatment_keeps_every_level():
    baked = _coded("treatment")
    assert baked.shape[1] == 3
    # First row is level a: one-hot [1, 0, 0] in sorted category order.
    np.testing.assert_array_equal(baked[0], [1.0, 0.0, 0.0])


def test_sum_matches_contr_sum():
    expected = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]])
    baked = _coded("sum")
    assert baked.shape[1] == 2
    for row in baked:
        assert any(np.allclose(row, expected[i]) for i in range(3))


def test_helmert_matches_contr_helmert():
    expected = np.array([[-1.0, -1.0], [1.0, -1.0], [0.0, 2.0]])
    baked = _coded("helmert")
    for row in baked:
        assert any(np.allclose(row, expected[i]) for i in range(3))


def test_poly_matches_contr_poly_on_ordered_factor():
    data = _factor_frame()
    data["color"] = data["color"].cat.as_ordered()
    prepared = Recipe("y ~ .").step_dummy(["color"], contrasts="poly").steps[-1].prep(data)
    baked = prepared.bake(data)
    matrix = baked[["color_L", "color_Q"]].drop_duplicates().to_numpy()
    # R contr.poly for 3 levels, last row positive.
    expected = np.array(
        [
            [-np.sqrt(0.5), np.sqrt(1.0 / 6.0)],
            [0.0, -2.0 * np.sqrt(1.0 / 6.0)],
            [np.sqrt(0.5), np.sqrt(1.0 / 6.0)],
        ]
    )
    assert matrix.shape == (3, 2)
    assert np.allclose(np.sort(matrix[:, 0]), np.sort(expected[:, 0]), atol=1e-8)


def test_poly_rejects_unordered_column():
    with pytest.raises(ValueError, match="ordered"):
        Recipe("y ~ .").step_dummy(["color"], contrasts="poly").steps[-1].prep(_factor_frame())


def test_unknown_contrast_level_is_zero():
    data = _factor_frame()
    prepared = Recipe("y ~ .").step_dummy(["color"], contrasts="sum").steps[-1].prep(data)
    new = pd.DataFrame({"color": ["z"], "y": [0.0]})
    with pytest.warns(UserWarning, match="unseen"):
        baked = prepared.bake(new)
    assert np.allclose(baked.filter(like="color_").to_numpy(), 0.0)


def test_selector_reaches_step_dummy():
    data = _factor_frame()
    prepared = Recipe("y ~ .").step_dummy(one_of("color")).steps[-1].prep(data)
    baked = prepared.bake(data)
    assert any(column.startswith("color_") for column in baked.columns)


def test_domain_constraints_accept_a_selector():
    frame = pd.DataFrame({"x1": [1.0, 2.0], "x2": [3.0, 4.0], "y": [0.0, 1.0]})
    prepared = StepSelectDomainConstraints(columns=one_of("x1"), must_keep=[], forbidden=[]).prep(
        frame
    )
    assert prepared._selected_features == ["x1"]


def test_grouped_selection_resolves_a_selector():
    frame = pd.DataFrame({"x1": [1.0, 2.0], "x2": [3.0, 4.0], "g": ["a", "b"]})
    step = StepSelectGrouped(
        outcome="y",
        group_col="g",
        global_step=None,
        columns=one_of("x1"),
    )
    assert step._resolve_feat_cols(frame) == ["x1"]


def test_treatment_and_instrument_selectors():
    frame = pd.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0],
            "x1": [1.0, 0.0, 1.0, 0.0],
            "z1": [0.2, 0.4, 0.1, 0.3],
        }
    )
    prepared = StepSelectDoWhy(outcome="y", treatment_cols=one_of("x1"), top_n=1).prep(frame)
    assert set(prepared.causal_effects) <= {"x1"}
    assert "x1" in prepared.causal_effects
    iv = StepSelectIV(outcome="y", treatment_col="x1", instrument_cols=one_of("z1"), top_n=1).prep(
        frame
    )
    assert iv.instrument_cols == ["z1"]
