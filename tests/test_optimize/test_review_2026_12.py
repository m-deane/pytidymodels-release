"""Defects found in the December 2026 py_optimize review.

Each test fails on the behaviour at origin/main (3ae628157) and passes once
the refusal or the projection matches the composition contract.
"""

import numpy as np
import pandas as pd
import pytest

from py_optimize import opt_spec, optimize_desirability, optimize_inputs, optimize_path
from py_optimize.optimize import _NOT_AFFINE
from py_optimize.space import decode_vector, parse_decision_vars
from py_parsnip import linear_reg
from py_workflows import workflow


@pytest.fixture(scope="module")
def linear_fit():
    x = np.linspace(0.0, 10.0, 40)
    z = np.sin(np.arange(40.0))
    data = pd.DataFrame({"y": 2.0 * x + z, "x": x, "z": z})
    return workflow().add_formula("y ~ x + z").add_model(linear_reg()).fit(data)


@pytest.fixture(scope="module")
def curved_fit():
    x = np.linspace(-2.0, 5.0, 40)
    data = pd.DataFrame({"y": -((x - 1.5) ** 2), "x": x})
    return workflow().add_formula("y ~ x + I(x**2)").add_model(linear_reg()).fit(data)


@pytest.fixture(scope="module")
def nested_fit():
    frames = []
    for store, slope in (("A", 2.0), ("B", 1.0)):
        x = np.linspace(0.0, 5.0, 30)
        frames.append(pd.DataFrame({"store": store, "y": slope * x, "x": x}))
    return (
        workflow()
        .add_formula("y ~ x")
        .add_model(linear_reg())
        .fit_nested(pd.concat(frames, ignore_index=True), group_col="store", min_group_size=30)
    )


def test_integer_projection_stays_inside_non_integer_bounds():
    variables = parse_decision_vars({"n": (1.2, 3.8, "integer")})
    decoded = decode_vector(np.array([1.2]), variables)
    assert decoded["n"] in (2, 3)
    assert 1.2 <= decoded["n"] <= 3.8


def test_integer_bounds_with_no_integer_name_the_variable():
    with pytest.raises(ValueError, match="'n'"):
        parse_decision_vars({"n": (0.2, 0.8, "integer")})


def test_integer_baseline_is_scored_on_an_integer_inside_the_bounds(linear_fit):
    result = optimize_inputs(
        linear_fit,
        {"x": 1.2, "z": 0.0},
        {"x": (1.2, 3.8, "integer")},
        seed=1,
        n_starts=1,
        max_evals=4,
    )
    assert result.baseline_inputs["x"] in (2, 3)
    assert result.best_inputs["x"] in (2, 3)


def test_shared_constraint_with_new_data_names_new_data(nested_fit):
    horizon = pd.DataFrame({"x": [1.0, 2.0]})
    spec = opt_spec(
        nested_fit,
        baseline={"x": 1.0},
        decision_vars={"x": (0.0, 5.0)},
        new_data=horizon,
    ).add_constraint({"coef": {"x": 1.0}, "ub": 6.0}, shared=True)
    with pytest.raises(ValueError, match="new_data"):
        spec.fit()


def test_path_milp_names_method(linear_fit):
    horizon = pd.DataFrame({"x": [1.0, 2.0], "z": [0.1, 0.2]})
    with pytest.raises(ValueError, match="method='milp'"):
        optimize_path(linear_fit, horizon, {"x": (0.0, 10.0)}, method="milp")


def test_path_linprog_on_an_integer_lever_names_the_kind(linear_fit):
    horizon = pd.DataFrame({"x": [1.0, 2.0], "z": [0.1, 0.2]})
    with pytest.raises(ValueError, match="continuous"):
        optimize_path(
            linear_fit,
            horizon,
            {"x": (0, 4, "integer")},
            method="linprog",
        )


def test_curved_path_names_the_non_affine_cause(curved_fit):
    horizon = pd.DataFrame({"x": [0.0, 1.0, 2.0]})
    result = optimize_path(
        curved_fit,
        horizon,
        {"x": (-2.0, 5.0)},
        method="auto",
        n_starts=1,
        max_evals=8,
        seed=1,
    )
    assert _NOT_AFFINE in result.warnings
    assert result.method != "linprog"
    with pytest.raises(ValueError, match="not affine"):
        optimize_path(curved_fit, horizon, {"x": (-2.0, 5.0)}, method="linprog")


def test_ramp_on_a_one_row_search_names_the_horizon_entry_point(linear_fit):
    ramp = {"type": "ramp", "column": "x", "max_delta": 1.0}
    with pytest.raises(ValueError, match="optimize_path"):
        optimize_inputs(
            linear_fit,
            {"x": 1.0, "z": 0.0},
            {"x": (0.0, 10.0)},
            constraints=[ramp],
        )


def test_expected_signs_of_the_wrong_type_is_a_value_error(linear_fit):
    with pytest.raises(ValueError, match="expected_signs"):
        optimize_inputs(
            linear_fit,
            {"x": 1.0, "z": 0.0},
            {"x": (0.0, 10.0)},
            expected_signs=["x"],
        )


def test_bool_seed_and_fractional_budget_are_refused(linear_fit):
    baseline = {"x": 1.0, "z": 0.0}
    space = {"x": (0.0, 10.0)}
    with pytest.raises(ValueError, match="seed"):
        optimize_inputs(linear_fit, baseline, space, seed=True, n_starts=1, max_evals=2)
    with pytest.raises(ValueError, match="n_starts"):
        optimize_inputs(linear_fit, baseline, space, n_starts=1.5, max_evals=2, seed=1)


def test_desirability_horizon_rejects_an_unknown_method_without_offering_linprog(linear_fit):
    other = linear_fit
    fits = {"margin": linear_fit, "cost": other}
    specs = {
        "margin": {"goal": "maximize", "low": 0.0, "high": 30.0},
        "cost": {"goal": "minimize", "low": 0.0, "high": 30.0},
    }
    horizon = pd.DataFrame({"x": [1.0, 2.0], "z": [0.1, 0.2]})
    with pytest.raises(ValueError, match="differential_evolution") as caught:
        optimize_desirability(
            fits,
            specs,
            decision_vars={"x": (0.0, 10.0)},
            new_data=horizon,
            method="not_a_solver",
        )
    assert "linprog" not in str(caught.value)
