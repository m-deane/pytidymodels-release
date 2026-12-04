"""Exact linear solutions, expected signs, and multi-response desirability."""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_recipes import recipe
from py_workflows import workflow

from py_optimize import optimize_desirability, optimize_inputs


def _plane(coef_x=2.0, coef_z=3.0, n=40):
    """Noiseless ``y = coef_x * x + coef_z * z``."""
    rng = np.random.default_rng(0)
    x = rng.uniform(0.0, 5.0, n)
    z = rng.uniform(0.0, 4.0, n)
    y = coef_x * x + coef_z * z
    data = pd.DataFrame({"y": y, "x": x, "z": z})
    return workflow().add_formula("y ~ x + z").add_model(linear_reg()).fit(data)


def _response(column, slope, n=21):
    x = np.linspace(0.0, 10.0, n)
    data = pd.DataFrame({"x": x, column: slope * x})
    return workflow().add_formula(f"{column} ~ x").add_model(linear_reg()).fit(data)


def test_auto_selects_linprog_for_a_linear_model():
    fit = _plane()
    result = optimize_inputs(
        fit,
        baseline={"x": 1.0, "z": 1.0},
        decision_vars={"x": (0.0, 5.0), "z": (0.0, 4.0)},
        objective="maximize",
    )
    assert result.method == "linprog"
    assert result.best_inputs["x"] == pytest.approx(5.0, abs=1e-6)
    assert result.best_inputs["z"] == pytest.approx(4.0, abs=1e-6)
    assert result.predicted >= result.baseline_predicted
    assert result.converged
    assert len(result.history) == result.n_evals


def test_heuristic_matches_linprog_on_a_linear_model():
    fit = _plane()
    kwargs = dict(
        baseline={"x": 1.0, "z": 1.0},
        decision_vars={"x": (0.0, 5.0), "z": (0.0, 4.0)},
        objective="maximize",
    )
    exact = optimize_inputs(fit, method="auto", **kwargs)
    heuristic = optimize_inputs(
        fit, method="differential_evolution", seed=1, n_starts=6, max_evals=120, **kwargs
    )
    assert exact.method == "linprog"
    assert heuristic.method == "differential_evolution+polish"
    assert heuristic.best_inputs["x"] == pytest.approx(exact.best_inputs["x"], abs=1e-2)
    assert heuristic.best_inputs["z"] == pytest.approx(exact.best_inputs["z"], abs=1e-2)


def test_linear_constraint_binds_the_steeper_slope():
    fit = _plane()
    result = optimize_inputs(
        fit,
        baseline={"x": 1.0, "z": 1.0},
        decision_vars={"x": (0.0, 5.0), "z": (0.0, 4.0)},
        constraints=[{"coef": {"x": 1.0, "z": 1.0}, "ub": 3.0}],
        objective="maximize",
    )
    assert result.method == "linprog"
    assert result.best_inputs["x"] == pytest.approx(0.0, abs=1e-6)
    assert result.best_inputs["z"] == pytest.approx(3.0, abs=1e-6)
    assert result.best_inputs["x"] + result.best_inputs["z"] <= 3.0 + 1e-6


def test_integer_linear_model_uses_milp():
    n = np.linspace(0.0, 7.0, 15)
    data = pd.DataFrame({"y": n, "n": n})
    fit = workflow().add_formula("y ~ n").add_model(linear_reg()).fit(data)
    result = optimize_inputs(
        fit,
        baseline={"n": 1},
        decision_vars={"n": (0, 7, "integer")},
        objective="maximize",
    )
    assert result.method == "milp"
    assert result.best_inputs["n"] == 7
    assert isinstance(result.best_inputs["n"], int)


def test_normalized_linear_recipe_stays_on_linprog():
    rng = np.random.default_rng(2)
    x = rng.uniform(0.0, 5.0, 40)
    z = rng.uniform(0.0, 4.0, 40)
    data = pd.DataFrame({"y": 2.0 * x + 3.0 * z, "x": x, "z": z})
    rec = recipe("y ~ x + z", data).step_normalize(["x", "z"])
    fit = workflow().add_recipe(rec).add_model(linear_reg()).fit(data)
    result = optimize_inputs(
        fit,
        baseline={"x": 1.0, "z": 1.0},
        decision_vars={"x": (0.0, 5.0), "z": (0.0, 4.0)},
        objective="maximize",
    )
    assert result.method == "linprog"
    assert result.best_inputs["x"] == pytest.approx(5.0, abs=1e-5)
    assert result.best_inputs["z"] == pytest.approx(4.0, abs=1e-5)


def test_sign_check_flags_a_price_increase():
    rng = np.random.default_rng(3)
    price = rng.uniform(0.0, 10.0, 60)
    ads = rng.uniform(0.0, 10.0, 60)
    data = pd.DataFrame({"y": 3.0 * price + 0.5 * ads, "price": price, "ads": ads})
    fit = workflow().add_formula("y ~ price + ads").add_model(linear_reg()).fit(data)
    result = optimize_inputs(
        fit,
        baseline={"price": 1.0, "ads": 1.0},
        decision_vars={"price": (0.0, 10.0), "ads": (0.0, 10.0)},
        objective="maximize",
        expected_signs={"price": -1},
    )
    assert result.method == "linprog"
    assert result.best_inputs["price"] == pytest.approx(10.0, abs=1e-6)
    price_row = result.sign_check.loc[result.sign_check["variable"] == "price"].iloc[0]
    assert price_row["direction"] == 1
    assert bool(price_row["contradicts"]) is True
    assert not any("no expected signs" in message.lower() for message in result.warnings)
    # The attribute is read when the argument is omitted. Two free variables,
    # so the sign is a flag rather than a one-dimensional shortcut.
    signed = (
        workflow()
        .add_expected_signs({"price": -1})
        .add_formula("y ~ price + ads")
        .add_model(linear_reg())
        .fit(data)
    )
    assert signed.expected_signs["price"] == -1
    from_attribute = optimize_inputs(
        signed,
        baseline={"price": 1.0, "ads": 1.0},
        decision_vars={"price": (0.0, 10.0), "ads": (0.0, 10.0)},
        objective="maximize",
    )
    assert bool(from_attribute.sign_check["contradicts"].any()) is True


def test_monotone_shortcut_returns_the_bound():
    n = np.linspace(0.0, 4.0, 12)
    # The fitted slope is positive and agrees with the declared sign, so maximize
    # takes the top bound without a search.
    data = pd.DataFrame({"y": n, "x": n})
    fit = workflow().add_formula("y ~ x").add_model(linear_reg()).fit(data)
    result = optimize_inputs(
        fit,
        baseline={"x": 1.0},
        decision_vars={"x": (0.0, 4.0)},
        objective="maximize",
        expected_signs={"x": 1},
    )
    assert result.method == "monotone_bound"
    assert result.best_inputs["x"] == pytest.approx(4.0)
    row = result.sign_check.iloc[0]
    assert row["expected_sign"] == 1
    assert row["direction"] == 1
    assert bool(row["contradicts"]) is False


def test_monotone_negative_sign_takes_the_lower_bound():
    n = np.linspace(0.0, 4.0, 12)
    data = pd.DataFrame({"y": -n, "x": n})
    fit = workflow().add_formula("y ~ x").add_model(linear_reg()).fit(data)
    result = optimize_inputs(
        fit,
        baseline={"x": 2.0},
        decision_vars={"x": (0.0, 4.0)},
        objective="maximize",
        expected_signs={"x": -1},
    )
    assert result.method == "monotone_bound"
    assert result.best_inputs["x"] == pytest.approx(0.0)
    assert bool(result.sign_check.iloc[0]["contradicts"]) is False


def test_r11_module_expected_signs_are_read_when_present():
    """Read ``fit.expected_signs``. Skip until that module is on the tree."""
    pytest.importorskip("py_workflows.economic_constraints")
    n = np.linspace(0.0, 4.0, 12)
    data = pd.DataFrame({"y": n, "x": n})
    spec = workflow()
    if hasattr(spec, "add_expected_signs"):
        spec = spec.add_expected_signs({"x": 1})
    fit = spec.add_formula("y ~ x").add_model(linear_reg()).fit(data)
    if not hasattr(spec, "add_expected_signs"):
        fit.expected_signs = {"x": 1}
    result = optimize_inputs(
        fit,
        baseline={"x": 1.0},
        decision_vars={"x": (0.0, 4.0)},
        objective="maximize",
    )
    assert result.method == "monotone_bound"
    assert result.best_inputs["x"] == pytest.approx(4.0)


def test_desirability_balances_two_responses():
    sales = _response("sales", 1.0)
    cost = _response("cost", 1.0)
    result = optimize_desirability(
        {"sales": sales, "cost": cost},
        {
            "sales": {"goal": "maximize", "low": 0.0, "high": 10.0},
            "cost": {"goal": "minimize", "low": 0.0, "high": 10.0},
        },
        baseline={"x": 2.0},
        decision_vars={"x": (0.0, 10.0)},
        seed=1,
        n_starts=6,
        max_evals=80,
    )
    # d_sales = x/10, d_cost = (10-x)/10, geometric mean peaks at x = 5.
    assert result.best_inputs["x"] == pytest.approx(5.0, abs=1e-2)
    assert result.predicted == pytest.approx(0.5, abs=1e-2)
    assert result.predicted >= result.baseline_predicted - 1e-8


def test_quadratic_auto_stays_on_the_heuristic(quadratic_fit):
    result = optimize_inputs(
        quadratic_fit,
        baseline={"x": 0.0, "z": 0.5},
        decision_vars={"x": (-5.0, 5.0)},
        objective="maximize",
        seed=1,
    )
    assert "linprog" not in result.method
    assert "milp" not in result.method
    assert result.best_inputs["x"] == pytest.approx(1.5, abs=1e-2)
    assert any("expected sign" in message.lower() for message in result.warnings)
