"""Core search: analytic optimum, constraints, discrete variables, nested fits."""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_recipes import recipe
from py_workflows import workflow

from py_optimize import OptimizeResult, optimize_inputs


def test_quadratic_optimum_is_near_the_vertex(quadratic_fit):
    result = optimize_inputs(
        quadratic_fit,
        baseline={"x": 0.0, "z": 0.5},
        decision_vars={"x": (-5.0, 5.0)},
        objective="maximize",
        seed=1,
    )
    assert isinstance(result, OptimizeResult)
    assert result.best_inputs["x"] == pytest.approx(1.5, abs=1e-2)
    assert result.predicted >= result.baseline_predicted
    assert result.improvement == pytest.approx(
        result.predicted - result.baseline_predicted, abs=1e-8
    )
    assert len(result.history) == result.n_evals
    assert result.n_evals >= 1
    assert "x" in result.history.columns
    assert result.sign_check.empty
    assert any("expected sign" in message.lower() for message in result.warnings)


def test_same_seed_repeats_best_inputs(quadratic_fit):
    kwargs = dict(
        baseline={"x": -1.0, "z": 0.25},
        decision_vars={"x": (-5.0, 5.0)},
        objective="maximize",
        seed=1,
        n_starts=5,
        max_evals=60,
    )
    first = optimize_inputs(quadratic_fit, **kwargs)
    second = optimize_inputs(quadratic_fit, **kwargs)
    assert first.best_inputs == second.best_inputs
    assert first.predicted == second.predicted


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_bounds_and_linear_constraint_hold(quadratic_fit, seed):
    result = optimize_inputs(
        quadratic_fit,
        baseline={"x": 0.0, "z": 0.0},
        decision_vars={"x": (-5.0, 5.0), "z": (-5.0, 5.0)},
        constraints=[{"coef": {"x": 1.0, "z": 1.0}, "lb": -2.0, "ub": 0.5}],
        objective="maximize",
        seed=seed,
        n_starts=4,
        max_evals=80,
    )
    x = result.best_inputs["x"]
    z = result.best_inputs["z"]
    assert -5.0 - 1e-8 <= x <= 5.0 + 1e-8
    assert -5.0 - 1e-8 <= z <= 5.0 + 1e-8
    assert -2.0 - 1e-6 <= (x + z) <= 0.5 + 1e-6


def test_callable_constraint_is_respected(quadratic_fit):
    result = optimize_inputs(
        quadratic_fit,
        baseline={"x": 0.0, "z": 0.0},
        decision_vars={"x": (-5.0, 5.0)},
        constraints=[lambda row: row["x"] - 1.0],
        objective="maximize",
        seed=2,
    )
    assert result.best_inputs["x"] <= 1.0 + 1e-6


def test_minimize_goes_to_the_lower_end(quadratic_fit):
    result = optimize_inputs(
        quadratic_fit,
        baseline={"x": 0.0, "z": 0.0},
        decision_vars={"x": (-5.0, 5.0)},
        objective="minimize",
        seed=3,
    )
    # f(x) = 3x - x**2 on [-5, 5] is smallest at x = -5.
    assert result.best_inputs["x"] == pytest.approx(-5.0, abs=1e-2)
    assert result.improvement >= -1e-8


def test_integer_decision_hits_the_vertex(integer_quadratic_fit):
    result = optimize_inputs(
        integer_quadratic_fit,
        baseline={"n": 0},
        decision_vars={"n": {"low": 0, "high": 8, "type": "integer"}},
        objective="maximize",
        seed=1,
    )
    assert result.best_inputs["n"] == 4
    assert isinstance(result.best_inputs["n"], int)


def test_categorical_level_is_the_better_promo(promo_fit):
    result = optimize_inputs(
        promo_fit,
        baseline={"promo": 0, "x": 0.0},
        decision_vars={"promo": [0, 1]},
        objective="maximize",
        seed=1,
    )
    assert result.best_inputs["promo"] == 1
    assert result.predicted >= result.baseline_predicted
    assert result.method == "enumeration"


def test_outcome_cannot_be_a_decision_variable(quadratic_fit):
    with pytest.raises(ValueError, match="outcome"):
        optimize_inputs(
            quadratic_fit,
            baseline={"x": 0.0, "z": 0.0},
            decision_vars={"y": (-1.0, 1.0)},
            seed=1,
        )


def test_outcome_lag_cannot_be_a_decision_variable():
    rng = np.random.default_rng(4)
    price = np.linspace(1.0, 8.0, 30)
    sales = 20.0 + 0.4 * price + rng.normal(0.0, 0.05, size=30)
    data = pd.DataFrame({"sales": sales, "price": price})
    rec = recipe("sales ~ price", data).step_lag(["sales"], lags=[1]).step_naomit()
    fit = workflow().add_recipe(rec).add_model(linear_reg()).fit(data)
    with pytest.raises(ValueError, match="derived from the outcome"):
        optimize_inputs(
            fit,
            baseline={"price": 4.0, "sales": 20.0},
            decision_vars={"sales_lag1": (0.0, 40.0)},
            seed=1,
        )


def test_nested_group_finds_its_own_vertex(nested_quadratic_fit):
    result = optimize_inputs(
        nested_quadratic_fit,
        baseline={"x": 0.0},
        decision_vars={"x": (-1.0, 5.0)},
        objective="maximize",
        group="A",
        seed=1,
    )
    assert result.best_inputs["x"] == pytest.approx(1.0, abs=1e-2)
    assert result.by_group is None


def test_nested_all_groups_return_a_tidy_frame(nested_quadratic_fit):
    result = optimize_inputs(
        nested_quadratic_fit,
        baseline={"x": 0.0},
        decision_vars={"x": (-1.0, 5.0)},
        objective="maximize",
        seed=1,
    )
    assert set(result.by_group["group"]) == {"A", "B"}
    by_value = {row.group: row.value for row in result.by_group.itertuples(index=False)}
    assert by_value["A"] == pytest.approx(1.0, abs=1e-2)
    assert by_value["B"] == pytest.approx(3.0, abs=1e-2)


def test_baseline_dataframe_is_accepted(quadratic_fit):
    baseline = pd.DataFrame([{"x": 0.0, "z": 1.0}])
    result = optimize_inputs(
        quadratic_fit,
        baseline=baseline,
        decision_vars={"x": (-5.0, 5.0)},
        seed=1,
        max_evals=40,
        n_starts=4,
    )
    assert result.best_inputs["x"] == pytest.approx(1.5, abs=1e-2)


def test_group_on_a_single_fit_raises(quadratic_fit):
    with pytest.raises(ValueError, match="per-group"):
        optimize_inputs(
            quadratic_fit,
            baseline={"x": 0.0, "z": 0.0},
            decision_vars={"x": (-1.0, 1.0)},
            group="A",
        )


def test_fixed_and_decision_overlap_raises(quadratic_fit):
    with pytest.raises(ValueError, match="fixed"):
        optimize_inputs(
            quadratic_fit,
            baseline={"x": 0.0, "z": 0.0},
            decision_vars={"x": (-1.0, 1.0)},
            fixed={"x": 0.2},
        )


def test_prediction_value_rejects_wrong_row_count():
    from py_optimize.predict import prediction_value

    assert prediction_value(pd.DataFrame({".pred": [1.5]})) == 1.5
    for bad in (
        pd.DataFrame({".pred": [1.0, 99.0]}),
        pd.Series([1.0, 99.0]),
        np.array([1.0, 99.0]),
        pd.DataFrame({".pred": []}),
    ):
        with pytest.raises(ValueError, match="exactly one row"):
            prediction_value(bad)


def test_predict_last_reads_last_row_of_multirow_frame():
    from py_optimize.predict import predict_last

    class _Fit:
        def predict(self, frame):
            return pd.DataFrame({".pred": frame["x"].to_numpy() * 2.0})

    assert predict_last(_Fit(), pd.DataFrame({"x": [1.0, 2.0, 5.0]})) == 10.0
