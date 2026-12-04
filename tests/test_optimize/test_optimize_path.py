"""Public ``optimize_path`` search over a forecast horizon (W2-A)."""

import types

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_workflows import workflow

from py_optimize import OptimizeResult, optimize_inputs, optimize_path
from py_optimize.constraints import parse_path_constraints, path_violation


def _mock_arima_reg():
    """Wave 1-C mock: stored spec model_type is arima_reg."""
    spec = types.SimpleNamespace(model_type="arima_reg")
    model_fit = types.SimpleNamespace(spec=spec, engine="auto_arima")
    return types.SimpleNamespace(fit=model_fit)


def _linear_fit(formula, data):
    return workflow().add_formula(formula).add_model(linear_reg()).fit(data)


@pytest.fixture(scope="module")
def price_fit():
    """Noiseless ``y = 2 * price``. The slope points at the upper bound."""
    price = np.linspace(0.0, 20.0, 41)
    data = pd.DataFrame({"y": 2.0 * price, "price": price})
    return _linear_fit("y ~ price", data)


@pytest.fixture(scope="module")
def signed_price_fit():
    """``y = price * sign``. The sign flips which bound maximises that step."""
    price = np.tile(np.linspace(0.0, 10.0, 21), 2)
    sign = np.repeat([1.0, -1.0], 21)
    data = pd.DataFrame({"y": price * sign, "price": price, "sign": sign})
    return _linear_fit("y ~ price:sign", data)


@pytest.fixture(scope="module")
def flat_fit():
    """Price does not move the prediction, so the path depends on the seed."""
    price = np.linspace(0.0, 10.0, 30)
    data = pd.DataFrame({"y": np.full(30, 3.0), "price": price})
    return _linear_fit("y ~ price", data)


def test_maximize_sum_moves_price_toward_bound(price_fit):
    new_data = pd.DataFrame({"price": [6.0, 6.5, 7.0]})
    result = optimize_path(
        price_fit,
        new_data,
        decision_vars={"price": (5, 10)},
        objective="maximize",
        reduce="sum",
        seed=0,
    )
    assert isinstance(result, OptimizeResult)
    assert len(result.best_path) == 3
    prices = np.asarray(result.best_path["price"], dtype=float)
    assert prices == pytest.approx([10.0, 10.0, 10.0], abs=1e-2)
    assert list(result.best_inputs.values()) == pytest.approx([10.0, 10.0, 10.0], abs=1e-2)
    payload = result.to_dict()
    for key in (
        "best_inputs",
        "predicted",
        "baseline_predicted",
        "improvement",
        "history",
        "n_evals",
        "converged",
        "method",
        "warnings",
        "sign_check",
        "by_group",
    ):
        assert key in payload
    assert payload["best_path"] == result.best_path.to_dict(orient="records")
    assert len(payload["best_path"]) == 3


def test_ramp_constraint_binds(signed_price_fit):
    new_data = pd.DataFrame({"price": [5.0, 5.0, 5.0], "sign": [1.0, -1.0, 1.0]})
    ramp = {"type": "ramp", "column": "price", "max_delta": 1.0}
    result = optimize_path(
        signed_price_fit,
        new_data,
        decision_vars={"price": (0.0, 10.0)},
        objective="maximize",
        reduce="sum",
        constraints=[ramp],
        seed=1,
        n_starts=8,
        max_evals=200,
    )
    prices = np.asarray(result.best_path["price"], dtype=float)
    assert len(prices) == 3
    assert np.all(np.abs(np.diff(prices)) <= 1.0 + 1e-5)
    specs = parse_path_constraints([ramp])
    assert path_violation(result.best_path, [], [], specs) == pytest.approx(0.0, abs=1e-6)


def test_optimize_inputs_still_refuses_arima_reg():
    fit = _mock_arima_reg()
    with pytest.raises(ValueError, match="arima_reg"):
        optimize_inputs(
            fit,
            baseline={"price": 1.0},
            decision_vars={"price": (0.0, 2.0)},
        )


def test_predict_scorer_still_refuses_arima_reg():
    fit = _mock_arima_reg()
    new_data = pd.DataFrame({"price": [1.0, 1.5]})
    with pytest.raises(ValueError, match="arima_reg"):
        optimize_path(
            fit,
            new_data,
            decision_vars={"price": (0.0, 2.0)},
            scorer="predict",
        )


def test_empty_horizon_raises(price_fit):
    empty = pd.DataFrame({"price": pd.Series(dtype=float)})
    with pytest.raises(ValueError, match=r"new_data|horizon") as caught:
        optimize_path(
            price_fit,
            empty,
            decision_vars={"price": (5, 10)},
        )
    message = str(caught.value).lower()
    assert "at least one" in message
    assert "step" in message


def test_infeasible_constraints_return_least_violating(price_fit):
    cumulative = {"type": "cumulative", "column": "price", "ub": 1.0}
    new_data = pd.DataFrame({"price": [7.0, 8.0, 9.0]})
    result = optimize_path(
        price_fit,
        new_data,
        decision_vars={"price": (5.0, 10.0)},
        objective="maximize",
        reduce="sum",
        constraints=[cumulative],
        seed=3,
        n_starts=4,
        max_evals=40,
    )
    assert result.converged is False
    assert any(
        "least" in message.lower() and "violat" in message.lower() for message in result.warnings
    )
    specs = parse_path_constraints([cumulative])
    chosen = path_violation(result.best_path, [], [], specs)
    assert chosen > 0.0
    assert chosen == pytest.approx(float(result.history["violation"].min()))


def test_same_seed_repeats_best_path(flat_fit):
    kwargs = dict(
        new_data=pd.DataFrame({"price": [4.0, 5.0, 6.0]}),
        decision_vars={"price": (0.0, 10.0)},
        objective="maximize",
        reduce="sum",
        seed=11,
        n_starts=3,
        max_evals=24,
    )
    first = optimize_path(flat_fit, **kwargs)
    second = optimize_path(flat_fit, **kwargs)
    assert first.best_inputs == second.best_inputs
    pd.testing.assert_frame_equal(
        first.best_path.reset_index(drop=True),
        second.best_path.reset_index(drop=True),
    )


def test_predict_call_budget_at_most_evals_times_horizon():
    price = np.linspace(0.0, 12.0, 25)
    data = pd.DataFrame({"y": 1.5 * price, "price": price})
    fit = _linear_fit("y ~ price", data)
    calls = {"n": 0}
    original = fit.predict

    def _spy(frame, *args, **kwargs):
        calls["n"] += 1
        return original(frame, *args, **kwargs)

    fit.predict = _spy
    new_data = pd.DataFrame({"price": [6.0, 7.0, 8.0]})
    horizon = len(new_data)
    n_starts = 4
    try:
        result = optimize_path(
            fit,
            new_data,
            decision_vars={"price": (5.0, 10.0)},
            objective="maximize",
            reduce="sum",
            seed=1,
            n_starts=n_starts,
            max_evals=40,
        )
    finally:
        fit.predict = original
    # docs/design/optimisation.md extras on top of scored candidates:
    # one baseline path, the initial population, and one local polish.
    extras = horizon * (1 + n_starts + 1)
    assert calls["n"] <= result.n_evals * horizon + extras
    assert result.n_evals >= 1


def test_optimize_path_exported_from_package():
    import py_optimize

    assert "optimize_path" in py_optimize.__all__
    assert py_optimize.optimize_path is optimize_path
    assert callable(optimize_path)
