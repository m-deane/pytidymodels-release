"""Roll-forward scoring on REAL workflow fits (formula lag column and step_lag recipe).

The oracle is independent of the code under test. A formula fit ``y ~ x + y_lag_1`` is
fitted on explicit lag columns, and the recipe fit is OLS on the same rows, so their
coefficients match. Chaining the formula fit's one-row predictions by hand gives the
rolled path that both routes must reproduce. Nothing here refits the stored fits.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_optimize import optimize_path
from py_optimize.roll_forward import make_roll_forward_score_fn
from py_parsnip import linear_reg
from py_recipes import recipe
from py_workflows import workflow

PATH_X = [0.5, -1.0, 2.0, 0.0]
H = len(PATH_X)


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    n = 60
    x = rng.normal(size=n)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 1.0 + 2.0 * x[t] + 0.5 * y[t - 1] + rng.normal(scale=0.1)
    return pd.DataFrame({"x": x, "y": y})


@pytest.fixture(scope="module")
def formula_fit(data):
    lagged = data.assign(y_lag_1=data["y"].shift(1)).dropna().reset_index(drop=True)
    return workflow().add_formula("y ~ x + y_lag_1").add_model(linear_reg()).fit(lagged)


@pytest.fixture(scope="module")
def recipe_fit(data):
    rec = recipe(data, "y ~ x").step_lag(["y"], lags=[1]).step_naomit()
    return workflow().add_recipe(rec).add_model(linear_reg()).fit(data)


def _oracle(formula_fit, last_y, path_x):
    preds, lag = [], last_y
    for xv in path_x:
        frame = pd.DataFrame({"x": [xv], "y_lag_1": [lag]})
        pred = float(formula_fit.predict(frame)[".pred"].iloc[0])
        preds.append(pred)
        lag = pred
    return preds


def _horizon():
    return pd.DataFrame({"x": [0.0] * H, "y": [np.nan] * H})


def test_formula_route_rolls_named_lag_columns(formula_fit, data):
    last_y = float(data["y"].iloc[-1])
    new_data = pd.DataFrame(
        {"x": [0.0] * H, "y_lag_1": [last_y] + [-99.0] * (H - 1), "y": [np.nan] * H}
    )
    with pytest.warns(UserWarning, match="y_lag_1"):
        score_fn = make_roll_forward_score_fn(
            formula_fit, new_data, outcome_col="y", reduce="sum", decision_names=["x"]
        )
    total, _ = score_fn(pd.DataFrame({"x": PATH_X}))
    assert total == pytest.approx(sum(_oracle(formula_fit, last_y, PATH_X)), abs=1e-8)


def test_formula_route_warns_exactly_once_per_construction(formula_fit, data):
    last_y = float(data["y"].iloc[-1])
    new_data = pd.DataFrame({"x": [0.0] * H, "y_lag_1": [last_y] * H, "y": [np.nan] * H})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        score_fn = make_roll_forward_score_fn(formula_fit, new_data, outcome_col="y")
        for _ in range(3):
            score_fn(pd.DataFrame({"x": PATH_X}))
    rolled = [w for w in caught if "treated as lags" in str(w.message)]
    assert len(rolled) == 1


def test_formula_route_without_lag_columns_does_not_warn(formula_fit):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        make_roll_forward_score_fn(formula_fit, _horizon(), outcome_col="y", decision_names=["x"])


def test_formula_route_refuses_named_lag_as_lever(formula_fit, data):
    last_y = float(data["y"].iloc[-1])
    new_data = pd.DataFrame({"x": [0.0] * H, "y_lag_1": [last_y] * H, "y": [np.nan] * H})
    with pytest.warns(UserWarning), pytest.raises(ValueError, match="y_lag_1"):
        optimize_path(
            formula_fit,
            new_data,
            decision_vars={"y_lag_1": (0.0, 5.0)},
            roll_forward=True,
            seed=0,
            max_evals=20,
        )


def test_recipe_route_matches_oracle(formula_fit, recipe_fit, data):
    score_fn = make_roll_forward_score_fn(
        recipe_fit,
        _horizon(),
        outcome_col="y",
        reduce="sum",
        decision_names=["x"],
        history=data.tail(5),
    )
    total, _ = score_fn(pd.DataFrame({"x": PATH_X}))
    want = sum(_oracle(formula_fit, float(data["y"].iloc[-1]), PATH_X))
    assert total == pytest.approx(want, abs=1e-6)


def test_recipe_route_drops_lag_columns_from_new_data(formula_fit, recipe_fit, data):
    new_data = _horizon().assign(y_lag_1=-99.0)
    score_fn = make_roll_forward_score_fn(
        recipe_fit, new_data, outcome_col="y", decision_names=["x"], history=data.tail(5)
    )
    total, _ = score_fn(pd.DataFrame({"x": PATH_X}))
    want = sum(_oracle(formula_fit, float(data["y"].iloc[-1]), PATH_X))
    assert total == pytest.approx(want, abs=1e-6)


def test_recipe_route_without_history_raises_naming_history(recipe_fit):
    with pytest.raises(ValueError, match=r"history=") as info:
        make_roll_forward_score_fn(recipe_fit, _horizon(), outcome_col="y", decision_names=["x"])
    assert "1" in str(info.value)


def test_recipe_route_short_history_raises(recipe_fit, data):
    with pytest.raises(ValueError, match="at least 1"):
        make_roll_forward_score_fn(
            recipe_fit, _horizon(), outcome_col="y", decision_names=["x"], history=data.iloc[:0]
        )


def test_recipe_route_history_missing_outcome_raises(recipe_fit, data):
    with pytest.raises(ValueError, match=r"history is missing columns \['y'\]"):
        make_roll_forward_score_fn(
            recipe_fit,
            _horizon(),
            outcome_col="y",
            decision_names=["x"],
            history=data.tail(5).drop(columns="y"),
        )


def test_recipe_route_history_missing_predictor_raises(recipe_fit, data):
    with pytest.raises(ValueError, match=r"history is missing columns \['x'\]"):
        make_roll_forward_score_fn(
            recipe_fit,
            _horizon(),
            outcome_col="y",
            decision_names=["x"],
            history=data.tail(5).drop(columns="x"),
        )


def test_history_on_a_fit_without_recipe_lag_is_refused(formula_fit, data):
    with pytest.raises(ValueError, match="history="):
        make_roll_forward_score_fn(
            formula_fit, _horizon(), outcome_col="y", decision_names=["x"], history=data.tail(5)
        )


def test_optimize_path_recipe_route_reports_oracle_value(formula_fit, recipe_fit, data):
    res = optimize_path(
        recipe_fit,
        _horizon(),
        decision_vars={"x": (-1.0, 1.0)},
        objective="maximize",
        reduce="sum",
        roll_forward=True,
        history=data.tail(5),
        seed=0,
        max_evals=60,
    )
    path_x = list(pd.DataFrame(res.best_path)["x"])
    want = sum(_oracle(formula_fit, float(data["y"].iloc[-1]), path_x))
    assert float(res.predicted) == pytest.approx(want, abs=1e-6)


def test_optimize_path_recipe_route_without_history_raises(recipe_fit):
    with pytest.raises(ValueError, match="history="):
        optimize_path(
            recipe_fit,
            _horizon(),
            decision_vars={"x": (-1.0, 1.0)},
            roll_forward=True,
            seed=0,
            max_evals=20,
        )


def test_history_without_roll_forward_is_refused(recipe_fit, data):
    with pytest.raises(ValueError, match="roll_forward"):
        optimize_path(
            recipe_fit,
            _horizon(),
            decision_vars={"x": (-1.0, 1.0)},
            history=data.tail(5),
            seed=0,
            max_evals=20,
        )


def test_roll_forward_false_is_unchanged(recipe_fit):
    """No roll_forward: the recipe fit is scored by the plain predict scorer on the frame."""
    new_data = pd.DataFrame({"x": [0.0] * H, "y": [1.0] * H})
    kwargs = dict(decision_vars={"x": (-1.0, 1.0)}, seed=0, max_evals=40)
    default = optimize_path(recipe_fit, new_data, **kwargs)
    explicit = optimize_path(recipe_fit, new_data, roll_forward=False, history=None, **kwargs)
    assert float(default.predicted) == pytest.approx(float(explicit.predicted))
    assert list(default.best_path["x"]) == pytest.approx(list(explicit.best_path["x"]))
    # Hand score: the plain scorer predicts the whole frame once, which the recipe lags in-frame.
    frame = new_data.assign(x=default.best_path["x"].to_numpy())
    want = float(recipe_fit.predict(frame)[".pred"].sum())
    assert float(default.predicted) == pytest.approx(want, abs=1e-8)


def test_roll_forward_does_not_refit_real_fit(recipe_fit, data, monkeypatch):
    calls = []
    for name in ("fit", "refit", "update", "last_fit"):
        if hasattr(type(recipe_fit), name):
            monkeypatch.setattr(
                type(recipe_fit), name, lambda *a, _n=name, **k: calls.append(_n), raising=True
            )
    score_fn = make_roll_forward_score_fn(
        recipe_fit, _horizon(), outcome_col="y", decision_names=["x"], history=data.tail(5)
    )
    score_fn(pd.DataFrame({"x": PATH_X}))
    assert calls == []


def test_recipe_route_unknown_decision_variable_raises(recipe_fit, data):
    """A lever the recipe was not prepared on would be dropped at bake: a flat objective."""
    with pytest.raises(ValueError, match=r"decision variables \['price'\]"):
        make_roll_forward_score_fn(
            recipe_fit,
            _horizon(),
            outcome_col="y",
            decision_names=["x", "price"],
            history=data.tail(5),
        )
