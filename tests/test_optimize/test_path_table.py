"""``OptimizeResult.path_table()`` for every scorer and for desirability horizons."""

import numpy as np
import pandas as pd
import pytest
from test_optimize.composition_fixtures import (
    H,
    arima_fit,
    arima_horizon,
    chain_oracle,
    lag_formula_fit,
    line_fit,
    linear_fit,
    linear_horizon,
    nested_quadratic,
)

from py_optimize import optimize_desirability, optimize_inputs, optimize_path
from py_optimize.predict import score_horizon


def test_predict_scorer_table_matches_fit_predict_and_reduced_value():
    fit = linear_fit()
    nd = linear_horizon()
    r = optimize_path(fit, nd, {"x": (0.0, 10.0)}, reduce="sum", seed=1)
    table = r.path_table()
    assert list(table.columns) == [".step", "date", "x", ".pred"]
    assert table[".step"].tolist() == list(range(H))
    assert (table["date"].to_numpy() == nd["date"].to_numpy()).all()
    oracle = fit.predict(r.best_path.drop(columns=["date"]))[".pred"].to_numpy(dtype=float)
    assert np.allclose(table[".pred"].to_numpy(dtype=float), oracle, atol=1e-8)
    assert score_horizon(table, "sum") == pytest.approx(r.predicted, abs=1e-8)


@pytest.mark.parametrize("reduce", ["sum", "mean", "last"])
def test_reduce_modes_equal_predicted(reduce):
    fit = linear_fit()
    r = optimize_path(
        fit, linear_horizon(with_date=False), {"x": (0.0, 10.0)}, reduce=reduce, seed=1
    )
    table = r.path_table()
    assert list(table.columns) == [".step", "x", ".pred"]
    assert score_horizon(table, reduce) == pytest.approx(r.predicted, abs=1e-8)


def test_wide_shapes_and_to_dict_keys_unchanged():
    r = optimize_path(linear_fit(), linear_horizon(), {"x": (0.0, 10.0)}, seed=1)
    assert list(r.best_path.columns) == ["date", "x", "z"]
    assert [c for c in r.history.columns if c.startswith("x[")] == [f"x[t={k}]" for k in range(H)]
    assert "path_predictions" not in r.to_dict()
    assert set(r.to_dict()) == {
        "best_inputs", "predicted", "baseline_predicted", "improvement", "history", "n_evals",
        "converged", "solver_success", "method", "warnings", "sign_check", "by_group",
        "best_path",
    }  # fmt: skip


def test_two_decision_columns_keep_given_order():
    r = optimize_path(linear_fit(), linear_horizon(), {"z": (0.0, 5.0), "x": (0.0, 10.0)}, seed=1)
    assert list(r.path_table().columns) == [".step", "date", "z", "x", ".pred"]


def test_forecast_scorer_table_matches_stored_forecast():
    fit = arima_fit()
    r = optimize_path(
        fit, arima_horizon(), {"x": (0.0, 10.0)}, scorer="forecast", reduce="sum", seed=1,
        max_evals=60,
    )  # fmt: skip
    table = r.path_table()
    oracle = fit.forecast(horizon=H, new_data=r.best_path)[".pred"].to_numpy(dtype=float)
    assert np.allclose(table[".pred"].to_numpy(dtype=float), oracle, atol=1e-8)
    assert table[".pred"].sum() == pytest.approx(r.predicted, abs=1e-8)


def test_roll_forward_table_matches_hand_chain():
    fit, data = lag_formula_fit()
    last_y = float(data["y"].iloc[-1])
    nd = pd.DataFrame({"x": [0.0] * H, "y_lag_1": [last_y] * H})
    r = optimize_path(
        fit, nd, {"x": (-1.0, 1.0)}, roll_forward=True, reduce="sum", seed=1, max_evals=60
    )
    table = r.path_table()
    oracle = chain_oracle(fit, last_y, r.best_path["x"].tolist())
    assert np.allclose(table[".pred"].to_numpy(dtype=float), oracle, atol=1e-8)
    assert table[".pred"].sum() == pytest.approx(r.predicted, abs=1e-8)


def test_nested_group_path_has_table():
    fit = nested_quadratic()
    nd = pd.DataFrame({"x": [0.0] * 3})
    r = optimize_path(fit, nd, {"x": (-1.0, 5.0)}, group="A", reduce="mean", seed=1)
    table = r.path_table()
    sub = fit.group_fits["A"]
    assert np.allclose(
        table[".pred"].to_numpy(dtype=float),
        sub.predict(r.best_path)[".pred"].to_numpy(dtype=float),
    )


def test_desirability_horizon_has_one_column_per_response():
    fa, fb = line_fit("a", 2.0), line_fit("b", -1.0, intercept=10.0)
    fits = {"a": fa, "b": fb}
    specs = {
        "a": {"goal": "maximize", "low": 0.0, "high": 20.0},
        "b": {"goal": "maximize", "low": 0.0, "high": 10.0},
    }
    r = optimize_desirability(
        fits, specs, decision_vars={"x": (0.0, 10.0)}, new_data=pd.DataFrame({"x": [5.0] * H}),
        reduce="mean", seed=1, max_evals=60,
    )  # fmt: skip
    table = r.path_table()
    assert list(table.columns) == [".step", "x", ".pred_a", ".pred_b"]
    for name, one in fits.items():
        got = table[f".pred_{name}"].to_numpy(dtype=float)
        assert np.allclose(got, one.predict(r.best_path)[".pred"].to_numpy(dtype=float))
        assert got.mean() == pytest.approx(r.responses[name], abs=1e-8)


def test_single_row_results_refuse_path_table():
    fa = line_fit("a", 2.0)
    scalar = optimize_inputs(fa, {"x": 1.0}, {"x": (0.0, 10.0)}, objective="maximize")
    with pytest.raises(ValueError, match="best_path"):
        scalar.path_table()
    row = optimize_desirability(
        {"a": fa}, {"a": {"goal": "maximize", "low": 0.0, "high": 20.0}},
        baseline={"x": 1.0}, decision_vars={"x": (0.0, 10.0)}, seed=1,
    )  # fmt: skip
    with pytest.raises(ValueError, match="best_path"):
        row.path_table()
