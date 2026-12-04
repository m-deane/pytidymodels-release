"""``optimize_desirability`` composition: nested ``group=``, time-series scorers, ``scale``."""

import warnings

import numpy as np
import pandas as pd
import pytest
from test_optimize.composition_fixtures import (
    H,
    arima_fit,
    arima_horizon,
    chain_oracle,
    lag_formula_fit,
    lag_recipe_fit,
    line_fit,
    nested_quadratic,
    ramp_max,
)

from py_optimize import optimize_desirability


@pytest.fixture(scope="module")
def nested_pair():
    return nested_quadratic(1.0, 3.0, column="y1"), nested_quadratic(2.0, 4.0, column="y2")


SPECS = {name: {"goal": "maximize", "low": -25.0, "high": 0.0} for name in ("y1", "y2")}
VARS = {"x": (-1.0, 5.0)}


def _grid_best(pair, group):
    grid = np.linspace(-1.0, 5.0, 601)
    frame = pd.DataFrame({"x": grid})
    p1 = pair[0].group_fits[group].predict(frame)[".pred"].to_numpy(dtype=float)
    p2 = pair[1].group_fits[group].predict(frame)[".pred"].to_numpy(dtype=float)
    comp = np.sqrt([ramp_max(a, -25, 0) * ramp_max(b, -25, 0) for a, b in zip(p1, p2)])
    return float(comp.max()), float(grid[comp.argmax()])


@pytest.mark.parametrize("group", ["A", "B"])
def test_nested_group_row_path_matches_grid_oracle(nested_pair, group):
    fits = {"y1": nested_pair[0], "y2": nested_pair[1]}
    best, at = _grid_best(nested_pair, group)
    r = optimize_desirability(
        fits, SPECS, baseline={"x": 0.0}, decision_vars=VARS, group=group, seed=1
    )
    assert r.predicted >= best - 1e-3
    assert r.best_inputs["x"] == pytest.approx(at, abs=0.05)
    one = pd.DataFrame({"x": [r.best_inputs["x"]]})
    for name, fit in fits.items():
        want = float(fit.group_fits[group].predict(one)[".pred"].iloc[0])
        assert r.responses[name] == pytest.approx(want, abs=1e-8)


@pytest.mark.parametrize("group", ["A", "B"])
def test_nested_group_horizon_path_matches_grid_oracle(nested_pair, group):
    fits = {"y1": nested_pair[0], "y2": nested_pair[1]}
    best, _ = _grid_best(nested_pair, group)
    r = optimize_desirability(
        fits, SPECS, decision_vars=VARS, new_data=pd.DataFrame({"x": [0.0] * H}), group=group,
        seed=1, max_evals=80,
    )  # fmt: skip
    assert r.predicted >= best - 1e-2
    assert list(r.path_table().columns)[-2:] == [".pred_y1", ".pred_y2"]


def test_string_group_key_is_resolved(nested_pair):
    fits = {"y1": nested_pair[0], "y2": nested_pair[1]}
    r = optimize_desirability(
        fits, SPECS, baseline={"x": 0.0}, decision_vars=VARS, group="A", seed=1
    )
    assert r.predicted > 0.9


def test_group_column_in_baseline_is_dropped_for_nested_fit(nested_pair):
    fits = {"y1": nested_pair[0], "y2": nested_pair[1]}
    r = optimize_desirability(
        fits, SPECS, baseline={"x": 0.0, "store": "A"}, decision_vars=VARS, group="A", seed=1
    )
    assert r.predicted > 0.9


def test_pooled_response_beside_nested_one_is_unchanged(nested_pair):
    pooled = line_fit("c", 1.0, intercept=-1.0, n=30)
    r = optimize_desirability(
        {"y1": nested_pair[0], "c": pooled},
        {"y1": SPECS["y1"], "c": {"goal": "minimize", "low": -2.0, "high": 10.0}},
        baseline={"x": 1.0}, decision_vars={"x": (0.0, 5.0)}, group="A", seed=1,
    )  # fmt: skip
    bx = pd.DataFrame({"x": [r.best_inputs["x"]]})
    assert r.responses["c"] == pytest.approx(float(pooled.predict(bx)[".pred"].iloc[0]), abs=1e-8)


def _refused(match, **kwargs):
    with pytest.raises(ValueError, match=match):
        optimize_desirability(**kwargs)


def test_nested_without_group_names_group_and_matrix(nested_pair):
    base = dict(
        fits={"y1": nested_pair[0], "y2": nested_pair[1]},
        desirabilities=SPECS,
        baseline={"x": 0.0},
        decision_vars=VARS,
        seed=1,
    )
    _refused("does not accept a nested fit", **base)
    _refused("Pass group= to select one fitted group", **base)
    _refused("Composition", **base)
    horizon = {k: v for k, v in base.items() if k != "baseline"}
    _refused("does not accept a nested fit", new_data=pd.DataFrame({"x": [0.0, 1.0]}), **horizon)


def test_unfitted_group_names_response_and_available_groups(nested_pair):
    _refused(
        r"was not fitted. Available groups: \['A', 'B'\]",
        fits={"y1": nested_pair[0]}, desirabilities={"y1": SPECS["y1"]},
        baseline={"x": 0.0}, decision_vars=VARS, group="Z", seed=1,
    )  # fmt: skip


@pytest.mark.parametrize("horizon", [False, True])
def test_group_without_any_nested_fit_refuses_on_both_paths(horizon):
    kwargs = dict(
        fits={"c": line_fit("c", 1.0)},
        desirabilities={"c": {"goal": "minimize", "low": 0.0, "high": 10.0}},
        decision_vars={"x": (0.0, 10.0)},
        group="A",
        seed=1,
    )
    if horizon:
        kwargs["new_data"] = pd.DataFrame({"x": [1.0, 2.0]})
    else:
        kwargs["baseline"] = {"x": 1.0}
    _refused("has no per-group models", **kwargs)


def test_forecast_and_predict_scorers_mix_per_response():
    ts = arima_fit()
    cost = line_fit("cost", 1.0, n=30)
    specs = {
        "margin": {"goal": "maximize", "low": 0.0, "high": 20.0},
        "cost": {"goal": "minimize", "low": 0.0, "high": 10.0},
    }
    nd = arima_horizon()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = optimize_desirability(
            {"margin": ts, "cost": cost}, specs, decision_vars={"x": (0.0, 10.0)}, new_data=nd,
            scorer={"margin": "forecast", "cost": "predict"}, reduce="mean", seed=1, max_evals=60,
        )  # fmt: skip
        margin = float(ts.forecast(horizon=H, new_data=r.best_path)[".pred"].mean())
    c = float(cost.predict(r.best_path[["x"]])[".pred"].mean())
    assert r.responses["margin"] == pytest.approx(margin, abs=1e-8)
    assert r.responses["cost"] == pytest.approx(c, abs=1e-8)
    want = np.sqrt(ramp_max(margin, 0, 20) * (1.0 - ramp_max(c, 0, 10)))
    assert r.predicted == pytest.approx(want, abs=1e-8)
    assert list(r.path_table().columns) == [".step", "date", "x", ".pred_margin", ".pred_cost"]


def test_single_string_scorer_applies_to_every_response():
    ts = arima_fit()
    nd = arima_horizon()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = optimize_desirability(
            {"margin": ts}, {"margin": {"goal": "maximize", "low": 0.0, "high": 20.0}},
            decision_vars={"x": (0.0, 10.0)}, new_data=nd, scorer="forecast", reduce="sum",
            seed=1, max_evals=40,
        )  # fmt: skip
        want = float(ts.forecast(horizon=H, new_data=r.best_path)[".pred"].sum())
    assert r.responses["margin"] == pytest.approx(want, abs=1e-8)


def test_roll_forward_with_history_matches_hand_chain():
    formula_fit, data = lag_formula_fit()
    recipe_fit = lag_recipe_fit(data)
    cost = line_fit("c", 1.0, n=30)
    specs = {
        "y": {"goal": "maximize", "low": -5.0, "high": 10.0},
        "c": {"goal": "minimize", "low": -1.0, "high": 11.0},
    }
    nd = pd.DataFrame({"x": [0.0] * H, "y": [np.nan] * H})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = optimize_desirability(
            {"y": recipe_fit, "c": cost}, specs, decision_vars={"x": (-1.0, 1.0)}, new_data=nd,
            roll_forward={"y": True}, history={"y": data.tail(5)}, reduce="mean", seed=1,
            max_evals=60,
        )  # fmt: skip
    path_x = r.best_path["x"].tolist()
    steps = chain_oracle(formula_fit, float(data["y"].iloc[-1]), path_x)
    assert r.responses["y"] == pytest.approx(float(np.mean(steps)), abs=1e-6)
    assert np.allclose(r.path_table()[".pred_y"].to_numpy(dtype=float), steps, atol=1e-6)


def test_history_frame_applies_to_rolled_responses_only():
    formula_fit, data = lag_formula_fit()
    recipe_fit = lag_recipe_fit(data)
    nd = pd.DataFrame({"x": [0.0] * H, "y": [np.nan] * H})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = optimize_desirability(
            {"y": recipe_fit}, {"y": {"goal": "maximize", "low": -5.0, "high": 10.0}},
            decision_vars={"x": (-1.0, 1.0)}, new_data=nd, roll_forward=True,
            history=data.tail(5), reduce="mean", seed=1, max_evals=40,
        )  # fmt: skip
    steps = chain_oracle(formula_fit, float(data["y"].iloc[-1]), r.best_path["x"].tolist())
    assert r.responses["y"] == pytest.approx(float(np.mean(steps)), abs=1e-6)


def _ts_kwargs(**extra):
    ts = arima_fit()
    kwargs = dict(
        fits={"margin": ts},
        desirabilities={"margin": {"goal": "maximize", "low": 0.0, "high": 20.0}},
        decision_vars={"x": (0.0, 10.0)},
        seed=1,
    )
    kwargs.update(extra)
    return kwargs


def test_forecast_without_new_data_names_new_data_before_raw_path_refusal():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = _ts_kwargs(baseline={"x": 1.0, "date": arima_horizon()["date"][0]})
        _refused("new_data", scorer="forecast", **base)
        _refused("new_data", roll_forward=True, **base)
        _refused("new_data", scorer={"margin": "forecast"}, **base)


def test_default_predict_scorer_on_raw_path_fit_refuses_on_both_paths():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _refused("raw-path time-series", new_data=arima_horizon(), **_ts_kwargs())
        _refused("raw-path time-series", baseline={"x": 1.0}, **_ts_kwargs())


def test_unknown_response_and_scorer_names_refuse():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nd = arima_horizon()
        _refused(
            "bogus", new_data=nd, scorer={"margin": "forecast", "bogus": "predict"}, **_ts_kwargs()
        )
        _refused("bogus", new_data=nd, roll_forward={"bogus": True}, **_ts_kwargs())
        _refused("bogus", new_data=nd, scorer="forecast", history={"bogus": nd}, **_ts_kwargs())
        _refused(
            "scorer must be 'predict' or 'forecast'", new_data=nd, scorer="banana", **_ts_kwargs()
        )


def test_history_without_roll_forward_refuses():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nd = arima_horizon()
        _refused(
            "only used with roll_forward",
            new_data=nd,
            scorer="forecast",
            history=nd,
            **_ts_kwargs(),
        )
        _refused(
            "only used with roll_forward", new_data=nd, scorer="forecast",
            history={"margin": nd}, **_ts_kwargs(),
        )  # fmt: skip


def test_roll_forward_on_single_row_path_names_new_data():
    formula_fit, _ = lag_formula_fit()
    _refused(
        "new_data",
        fits={"y": formula_fit}, desirabilities={"y": {"goal": "maximize", "low": -5.0, "high": 10.0}},
        baseline={"x": 0.0, "y_lag_1": 0.0}, decision_vars={"x": (-1.0, 1.0)},
        roll_forward=True, seed=1,
    )  # fmt: skip


def test_rolled_outcome_lag_cannot_be_a_decision_variable():
    formula_fit, data = lag_formula_fit()
    nd = pd.DataFrame({"x": [0.0] * H, "y_lag_1": [float(data["y"].iloc[-1])] * H})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _refused(
            "cannot be decision variables",
            fits={"y": formula_fit},
            desirabilities={"y": {"goal": "maximize", "low": -5.0, "high": 10.0}},
            decision_vars={"y_lag_1": (-1.0, 1.0)}, new_data=nd, roll_forward=True, seed=1,
        )  # fmt: skip


# --- scale alias and unknown keys -------------------------------------------------------


def _scale_run(spec):
    fit = line_fit("y", 1.0)
    return optimize_desirability(
        {"y": fit}, {"y": spec}, baseline={"x": 2.0}, decision_vars={"x": (0.0, 10.0)},
        seed=1, max_evals=30,
    )  # fmt: skip


def test_scale_is_scored_as_exponent():
    r = _scale_run({"goal": "maximize", "low": 0.0, "high": 10.0, "scale": 3.0})
    inside = r.history[(r.history["pred_y"] > 1e-6) & (r.history["pred_y"] < 10.0 - 1e-6)]
    assert len(inside) >= 3
    for _, row in inside.iterrows():
        assert row["objective"] == pytest.approx(ramp_max(row["pred_y"], 0.0, 10.0, 3.0), abs=1e-9)
    same = _scale_run({"goal": "maximize", "low": 0.0, "high": 10.0, "scale": 3.0, "exponent": 3.0})
    assert same.baseline_predicted == pytest.approx(r.baseline_predicted, abs=1e-12)
    viaexp = _scale_run({"goal": "maximize", "low": 0.0, "high": 10.0, "exponent": 3.0})
    assert viaexp.baseline_predicted == pytest.approx(r.baseline_predicted, abs=1e-12)


def test_conflicting_scale_and_exponent_raise():
    with pytest.raises(ValueError, match="scale.*exponent|exponent.*scale"):
        _scale_run({"goal": "maximize", "low": 0.0, "high": 10.0, "scale": 2.0, "exponent": 3.0})


def test_unknown_spec_key_warns_once_naming_it():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _scale_run({"goal": "maximize", "low": 0.0, "high": 10.0, "exponant": 2.0})
    messages = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
    named = [m for m in messages if "exponant" in m]
    assert len(named) == 1


def test_known_keys_do_not_warn():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _scale_run({"goal": "maximize", "low": 0.0, "high": 10.0, "scale": 1.5})
    assert not [w for w in caught if "unrecognised" in str(w.message)]
