"""Horizon scoring for ``optimize_desirability(..., new_data=)`` (W3-D, AC 41-43)."""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_workflows import workflow
from py_workflowsets.derringer import _derringer_desirability

from py_optimize import optimize_desirability
from py_optimize.predict import prediction_path, score_horizon


def _response(column, slope, n=21):
    x = np.linspace(0.0, 10.0, n)
    data = pd.DataFrame({"x": x, column: slope * x})
    return workflow().add_formula(f"{column} ~ x").add_model(linear_reg()).fit(data)


def _two_fits():
    return {"sales": _response("sales", 1.0), "cost": _response("cost", 1.0)}


def _two_specs():
    return {
        "sales": {"goal": "maximize", "low": 0.0, "high": 10.0},
        "cost": {"goal": "minimize", "low": 0.0, "high": 10.0},
    }


def _scalar_kwargs(fits):
    return dict(
        fits=fits,
        desirabilities=_two_specs(),
        baseline={"x": 2.0},
        decision_vars={"x": (0.0, 10.0)},
        seed=1,
        n_starts=6,
        max_evals=80,
    )


def _horizon_kwargs(fits):
    """Horizon runs take new_data in place of baseline."""
    kwargs = _scalar_kwargs(fits)
    del kwargs["baseline"]
    return kwargs


def _equal_weight_composite(predictions):
    """Geometric mean of the two Derringer ramps. A zero ramp makes it 0."""
    scores = []
    for name, spec in _two_specs().items():
        ramp = _derringer_desirability(
            pd.Series([float(predictions[name])]),
            spec["goal"],
            spec["low"],
            spec["high"],
            1.0,
            None,
        )
        scores.append(float(ramp.iloc[0]))
    if any(score <= 0.0 for score in scores):
        return 0.0
    return float(np.exp(np.mean(np.log(scores))))


def _horizon_means(fits, frame):
    reduced = {}
    for name, fit in fits.items():
        reduced[name] = score_horizon(prediction_path(fit.predict(frame)), reduce="mean")
    return reduced


def test_two_responses_over_horizon_composite_in_unit_interval():
    fits = _two_fits()
    new_data = pd.DataFrame({"x": [2.0, 4.0, 6.0]})
    result = optimize_desirability(**_horizon_kwargs(fits), new_data=new_data)
    assert result.best_path is not None
    assert len(result.best_path) == 3
    expected = _equal_weight_composite(_horizon_means(fits, result.best_path))
    assert result.predicted == pytest.approx(expected, abs=1e-8)
    assert 0.0 <= result.predicted <= 1.0


def test_omitting_new_data_matches_scalar_run():
    fits = _two_fits()
    kwargs = _scalar_kwargs(fits)
    omitted = optimize_desirability(**kwargs)
    # Today's scalar optimum: d_sales = x/10, d_cost = (10-x)/10, peak at x = 5.
    assert omitted.best_inputs["x"] == pytest.approx(5.0, abs=1e-2)
    assert omitted.predicted == pytest.approx(0.5, abs=1e-2)
    explicit = optimize_desirability(**kwargs, new_data=None)
    assert explicit.best_inputs["x"] == pytest.approx(omitted.best_inputs["x"], abs=1e-8)
    assert explicit.predicted == pytest.approx(omitted.predicted, abs=1e-8)
    assert explicit.best_path is None


def test_nested_fits_still_raise(nested_quadratic_fit):
    specs = {"y": {"goal": "maximize", "low": -25.0, "high": 0.0}}
    fits = {"y": nested_quadratic_fit}
    baseline = {"x": 0.0}
    decision_vars = {"x": (-1.0, 5.0)}
    message = "does not accept a nested fit"
    with pytest.raises(ValueError, match=message):
        optimize_desirability(
            fits,
            specs,
            baseline=baseline,
            decision_vars=decision_vars,
            seed=1,
        )
    with pytest.raises(ValueError, match=message):
        optimize_desirability(
            fits,
            specs,
            decision_vars=decision_vars,
            new_data=pd.DataFrame({"x": [0.0, 1.0, 2.0]}),
            seed=1,
        )


def test_baseline_with_new_data_raises():
    fits = _two_fits()
    new_data = pd.DataFrame({"x": [2.0, 4.0, 6.0]})
    with pytest.raises(ValueError, match="baseline cannot be combined with new_data"):
        optimize_desirability(**_scalar_kwargs(fits), new_data=new_data)
    kwargs = _scalar_kwargs(fits)
    kwargs["baseline"] = "garbage"
    with pytest.raises(ValueError, match="baseline cannot be combined"):
        optimize_desirability(**kwargs, new_data=new_data)


def test_row_path_requires_baseline():
    kwargs = _horizon_kwargs(_two_fits())
    with pytest.raises(ValueError, match="baseline is required"):
        optimize_desirability(**kwargs)


def test_decision_vars_required():
    kwargs = _scalar_kwargs(_two_fits())
    del kwargs["decision_vars"]
    with pytest.raises(ValueError, match="decision_vars is required"):
        optimize_desirability(**kwargs)
