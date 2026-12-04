"""The chosen decision, then how far it moves when a context column is shocked."""

import numpy as np
import pandas as pd
import pytest

from py_optimize.decision_stability import decision_stability
from py_parsnip import linear_reg
from py_workflows import workflow


def _fit():
    rng = np.random.default_rng(0)
    n = 40
    x = rng.normal(2.0, 1.0, n)
    z = rng.normal(2.0, 1.0, n)
    frame = pd.DataFrame({"x": x, "z": z, "y": x + z})
    fit = workflow().add_formula("y ~ x + z").add_model(linear_reg()).fit(frame)
    return fit, frame


def test_target_decision_moves_when_context_is_shocked():
    fit, frame = _fit()
    found = decision_stability(
        fit,
        {"x": 1.0, "z": 2.0},
        {"x": {"low": 0.0, "high": 10.0}},
        frame,
        sensitivity_method="oat",
        shock_grid=(-0.2, 0.0, 0.2),
        shock_type="proportional",
        objective="target",
        target=5.0,
        method="slsqp",
        max_evals=80,
        seed=1,
    )

    assert found.chosen.best_inputs["x"] == pytest.approx(3.0, abs=0.05)

    curve = found.at_choice.curves
    assert set(curve["feature"]) == {"x"}
    high = curve.loc[np.isclose(curve["feature_value"], 0.2), "effect"]
    assert float(high.iloc[0]) == pytest.approx(0.6, abs=0.05)

    up = found.shifts[(found.shifts["context"] == "z") & np.isclose(found.shifts["shock"], 0.2)]
    assert len(up) == 1
    assert up["variable"].iloc[0] == "x"
    assert float(up["delta"].iloc[0]) == pytest.approx(-0.4, abs=0.05)
    assert float(up["shocked"].iloc[0]) == pytest.approx(2.6, abs=0.05)
    assert list(found.to_frame().columns) == [
        "context",
        "shock",
        "variable",
        "chosen",
        "shocked",
        "delta",
    ]
    body = found.to_dict()
    assert body["sensitivity_method"] == "oat"
    assert body["best_inputs"]["x"] == pytest.approx(3.0, abs=0.05)


def test_unknown_sensitivity_method_names_the_argument():
    fit, frame = _fit()
    with pytest.raises(ValueError, match="sensitivity_method"):
        decision_stability(
            fit,
            {"x": 1.0, "z": 2.0},
            {"x": (0.0, 10.0)},
            frame,
            sensitivity_method="pfi",
            method="slsqp",
            max_evals=20,
        )


def test_nested_fit_without_group_names_group():
    class _Nested:
        group_fits = {"a": object()}

    frame = pd.DataFrame({"x": [1.0, 2.0], "z": [1.0, 1.0], "y": [2.0, 3.0]})
    with pytest.raises(ValueError, match="group"):
        decision_stability(
            _Nested(),
            {"x": 1.0, "z": 2.0},
            {"x": (0.0, 10.0)},
            frame,
            method="slsqp",
            max_evals=20,
        )


def test_no_context_column_still_scores_the_chosen_point():
    rng = np.random.default_rng(1)
    x = rng.normal(1.0, 0.5, 30)
    frame = pd.DataFrame({"x": x, "y": 2.0 * x})
    fit = workflow().add_formula("y ~ x").add_model(linear_reg()).fit(frame)
    found = decision_stability(
        fit,
        {"x": 1.0},
        {"x": {"low": 0.0, "high": 4.0}},
        frame,
        shock_grid=(-0.1, 0.0, 0.1),
        objective="maximize",
        method="linprog",
        max_evals=20,
        seed=1,
    )
    assert found.shifts.empty
    assert list(found.shifts.columns) == [
        "context",
        "shock",
        "variable",
        "chosen",
        "shocked",
        "delta",
    ]
    assert found.chosen.best_inputs["x"] == pytest.approx(4.0, abs=1e-6)
    assert len(found.at_choice.scores) == 1
