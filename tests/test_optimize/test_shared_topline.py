"""A3-02: optimize_shared's top line follows the stacked-nested NaN rule."""

import math

import numpy as np
import pandas as pd
import pytest

from py_optimize import optimize_inputs, optimize_shared
from py_parsnip import linear_reg
from py_workflows import workflow

SLOPES = {"A": 2.0, "B": 1.0}


@pytest.fixture(scope="module")
def nested_fit():
    frames = []
    for store, slope in SLOPES.items():
        spend = np.linspace(0.0, 10.0, 40)
        frames.append(pd.DataFrame({"store": store, "y": slope * spend, "spend": spend}))
    return (
        workflow()
        .add_formula("y ~ spend")
        .add_model(linear_reg())
        .fit_nested(pd.concat(frames, ignore_index=True), group_col="store", min_group_size=30)
    )


def _shared(fit, **kw):
    return optimize_shared(
        fit,
        baseline={"spend": 0.0},
        decision_vars={"spend": (0.0, 10.0)},
        shared_constraints=[{"coef": {"spend": 1.0}, "ub": 10.0}],
        seed=1,
        **kw,
    )


def test_topline_is_nan_like_stacked_optimize_inputs(nested_fit):
    shared = _shared(nested_fit, objective="maximize")
    stacked = optimize_inputs(nested_fit, {"spend": 0.0}, {"spend": (0.0, 10.0)}, seed=1)
    for name in ("predicted", "baseline_predicted", "improvement"):
        assert math.isnan(getattr(stacked, name))
        assert math.isnan(getattr(shared, name))
    payload = shared.to_dict()
    assert payload["predicted"] is None
    assert payload["baseline_predicted"] is None
    assert payload["improvement"] is None


def test_by_group_values_match_independent_oracle(nested_fit):
    shared = _shared(nested_fit, objective="maximize")
    assert shared.best_inputs["A"]["spend"] == pytest.approx(10.0, abs=1e-6)
    for _, row in shared.by_group.iterrows():
        expected = SLOPES[row["group"]] * row["value"]
        assert row["predicted"] == pytest.approx(expected, abs=1e-6)
        assert row["baseline_predicted"] == pytest.approx(0.0, abs=1e-6)
        assert row["improvement"] == pytest.approx(expected, abs=1e-6)


def test_shared_scalar_objective_stays_in_history(nested_fit):
    shared = _shared(nested_fit, objective="maximize")
    best = shared.history.loc[shared.history["feasible"], "predicted"].max()
    oracle = np.mean([SLOPES[g] * shared.best_inputs[g]["spend"] for g in SLOPES])
    assert best == pytest.approx(oracle, abs=1e-6)


def test_warning_points_to_by_group(nested_fit):
    shared = _shared(nested_fit, objective="maximize")
    assert any("NaN" in w and "by_group" in w for w in shared.warnings)


def test_docstrings_state_the_nan_rule():
    import py_optimize.nested as nested

    doc = (nested.__doc__ or "") + (nested.optimize_shared.__doc__ or "")
    assert "the same stacking" not in doc
    assert "NaN" in doc and "history" in doc


def test_target_convergence_still_uses_the_shared_mean(nested_fit):
    result = _shared(nested_fit, objective="target", target=5.0, max_evals=50, n_starts=1)
    mean = np.mean([SLOPES[g] * result.best_inputs[g]["spend"] for g in SLOPES])
    assert mean == pytest.approx(5.0, abs=5e-6)
    assert result.converged is True
