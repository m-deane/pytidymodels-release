"""OptimizeResult.tidy() / glance() and the baseline_inputs field."""

import math

import numpy as np
import pandas as pd
import pytest

from py_optimize import OptimizeResult, optimize_inputs, optimize_path
from py_parsnip import linear_reg
from py_workflows import workflow

GLANCE_COLS = [
    "method",
    "predicted",
    "baseline_predicted",
    "improvement",
    "n_evals",
    "converged",
    "solver_success",
    "n_warnings",
]
DICT_KEYS = {
    "best_inputs",
    "predicted",
    "baseline_predicted",
    "improvement",
    "history",
    "n_evals",
    "converged",
    "solver_success",
    "method",
    "warnings",
    "sign_check",
    "by_group",
}
SLOPES = {"A": 2.0, "B": 1.0}


@pytest.fixture(scope="module")
def linear_fit():
    """y = 2*x + z with z non-collinear; maximising over x in [0, 10] gives x = 10."""
    x = np.linspace(0.0, 10.0, 40)
    z = np.sin(np.arange(40.0))
    d = pd.DataFrame({"y": 2.0 * x + z, "x": x, "z": z})
    return workflow().add_formula("y ~ x + z").add_model(linear_reg()).fit(d)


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


def test_scalar_tidy_and_glance(linear_fit):
    r = optimize_inputs(
        linear_fit, baseline={"x": 1.0, "z": 0.5}, decision_vars={"x": (0.0, 10.0)}, seed=1
    )
    t = r.tidy()
    assert list(t.columns) == ["variable", "baseline", "recommended"]
    assert len(t) == 1 and t.variable.iloc[0] == "x"
    assert t.baseline.iloc[0] == pytest.approx(1.0)
    assert t.recommended.iloc[0] == pytest.approx(10.0)
    assert r.baseline_inputs == {"x": 1.0}

    g = r.glance()
    assert list(g.columns) == GLANCE_COLS and len(g) == 1
    row = g.iloc[0]
    assert row["method"] == r.method and row["predicted"] == pytest.approx(r.predicted)
    assert row["improvement"] == pytest.approx(r.improvement)
    assert int(row["n_evals"]) == r.n_evals and bool(row["converged"]) == r.converged
    assert int(row["n_warnings"]) == len(r.warnings)
    assert set(r.to_dict()) == DICT_KEYS


def test_path_tidy(linear_fit):
    nd = pd.DataFrame({"x": [1.0, 2.0, 3.0], "z": [0.1, 0.2, 0.3]})
    p = optimize_path(linear_fit, nd, decision_vars={"x": (0.0, 10.0)}, seed=1)
    t = p.tidy()
    assert list(t.variable) == list(p.best_inputs) == ["x[t=0]", "x[t=1]", "x[t=2]"]
    assert t.baseline.tolist() == pytest.approx([1.0, 2.0, 3.0])
    assert t.recommended.tolist() == pytest.approx([10.0, 10.0, 10.0])
    assert list(p.baseline_inputs) == list(p.best_inputs)


def test_stacked_nested_tidy_has_group_column(nested_fit):
    s = optimize_inputs(
        nested_fit, baseline={"spend": 0.0}, decision_vars={"spend": (0.0, 10.0)}, seed=1
    )
    t = s.tidy()
    assert list(t.columns) == ["group", "variable", "baseline", "recommended"]
    assert sorted(t.group) == sorted(SLOPES) and len(t) == 2
    assert t.baseline.tolist() == pytest.approx([0.0, 0.0])
    assert t.recommended.tolist() == pytest.approx([10.0, 10.0])
    assert set(s.baseline_inputs) == set(SLOPES)
    g = s.glance()
    assert len(g) == 1 and math.isnan(float(g["predicted"].iloc[0]))
    assert math.isnan(float(g["improvement"].iloc[0]))


def test_hand_built_result_has_nan_baseline():
    h = OptimizeResult(
        best_inputs={"x": 2.0},
        predicted=1.0,
        baseline_predicted=0.0,
        improvement=1.0,
        history=pd.DataFrame(),
        n_evals=1,
        converged=True,
        method="manual",
        warnings=[],
        sign_check=pd.DataFrame(),
    )
    t = h.tidy()
    assert h.baseline_inputs is None and len(t) == 1 and pd.isna(t.baseline.iloc[0])
    assert h.glance()["n_warnings"].iloc[0] == 0


def test_hand_built_per_group_result_tidy():
    h = OptimizeResult(
        best_inputs={"A": {"x": 2.0}, "B": {"x": 3.0}},
        predicted=float("nan"),
        baseline_predicted=float("nan"),
        improvement=float("nan"),
        history=pd.DataFrame(),
        n_evals=1,
        converged=True,
        method="manual",
        warnings=[],
        sign_check=pd.DataFrame(),
        baseline_inputs={"A": {"x": 1.0}},
    )
    t = h.tidy()
    assert list(t.columns) == ["group", "variable", "baseline", "recommended"]
    assert t.baseline.iloc[0] == 1.0 and pd.isna(t.baseline.iloc[1])
