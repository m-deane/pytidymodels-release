"""SciPy local solvers. AC-8.

``slsqp`` matches differential evolution on a smooth GAM and uses at most a
quarter of the evaluations. A piecewise-constant fit is refused. ``trust_constr``
is the same scalar path without a call-count claim. Both honour linear
constraints and ``max_evals``.
"""

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from py_parsnip import boost_tree, gen_additive_mod, linear_reg
from py_workflows import workflow

from py_optimize import optimize_inputs, optimize_path


def _surface(n=80):
    rng = np.random.default_rng(0)
    x = np.linspace(-2.0, 2.0, n)
    z = rng.uniform(-2.0, 2.0, n)
    y = 10.0 - (x - 0.4) ** 2 - (z + 0.3) ** 2
    return pd.DataFrame({"x": x, "z": z, "y": y})


def _gam():
    pytest.importorskip("pygam")
    data = _surface()
    fit = (
        workflow()
        .add_formula("y ~ x + z")
        .add_model(gen_additive_mod(adjust_deg_free=10, engine="pygam"))
        .fit(data)
    )
    return fit


def _call(fit, method, max_evals=80, constraints=None):
    return optimize_inputs(
        fit,
        {"x": 0.0, "z": 0.0, "y": 0.0},
        {"x": (-2.0, 2.0), "z": (-2.0, 2.0)},
        objective="maximize",
        constraints=constraints,
        method=method,
        seed=1,
        max_evals=max_evals,
    )


def test_import_py_optimize_does_not_load_optional_solvers():
    code = (
        "import sys, py_optimize\n"
        "bad = [name for name in ('optuna', 'cma', 'skopt', 'pyomo', 'omlt') "
        "if name in sys.modules]\n"
        "raise SystemExit(len(bad))\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False)
    assert proc.returncode == 0


def test_slsqp_matches_de_on_a_smooth_gam_in_fewer_evals():
    fit = _gam()
    model_id = id(fit.fit.fit_data["model"])
    slsqp = _call(fit, "slsqp", max_evals=80)
    de = _call(fit, "differential_evolution", max_evals=80)
    assert abs(float(slsqp.predicted) - float(de.predicted)) <= 1e-3
    assert int(slsqp.n_evals) <= max(1, int(de.n_evals) // 4)
    assert slsqp.n_evals == len(slsqp.history)
    assert id(fit.fit.fit_data["model"]) == model_id


def test_slsqp_refuses_a_piecewise_constant_fit():
    pytest.importorskip("xgboost")
    data = _surface()
    fit = (
        workflow()
        .add_formula("y ~ x + z")
        .add_model(boost_tree(trees=20, tree_depth=2, learn_rate=0.2, seed=1, engine="xgboost"))
        .fit(data)
    )
    with pytest.raises(ValueError, match="piecewise"):
        _call(fit, "slsqp")


def test_slsqp_and_trust_constr_honour_a_linear_cap_and_the_call_budget():
    x = np.linspace(-2.0, 2.0, 50)
    z = np.linspace(-2.0, 2.0, 50)
    data = pd.DataFrame({"x": x, "z": z, "y": 10.0 - (x - 0.4) ** 2 - (z + 0.3) ** 2})
    fit = workflow().add_formula("y ~ x + z + I(x**2) + I(z**2)").add_model(linear_reg()).fit(data)
    cap = {"coef": {"x": 1.0, "z": 1.0}, "ub": -0.5}
    for method in ("slsqp", "trust_constr"):
        result = _call(fit, method, max_evals=40, constraints=cap)
        assert result.method == method
        assert result.best_inputs["x"] + result.best_inputs["z"] <= -0.5 + 1e-5
        assert result.n_evals <= 40
        assert result.n_evals == len(result.history)
        row = pd.DataFrame([{**result.best_inputs, "y": 0.0}])
        fresh = float(fit.predict(row)[".pred"].iloc[0])
        assert fresh == pytest.approx(result.predicted, abs=1e-6)


def test_local_solvers_are_scalar_optimize_inputs_only():
    fit = (
        workflow()
        .add_formula("y ~ x")
        .add_model(linear_reg())
        .fit(pd.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]}))
    )
    horizon = pd.DataFrame({"x": [0.2, 0.4]})
    for method in ("slsqp", "trust_constr"):
        with pytest.raises(ValueError, match="scalar"):
            optimize_path(fit, horizon, {"x": (0.0, 1.0)}, method=method, seed=1, max_evals=10)
