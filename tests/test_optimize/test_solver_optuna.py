"""Optional Optuna TPE engine. AC-13.

Importing ``py_optimize`` does not import ``optuna``. The registry reports the
engine when the ``[optimize]`` extra is installed. A missing extra raises
``ImportError`` naming ``[optimize]``.
"""

import builtins
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_workflows import workflow

from py_optimize import optimize_inputs
from py_optimize.engines import list_engines


def _quadratic():
    x = np.linspace(-2.0, 2.0, 40)
    z = np.linspace(-2.0, 2.0, 40)
    data = pd.DataFrame({"x": x, "z": z, "y": 10.0 - (x - 0.4) ** 2 - (z + 0.3) ** 2})
    return workflow().add_formula("y ~ x + z + I(x**2) + I(z**2)").add_model(linear_reg()).fit(data)


def test_import_does_not_load_optuna_and_the_registry_names_it():
    code = (
        "import sys\n"
        "import py_optimize\n"
        "import py_optimize.engines as engines\n"
        "if 'optuna' in sys.modules:\n"
        "    raise SystemExit('imported')\n"
        "frame = engines.list_engines()\n"
        "rows = frame.loc[frame['engine'].astype(str) == 'optuna']\n"
        "if rows.empty or not bool(rows['available'].iloc[0]):\n"
        "    raise SystemExit('unavailable')\n"
        "if str(rows['extra'].iloc[0]) != 'optimize':\n"
        "    raise SystemExit('extra')\n"
        "if 'optuna' in sys.modules:\n"
        "    raise SystemExit('loaded by list_engines')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    frame = list_engines()
    rows = frame.loc[frame["engine"].astype(str) == "optuna"]
    assert not rows.empty
    assert bool(rows["available"].iloc[0])
    assert str(rows["extra"].iloc[0]) == "optimize"


def test_missing_optuna_names_the_optimize_extra(monkeypatch):
    real_import = builtins.__import__

    def _guarded(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "optuna" or str(name).startswith("optuna."):
            raise ImportError("blocked for test")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr("builtins.__import__", _guarded)
    fit = _quadratic()
    with pytest.raises(ImportError, match=r"\[optimize\]"):
        optimize_inputs(
            fit,
            {"x": 0.0, "z": 0.0},
            {"x": (-2.0, 2.0), "z": (-2.0, 2.0)},
            method="optuna",
            seed=1,
            max_evals=8,
        )


def test_optuna_respects_a_cap_and_the_call_budget():
    pytest.importorskip("optuna")
    fit = _quadratic()
    model_id = id(fit.fit.fit_data["model"])
    result = optimize_inputs(
        fit,
        {"x": 0.0, "z": 0.0},
        {"x": (-2.0, 2.0), "z": (-2.0, 2.0)},
        objective="maximize",
        constraints={"coef": {"x": 1.0}, "ub": 0.0},
        method="optuna",
        seed=1,
        max_evals=25,
    )
    assert result.method == "optuna"
    assert result.best_inputs["x"] <= 1e-6
    assert result.n_evals <= 25
    assert result.n_evals == len(result.history)
    row = pd.DataFrame([{**result.best_inputs, "y": 0.0}])
    fresh = float(fit.predict(row)[".pred"].iloc[0])
    assert fresh == pytest.approx(result.predicted, abs=1e-6)
    assert id(fit.fit.fit_data["model"]) == model_id
