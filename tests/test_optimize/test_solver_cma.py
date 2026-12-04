"""Optional CMA-ES engine. AC-16.

Importing ``py_optimize`` does not import ``cma``. The registry reports the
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
    data = pd.DataFrame({"x": x, "y": 10.0 - (x - 0.4) ** 2})
    return workflow().add_formula("y ~ x + I(x**2)").add_model(linear_reg()).fit(data)


def test_import_does_not_load_cma_and_the_registry_names_it():
    pytest.importorskip("cma")  # optional [optimize] extra
    code = (
        "import sys\n"
        "import py_optimize\n"
        "import py_optimize.engines as engines\n"
        "if 'cma' in sys.modules:\n"
        "    raise SystemExit('imported')\n"
        "frame = engines.list_engines()\n"
        "rows = frame.loc[frame['engine'].astype(str) == 'cma']\n"
        "if rows.empty or not bool(rows['available'].iloc[0]):\n"
        "    raise SystemExit('unavailable')\n"
        "if str(rows['extra'].iloc[0]) != 'optimize':\n"
        "    raise SystemExit('extra')\n"
        "if 'cma' in sys.modules:\n"
        "    raise SystemExit('loaded by list_engines')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    frame = list_engines()
    rows = frame.loc[frame["engine"].astype(str) == "cma"]
    assert not rows.empty
    assert bool(rows["available"].iloc[0])
    assert str(rows["extra"].iloc[0]) == "optimize"


def test_missing_cma_names_the_optimize_extra(monkeypatch):
    real_import = builtins.__import__

    def _guarded(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "cma" or str(name).startswith("cma."):
            raise ImportError("blocked for test")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr("builtins.__import__", _guarded)
    fit = _quadratic()
    with pytest.raises(ImportError, match=r"\[optimize\]"):
        optimize_inputs(
            fit,
            {"x": 0.0},
            {"x": (-2.0, 2.0)},
            method="cma",
            seed=1,
            max_evals=8,
        )


def test_cma_moves_toward_the_quadratic_peak_within_budget():
    pytest.importorskip("cma")
    fit = _quadratic()
    model_id = id(fit.fit.fit_data["model"])
    result = optimize_inputs(
        fit,
        {"x": -1.5},
        {"x": (-2.0, 2.0)},
        objective="maximize",
        method="cma",
        seed=1,
        max_evals=40,
    )
    assert result.method == "cma"
    assert result.best_inputs["x"] == pytest.approx(0.4, abs=0.15)
    assert result.n_evals <= 40
    assert result.n_evals == len(result.history)
    row = pd.DataFrame([{"x": result.best_inputs["x"], "y": 0.0}])
    fresh = float(fit.predict(row)[".pred"].iloc[0])
    assert fresh == pytest.approx(result.predicted, abs=1e-6)
    assert id(fit.fit.fit_data["model"]) == model_id
