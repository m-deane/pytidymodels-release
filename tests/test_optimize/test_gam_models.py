"""GAM models through the existing optimise path. AC-12.

Pins ``adjust_deg_free`` and skips when pygam is not installed.
The stored fit is scored with predict() and is not refit.
"""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import gen_additive_mod
from py_workflows import workflow

from py_optimize import OptimizeResult, optimize_inputs


def test_gam_optimise_pins_adjust_deg_free():
    pytest.importorskip("pygam")
    rng = np.random.default_rng(0)
    x = rng.uniform(-2.0, 2.0, 60)
    z = rng.uniform(-2.0, 2.0, 60)
    y = 10.0 + 3.0 * x - x**2 + 0.5 * z
    data = pd.DataFrame({"y": y, "x": x, "z": z})
    spec = gen_additive_mod(adjust_deg_free=10)
    assert spec.args["adjust_deg_free"] == 10
    fit = workflow().add_formula("y ~ x + z").add_model(spec).fit(data)
    assert fit.fit.spec.args["adjust_deg_free"] == 10

    probe = pd.DataFrame([{"x": 0.0, "z": 0.0}])
    before = float(fit.predict(probe)[".pred"].iloc[0])
    model_id = id(fit.fit.fit_data["model"])
    result = optimize_inputs(
        fit,
        baseline={"x": 0.0, "z": 0.0},
        decision_vars={"x": (-2.0, 2.0)},
        objective="maximize",
        seed=1,
        n_starts=3,
        max_evals=60,
    )
    assert isinstance(result, OptimizeResult)
    assert result.method == "differential_evolution+polish"
    assert -2.0 - 1e-8 <= result.best_inputs["x"] <= 2.0 + 1e-8
    assert result.best_inputs["x"] == pytest.approx(1.5, abs=0.25)
    assert result.improvement >= -1e-8
    row = pd.DataFrame([{"x": result.best_inputs["x"], "z": 0.0}])
    fresh = float(fit.predict(row)[".pred"].iloc[0])
    assert fresh == pytest.approx(result.predicted, abs=1e-6)
    assert float(fit.predict(probe)[".pred"].iloc[0]) == before
    assert id(fit.fit.fit_data["model"]) == model_id
