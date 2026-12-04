from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from py_recipes import smearing_factor
from py_recipes.recipe import Recipe  # noqa: F401
from py_recipes.steps.smearing import StepInverseLog

DATA = "_md/__data/european_gas_demand_weather_data.csv"


def test_smearing_known_answer():
    assert np.isclose(smearing_factor([-0.1, 0.1]), np.cosh(0.1))
    assert smearing_factor([0.0, 0.0]) == 1.0


def test_inverse_step_prep_bake_no_overwrite():
    df = pd.DataFrame({"mu": [0.0, 1.0], "res": [-0.2, 0.2]})
    p = StepInverseLog(columns=["mu"], smearing="duan", residual_column="res").prep(df)
    out = p.bake(df)
    assert np.allclose(out["mu_orig"], np.exp(df.mu) * np.cosh(0.2))
    assert list(out["mu"]) == [0.0, 1.0]
    new = pd.DataFrame({"mu": [2.0], "res": [99.0]})  # bake must not re-estimate
    assert np.isclose(p.bake(new)["mu_orig"][0], np.exp(2.0) * np.cosh(0.2))


def test_recipe_method_registered():
    r = Recipe().step_inverse_log(["mu"], smearing=1.1)
    assert type(r.steps[-1]).__name__ == "StepInverseLog"


def test_real_data_duan_removes_mean_bias():
    if not Path(DATA).is_file():
        pytest.skip("gitignored gas demand series is not in this checkout")
    g = pd.read_csv(DATA)
    g = g[g.country == "Germany"]
    t, ly = g.temperature.to_numpy(), np.log(g.gas_demand.to_numpy())
    D = np.column_stack([np.ones_like(t), t])
    beta, *_ = np.linalg.lstsq(D, ly, rcond=None)
    mu, res = D @ beta, ly - D @ beta
    df = pd.DataFrame({"mu": mu, "res": res})
    naive = np.exp(mu).mean()
    corrected = StepInverseLog(["mu"], "duan", "res").prep(df).bake(df)["mu_orig"].mean()
    actual = g.gas_demand.mean()
    assert corrected > naive  # smearing factor >= 1 (Jensen)
    assert abs(corrected - actual) < abs(naive - actual)
