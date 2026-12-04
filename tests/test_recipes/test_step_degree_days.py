from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from py_recipes import degree_day_diagnostics
from py_recipes.recipe import Recipe
from py_recipes.steps.degree_days import StepDegreeDays

DATA = "_md/__data/european_gas_demand_weather_data.csv"


def _kinked(n=600, base=16.0, seed=0):
    rng = np.random.default_rng(seed)
    t = rng.uniform(-5, 30, n)
    return t, 5 + 3 * np.maximum(base - t, 0) + rng.normal(0, 0.5, n)


def test_search_recovers_known_base_and_kink_detected():
    t, y = _kinked()
    d = degree_day_diagnostics(t, y, kind="hdd")
    assert abs(d["base"] - 16.0) < 1.5 and d["kink_supported"] and d["kink_pvalue"] < 1e-6


def test_linear_truth_is_not_declared_a_kink():
    rng = np.random.default_rng(1)
    t = rng.uniform(-5, 30, 600)
    y = 20 - 0.8 * t + rng.normal(0, 1, 600)
    assert not degree_day_diagnostics(t, y)["kink_supported"]


def test_cdd_bake_values():
    p = StepDegreeDays("temperature", kind="cdd", base=20.0).prep(
        pd.DataFrame({"temperature": [10.0, 25.0]})
    )
    assert list(p.bake(pd.DataFrame({"temperature": [10.0, 25.0]}))["temperature_cdd"]) == [0, 5]


def test_supervised_registration_and_outcome_not_leaked_at_bake():
    from pathlib import Path

    src = Path(__file__).resolve().parents[2] / "py_workflows" / "supervised_steps.py"
    assert '"StepDegreeDays"' in src.read_text(encoding="utf-8")
    assert type(Recipe().step_degree_days().steps[-1]).__name__ == "StepDegreeDays"
    t, y = _kinked()
    train = pd.DataFrame({"temperature": t, "y": y})
    p = StepDegreeDays(outcome="y").prep(train)
    out = p.bake(train.drop(columns="y"))  # bake works without the outcome
    assert "temperature_hdd" in out.columns


def test_known_hinge_at_18c_is_recovered():
    rng = np.random.default_rng(3)
    t = rng.uniform(-5, 30, 600)
    y = 50 + 4 * np.maximum(18 - t, 0) + rng.normal(0, 1, 600)
    d = degree_day_diagnostics(t, y, kind="hdd")
    assert abs(d["base"] - 18.0) <= 1.0 and d["kink_supported"] is True


def test_real_data_germany_has_no_supported_kink():
    # The series lives under ``_md/__data/*.csv``, which is gitignored, so a
    # clean checkout (and CI) does not have it. The kink assertion is unchanged
    # when the file is present.
    if not Path(DATA).is_file():
        pytest.skip("gitignored gas demand series is not in this checkout")
    g = pd.read_csv(DATA)
    g = g[(g.country == "Germany") & (g.date < "2022-01-01")]
    d = degree_day_diagnostics(g.temperature, g.gas_demand)
    # Observed: base 19.7, R2 linear 0.40446 vs degree-day 0.40444, kink_supported False.
    assert d["kink_supported"] is False
    assert abs(d["r2_degree_day"] - d["r2_linear"]) < 0.005
