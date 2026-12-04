"""Recipe.step_select_domain_constraints / step_select_grouped must be callable.

Regression: recipe.py forwarded ``skip=``/``id=`` to step classes that did not
accept them, raising TypeError. Real data: European gas demand/weather panel.
"""

from pathlib import Path
import warnings

import pandas as pd
import pytest

from py_recipes.recipe import Recipe
from py_recipes.steps.feature_selection import StepSelectCorr

DATA = "_md/__data/european_gas_demand_weather_data.csv"


@pytest.fixture(scope="module")
def panel():
    if not Path(DATA).is_file():
        pytest.skip("gitignored gas demand series is not in this checkout")
    g = pd.read_csv(DATA)
    g = g[g.country.isin(["Germany", "France", "Italy"])]
    g = g[g.date < "2022-01-01"]
    return (
        g[["country", "temperature", "gas_demand"]]
        .assign(
            temp_sq=lambda d: d.temperature**2,
            temp_lag=lambda d: d.groupby("country").temperature.shift(1),
        )
        .dropna()
        .reset_index(drop=True)
    )


def test_domain_constraints_method_runs_and_enforces(panel):
    rec = Recipe().step_select_domain_constraints(
        must_keep=["temperature"], forbidden=["temp_sq"], on_violation="warn", id="gate"
    )
    step = rec.steps[-1]
    assert step.skip is False and step.id == "gate"
    prepped = step.prep(panel.drop(columns="country"))
    out = prepped.bake(panel.drop(columns="country"))
    assert "temp_sq" not in out.columns and "temperature" in out.columns


def test_domain_constraints_skip_flag_is_stored(panel):
    step = Recipe().step_select_domain_constraints(forbidden=["temp_sq"], skip=True).steps[-1]
    assert step.skip is True


def test_grouped_method_runs_and_selects(panel):
    rec = Recipe().step_select_grouped(
        outcome="gas_demand",
        group_col="country",
        global_step=StepSelectCorr(outcome="gas_demand", threshold=0.1, method="outcome"),
        min_global_features=1,
        id="grp",
    )
    step = rec.steps[-1]
    assert step.skip is False and step.id == "grp"
    prepped = step.prep(panel)
    out = prepped.bake(panel)
    assert "country" in out.columns and "gas_demand" in out.columns
    assert len(prepped._selected_features) >= 1


def test_grouped_skip_flag_is_stored(panel):
    step = (
        Recipe()
        .step_select_grouped(
            outcome="gas_demand",
            group_col="country",
            global_step=StepSelectCorr(outcome="gas_demand", threshold=0.1, method="outcome"),
            skip=True,
        )
        .steps[-1]
    )
    assert step.skip is True
