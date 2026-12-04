from pathlib import Path

import pandas as pd
import pytest

from py_recipes.recipe import Recipe
from py_recipes.steps.ragged_edge import StepRaggedEdge

DATA = "_md/__data/european_gas_demand_weather_data.csv"


def _daily():
    d = pd.date_range("2024-01-01", "2024-03-31")
    return pd.DataFrame({"date": d, "x": range(len(d))})


def test_partial_period_uses_only_available_obs():
    df = _daily()
    out = StepRaggedEdge(columns=["x"], as_of="2024-03-10").prep(df).bake(df)
    last = out.iloc[-1]
    assert last.is_partial == 1 and last.x_n_obs == 10
    assert last.x == df.x[df.date.between("2024-03-01", "2024-03-10")].mean()
    assert out.is_partial.iloc[:-1].sum() == 0 and len(out) == 3


def test_no_future_leakage_changing_future_rows_is_inert():
    df = _daily()
    alt = df.copy()
    alt.loc[alt.date > "2024-03-10", "x"] = 1e9
    a = StepRaggedEdge(columns=["x"], as_of="2024-03-10").prep(df).bake(df)
    b = StepRaggedEdge(columns=["x"], as_of="2024-03-10").prep(alt).bake(alt)
    pd.testing.assert_frame_equal(a, b)


def test_default_selector_excludes_outcome_and_recipe_method():
    df = _daily().assign(y=1.0)
    df.attrs["_recipe_outcome"] = "y"
    r = Recipe().step_ragged_edge(rule="M")
    assert type(r.steps[-1]).__name__ == "StepRaggedEdge"
    d = df.copy()
    d._recipe_outcome = "y"
    out = r.steps[-1].prep(d).bake(d)
    assert "x_n_obs" in out.columns


def test_groups_real_data():
    if not Path(DATA).is_file():
        pytest.skip("gitignored gas demand series is not in this checkout")
    g = pd.read_csv(DATA, parse_dates=["date"])
    g = g[g.country.isin(["Germany", "France"])]
    out = (
        StepRaggedEdge(columns=["temperature"], group_by="country", as_of="2022-03-15")
        .prep(g)
        .bake(g)
    )
    last = out[out.date == "2022-03-01"]
    assert set(last.country) == {"Germany", "France"}
    assert (last.temperature_n_obs == 15).all() and (last.is_partial == 1).all()
    assert out.date.max() == pd.Timestamp("2022-03-01")
