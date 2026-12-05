"""Review item #4: forecast(conf_level=...) on a recipe that lags the outcome.

Intervals used to be built on the NaN-outcome horizon frame after the
preserve-rows flag was reset, so step_naomit removed every row and the
interval call failed with "Found array with 0 sample(s)". They are now built
on the recursively filled horizon frame the point forecast used.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_recipes import recipe
from py_workflows import Workflow


def _series(n=120, seed=0, scale=1.0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "y": scale * (np.cumsum(rng.normal(0, 1, n)) + 50),
        }
    )


def _lag_workflow(data):
    rec = recipe(data, "y ~ .").step_lag(["y"], lags=[1, 2]).step_naomit()
    return Workflow().add_recipe(rec).add_model(linear_reg())


def _check_intervals(fc, n_rows):
    assert len(fc) == n_rows
    for col in (".pred", ".pred_lower", ".pred_upper"):
        assert col in fc.columns
        assert fc[col].notna().all()
    assert (fc[".pred_lower"] <= fc[".pred"]).all()
    assert (fc[".pred"] <= fc[".pred_upper"]).all()
    assert (fc[".pred_upper"] > fc[".pred_lower"]).all()


def test_forecast_conf_level_with_outcome_lag_recipe():
    df = _series()
    fit = _lag_workflow(df).fit(df)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        point = fit.forecast(horizon=5)
        fc = fit.forecast(horizon=5, conf_level=0.9)
    _check_intervals(fc, 5)
    # The interval call does not change the recursive point forecast.
    np.testing.assert_allclose(fc[".pred"].to_numpy(), point[".pred"].to_numpy())
    assert list(fc["date"]) == list(point["date"])
    assert fc["date"].min() > df["date"].max()


def test_forecast_conformal_split_with_outcome_lag_recipe():
    df = _series(seed=3)
    fit = _lag_workflow(df).fit(df)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fc = fit.forecast(horizon=4, conf_level=0.8, conf_method="conformal_split")
    _check_intervals(fc, 4)


def test_wider_coverage_gives_wider_intervals():
    df = _series(seed=5)
    fit = _lag_workflow(df).fit(df)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        narrow = fit.forecast(horizon=3, conf_level=0.5)
        wide = fit.forecast(horizon=3, conf_level=0.95)
    width_n = (narrow[".pred_upper"] - narrow[".pred_lower"]).to_numpy()
    width_w = (wide[".pred_upper"] - wide[".pred_lower"]).to_numpy()
    assert (width_w > width_n).all()


def test_nested_forecast_conf_level_with_outcome_lag_recipe():
    a = _series(seed=1).assign(g="A")
    b = _series(seed=2, scale=2.0).assign(g="B")
    df = pd.concat([a, b], ignore_index=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nested = _lag_workflow(df).fit_nested(df, group_col="g")
        fc = nested.forecast(horizon=3, conf_level=0.9)
    assert set(fc["g"]) == {"A", "B"}
    for _, part in fc.groupby("g"):
        _check_intervals(part, 3)
