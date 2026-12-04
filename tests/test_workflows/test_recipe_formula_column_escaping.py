"""A recipe step whose output column name is not a Python identifier must still fit and predict.

Regression: inside a workflow, ``step_fourier(period=365.25)`` names its columns
``fourier_p365.2_k1_sin``; the workflow rebuilt the model formula with the raw name, formulaic
read ``fourier_p365.2_k1_sin`` as an attribute lookup on ``fourier_p365``, and ``predict``
raised ``ValueError: Required base columns missing from new_data: {'fourier_p365'}``.
"""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_recipes import recipe
from py_workflows import workflow


def _daily(n, seed, start="2020-01-01"):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=n, freq="D")
    t = np.arange(n)
    y = 10 + 3 * np.sin(2 * np.pi * t / 365.25) + 0.5 * rng.normal(size=n)
    return pd.DataFrame({"date": dates, "x": rng.normal(size=n), "y": y})


@pytest.mark.parametrize("period", [365.25, 7.5, 365])
def test_fourier_with_any_period_fits_and_predicts(period):
    data = _daily(800, seed=0)
    train, test = data.iloc[:700], data.iloc[700:]
    rec = recipe(train, "y ~ date + x").step_fourier("date", period=period, K=1)
    fit = workflow().add_recipe(rec).add_model(linear_reg()).fit(train)
    pred = fit.predict(test)
    assert len(pred) == len(test)
    assert np.isfinite(pred[".pred"]).all()


def test_non_integer_period_matches_baked_columns():
    data = _daily(800, seed=1)
    train, test = data.iloc[:700], data.iloc[700:]
    rec = recipe(train, "y ~ date + x").step_fourier("date", period=365.25, K=1)
    fit = workflow().add_recipe(rec).add_model(linear_reg()).fit(train)
    # The seasonal signal is in the data, so the fitted Fourier terms must carry it:
    # a working fit scores far below the outcome's own spread on the test rows.
    pred = fit.predict(test)[".pred"].to_numpy()
    rmse = float(np.sqrt(np.mean((test["y"].to_numpy() - pred) ** 2)))
    assert rmse < 0.5 * float(test["y"].std())


def test_evaluate_with_non_integer_period():
    data = _daily(800, seed=2)
    train, test = data.iloc[:700], data.iloc[700:]
    rec = recipe(train, "y ~ date + x").step_fourier("date", period=365.25, K=2)
    fit = workflow().add_recipe(rec).add_model(linear_reg()).fit(train).evaluate(test)
    outputs, _, _ = fit.extract_outputs()
    assert (outputs["split"] == "test").sum() == len(test)


@pytest.mark.parametrize("formula", ["y ~ .", "y ~ . + x", "y ~ x + ."])
def test_dot_formula_recipe_with_non_integer_period_predicts(formula):
    # The dot is expanded by ModelSpec.fit before mold() sees the formula; that expansion must quote too.
    data = _daily(800, seed=3)
    train, test = data.iloc[:700], data.iloc[700:]
    rec = recipe(train.head(5), formula).step_fourier("date", period=365.25, K=1)
    fit = workflow().add_recipe(rec).add_model(linear_reg()).fit(train)
    pred = fit.predict(test)
    assert len(pred) == len(test) and np.isfinite(pred[".pred"]).all()


def test_model_spec_dot_formula_quotes_dotted_column_names():
    rng = np.random.default_rng(4)
    df = pd.DataFrame({"a.b": rng.normal(size=80), "c.d": rng.normal(size=80)})
    df["y"] = 2 * df["a.b"] - df["c.d"] + 0.1 * rng.normal(size=80)
    fit = linear_reg().fit(df, "y ~ .")
    pred = fit.predict(df.drop(columns="y"))
    assert np.allclose(pred[".pred"], df["y"], atol=0.5)
