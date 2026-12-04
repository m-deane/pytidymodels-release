"""
Shared fixtures for py_sensitivity tests.
"""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def linear_regression_data():
    """
    Simple regression dataset where x1 dominates importance, x2 is moderate,
    and x3 is irrelevant. Used to verify rank ordering across PFI tests.
    """
    rng = np.random.default_rng(42)
    n = 200

    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    x3 = rng.standard_normal(n)
    noise = rng.standard_normal(n) * 0.5

    # x1 is dominant (coef 5), x2 is moderate (coef 2), x3 is null (coef 0)
    y = 5.0 * x1 + 2.0 * x2 + 0.0 * x3 + noise

    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3})


@pytest.fixture
def linear_data_with_recipe_features():
    """
    Regression dataset with several columns, designed for recipe-step
    resolution tests. Adds a column ``sales`` whose lags will become
    sales_lag_1, sales_lag_7, etc., when wrapped in a step_lag recipe.
    """
    rng = np.random.default_rng(7)
    n = 120
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    sales = rng.standard_normal(n).cumsum() + 100
    price = rng.standard_normal(n) * 5 + 20
    temp = rng.standard_normal(n) * 3 + 15
    y = 0.5 * sales + 1.5 * price - 0.2 * temp + rng.standard_normal(n) * 0.1

    return pd.DataFrame(
        {
            "date": dates,
            "y": y,
            "sales": sales,
            "price": price,
            "temp": temp,
        }
    )


@pytest.fixture
def fitted_linear_workflow(linear_regression_data):
    """A trivial WorkflowFit using linear_reg + sklearn engine via formula."""
    from py_parsnip import linear_reg
    from py_workflows import workflow

    spec = linear_reg().set_engine("sklearn")
    wf = workflow().add_formula("y ~ x1 + x2 + x3").add_model(spec)
    return wf.fit(linear_regression_data)


@pytest.fixture
def fitted_linear_modelfit(linear_regression_data):
    """A bare ModelFit (no workflow wrapper)."""
    from py_parsnip import linear_reg

    spec = linear_reg().set_engine("sklearn")
    return spec.fit(linear_regression_data, "y ~ x1 + x2 + x3")
