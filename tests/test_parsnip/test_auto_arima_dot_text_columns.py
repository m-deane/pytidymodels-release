"""``y ~ .`` on auto_arima leaves text columns out of the exogenous matrix.

auto_arima now passes its predictors to pmdarima as ``X`` (it used to pass them
under a keyword pmdarima ignored). A per-series file such as the bundled JODI
example carries constant text labels (``category``, ``unit``) beside the
numeric columns, and ``value ~ .`` then sent those labels to pmdarima, which
failed every group with "could not convert string to float".
"""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pmdarima")

from py_parsnip import arima_reg  # noqa: E402


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 60
    x = rng.normal(size=n)
    return pd.DataFrame(
        {
            "date": pd.date_range("2015-01-01", periods=n, freq="MS"),
            "category": "CRUDEOIL",
            "unit": "KBD",
            "x": x,
            "value": 100 + np.cumsum(rng.normal(size=n)) + 2.0 * x,
        }
    )


def test_dot_formula_uses_numeric_columns_only():
    fit = arima_reg().set_engine("auto_arima").fit(_frame(), "value ~ .")
    assert fit.fit_data["exog_vars"] == ["x"]


def test_named_text_column_is_not_dropped_silently():
    with pytest.raises(Exception):
        arima_reg().set_engine("auto_arima").fit(_frame(), "value ~ x + category")
