"""Regression tests for VARMAX confidence-interval column mapping (bug R-002).

statsmodels ``get_forecast().conf_int()`` returns columns in BLOCK order::

    [lower y1, lower y2, ..., lower yk, upper y1, upper y2, ..., upper yk]

The engine previously assembled per-variable intervals using INTERLEAVED
indexing (``pred_int.iloc[:, i * 2]`` / ``iloc[:, i * 2 + 1]``), which
cross-wires the lower/upper bounds across variables for k > 1 (only y1's lower
and the last variable's upper land on the correct column). These tests fit a
multivariate (k = 2) VARMAX, request ``type='conf_int'``, and assert
``lower <= pred <= upper`` element-wise for EVERY endogenous variable. The
buggy mapping fails this for at least one variable; the block-ordered fix
passes.
"""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")

from py_parsnip.models.varmax_reg import varmax_reg


@pytest.fixture
def multivariate_data():
    """Two correlated time series for a multivariate (k=2) VARMAX."""
    np.random.seed(42)
    n = 100
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    t = np.arange(n)
    y1 = 100 + 0.5 * t + np.random.normal(0, 5, n)
    y2 = 50 + 0.3 * t + 0.5 * y1 + np.random.normal(0, 3, n)
    return pd.DataFrame({"date": dates, "y1": y1, "y2": y2})


@pytest.fixture
def forecast_dates():
    """Future dates for out-of-sample forecasting."""
    return pd.DataFrame({"date": pd.date_range("2020-04-10", periods=10, freq="D")})


def _assert_bounds_per_variable(predictions, variables):
    """Assert lower <= pred <= upper element-wise for every variable.

    The buggy interleaved mapping cross-wires lower/upper across variables, so
    at least one variable's bounds bracket the *other* variable's mean and this
    check fails.
    """
    for name in variables:
        lower = predictions[f".pred_{name}_lower"].to_numpy()
        upper = predictions[f".pred_{name}_upper"].to_numpy()
        pred = predictions[f".pred_{name}"].to_numpy()

        assert np.all(lower <= upper + 1e-8), (
            f"variable {name!r}: lower bound exceeds upper bound " f"(cross-wired conf_int columns)"
        )
        assert np.all(lower - 1e-8 <= pred), (
            f"variable {name!r}: point prediction below its own lower bound "
            f"(conf_int columns mapped to the wrong variable)"
        )
        assert np.all(pred <= upper + 1e-8), (
            f"variable {name!r}: point prediction above its own upper bound "
            f"(conf_int columns mapped to the wrong variable)"
        )


class TestVarmaxConfIntBlockOrder:
    """conf_int columns must be block-ordered, not interleaved (bug R-002)."""

    def test_forecast_conf_int_bounds_per_variable(self, multivariate_data, forecast_dates):
        """Forecast conf_int: every variable's pred lies inside its interval."""
        spec = varmax_reg(non_seasonal_ar=1, non_seasonal_ma=0)
        fit = spec.fit(multivariate_data, formula="y1 + y2 ~ date")

        predictions = fit.predict(forecast_dates, type="conf_int")

        for col in (
            ".pred_y1",
            ".pred_y1_lower",
            ".pred_y1_upper",
            ".pred_y2",
            ".pred_y2_lower",
            ".pred_y2_upper",
        ):
            assert col in predictions.columns

        _assert_bounds_per_variable(predictions, ["y1", "y2"])

    def test_conf_int_columns_not_cross_wired(self, multivariate_data, forecast_dates):
        """Each variable's interval must bracket its own mean, not the other's.

        Directly targets the interleaved-vs-block defect: with the buggy
        mapping, y2's reported bounds come from a mix of y1's upper and y2's
        block, so the y2 mean falls outside its own (mis-mapped) interval.
        """
        spec = varmax_reg(non_seasonal_ar=1, non_seasonal_ma=0)
        fit = spec.fit(multivariate_data, formula="y1 + y2 ~ date")

        predictions = fit.predict(forecast_dates, type="conf_int")

        for name in ("y1", "y2"):
            lower = predictions[f".pred_{name}_lower"].to_numpy()
            upper = predictions[f".pred_{name}_upper"].to_numpy()
            pred = predictions[f".pred_{name}"].to_numpy()
            inside = (lower - 1e-8 <= pred) & (pred <= upper + 1e-8)
            assert inside.all(), (
                f"variable {name!r}: {(~inside).sum()} of {len(pred)} point "
                f"predictions fall outside their own interval (cross-wired "
                f"conf_int columns from interleaved indexing)"
            )
