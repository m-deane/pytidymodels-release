"""A formula that leaves no predictors gets a clear error, not a raw numpy one.

Regression for the bundled airpassengers sample (only `date` and `passengers`):
`passengers ~ .` drops the date column, so the sklearn engine received a
zero-column X and numpy raised "at least one array or dtype is required".
"""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg, null_model, rand_forest


@pytest.fixture
def univariate():
    return pd.DataFrame(
        {
            "date": pd.date_range("2000-01-01", periods=40, freq="MS"),
            "passengers": np.arange(40, dtype=float) + 100.0,
        }
    )


@pytest.mark.parametrize(
    "spec",
    [linear_reg(), rand_forest().set_mode("regression")],
    ids=["linear_reg-sklearn", "rand_forest-sklearn"],
)
def test_no_predictors_raises_clear_error(univariate, spec):
    with pytest.raises(ValueError) as info:
        spec.fit(univariate, "passengers ~ .")
    msg = str(info.value)
    assert "'passengers ~ .' leaves no predictor columns" in msg
    assert "arima_reg" in msg and "step_lag" in msg
    assert info.value.__cause__ is not None


def test_statsmodels_intercept_only_still_fits(univariate):
    fit = linear_reg().set_engine("statsmodels").fit(univariate, "passengers ~ .")
    pred = fit.predict(univariate)
    assert np.allclose(pred[".pred"], univariate["passengers"].mean())


def test_null_model_still_fits(univariate):
    fit = null_model().set_mode("regression").fit(univariate, "passengers ~ .")
    assert len(fit.predict(univariate)) == len(univariate)


def test_errors_with_predictors_are_not_rewritten(monkeypatch):
    from py_parsnip.engine_registry import get_engine

    engine_cls = type(get_engine("linear_reg", "sklearn"))

    def boom(self, *args, **kwargs):
        raise RuntimeError("engine failed")

    monkeypatch.setattr(engine_cls, "fit", boom)
    data = pd.DataFrame({"y": [1.0, 2.0, 3.0, 4.0], "x": [1.0, 3.0, 2.0, 5.0]})
    with pytest.raises(RuntimeError, match="engine failed"):
        linear_reg().fit(data, "y ~ x")
