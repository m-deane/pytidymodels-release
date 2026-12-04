"""
Parametrised tests for exogenous variable handling across all ARIMA engines.
"""

import pytest
import numpy as np
import pandas as pd

# ------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------


@pytest.fixture(scope="module")
def exog_train():
    rng = np.random.default_rng(42)
    n = 100
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    x1 = np.linspace(1, 10, n)
    x2 = np.sin(np.linspace(0, 4 * np.pi, n))
    y = 100 + 5 * x1 + 10 * x2 + np.cumsum(rng.standard_normal(n) * 0.5)
    return pd.DataFrame({"date": dates, "y": y, "x1": x1, "x2": x2})


@pytest.fixture(scope="module")
def exog_test(exog_train):
    rng = np.random.default_rng(99)
    n = 15
    dates = pd.date_range("2020-04-10", periods=n, freq="D")
    x1 = np.linspace(10, 12, n)
    x2 = np.sin(np.linspace(4 * np.pi, 5 * np.pi, n))
    return pd.DataFrame({"date": dates, "x1": x1, "x2": x2})


# Use lazy import in parametrize to avoid import errors at collection time
ARIMA_REG_CASES = [
    pytest.param("statsmodels", id="statsmodels"),
    pytest.param("auto_arima", id="auto_arima"),
    pytest.param("statsforecast", id="statsforecast"),
]

ARIMA_BOOST_CASES = [
    pytest.param("hybrid_arima_xgboost", id="arima_boost_xgboost"),
    pytest.param("hybrid_auto_arima_xgboost", id="arima_boost_auto"),
]


def make_arima_reg(engine):
    from py_parsnip import arima_reg

    if engine == "statsmodels":
        return arima_reg(non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=1)
    elif engine == "auto_arima":
        return arima_reg().set_engine("auto_arima")
    elif engine == "statsforecast":
        return arima_reg().set_engine("statsforecast")
    raise ValueError(engine)


def make_arima_boost(engine):
    from py_parsnip import arima_boost

    if engine == "hybrid_arima_xgboost":
        return arima_boost(non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=1)
    elif engine == "hybrid_auto_arima_xgboost":
        return arima_boost().set_engine("hybrid_auto_arima_xgboost")
    raise ValueError(engine)


# ------------------------------------------------------------------
# Tests — arima_reg engines
# ------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize("engine", ARIMA_REG_CASES)
def test_arima_reg_exog_out_of_sample(engine, exog_train, exog_test):
    """Out-of-sample predictions succeed with exog."""
    fit = make_arima_reg(engine).fit(exog_train, "y ~ date + x1 + x2")
    preds = fit.predict(exog_test, type="numeric")
    assert ".pred" in preds.columns
    assert len(preds) == len(exog_test)
    assert preds[".pred"].notna().all()


@pytest.mark.slow
@pytest.mark.parametrize("engine", ARIMA_REG_CASES)
def test_arima_reg_exog_in_sample(engine, exog_train):
    """In-sample (fitted values) predictions succeed with exog."""
    fit = make_arima_reg(engine).fit(exog_train, "y ~ date + x1 + x2")
    preds = fit.predict(exog_train, type="numeric")
    assert ".pred" in preds.columns
    assert len(preds) == len(exog_train)
    assert preds[".pred"].notna().all()


@pytest.mark.slow
@pytest.mark.parametrize("engine", ARIMA_REG_CASES)
def test_arima_reg_pred_values_are_scalar(engine, exog_train, exog_test):
    """Ensure .pred column contains scalar floats, not DataFrames or arrays."""
    fit = make_arima_reg(engine).fit(exog_train, "y ~ date + x1 + x2")
    preds = fit.predict(exog_test, type="numeric")
    assert preds[".pred"].apply(lambda v: isinstance(v, (int, float, np.floating))).all()


@pytest.mark.slow
@pytest.mark.parametrize("engine", ARIMA_REG_CASES)
def test_arima_reg_missing_exog_raises(engine, exog_train, exog_test):
    """Missing exog column raises ValueError or KeyError at predict time."""
    fit = make_arima_reg(engine).fit(exog_train, "y ~ date + x1 + x2")
    incomplete = exog_test.drop(columns=["x2"])
    with pytest.raises((ValueError, KeyError)):
        fit.predict(incomplete, type="numeric")


# ------------------------------------------------------------------
# Tests — arima_boost engines
# ------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize("engine", ARIMA_BOOST_CASES)
def test_arima_boost_exog_out_of_sample(engine, exog_train, exog_test):
    """arima_boost engines succeed with exog at predict time."""
    fit = make_arima_boost(engine).fit(exog_train, "y ~ date + x1 + x2")
    preds = fit.predict(exog_test, type="numeric")
    assert ".pred" in preds.columns
    assert preds[".pred"].notna().all()


@pytest.mark.slow
@pytest.mark.parametrize("engine", ARIMA_BOOST_CASES)
def test_arima_boost_exog_in_sample(engine, exog_train):
    """arima_boost in-sample predict works with exog."""
    fit = make_arima_boost(engine).fit(exog_train, "y ~ date + x1 + x2")
    preds = fit.predict(exog_train, type="numeric")
    assert ".pred" in preds.columns
    assert preds[".pred"].notna().all()
