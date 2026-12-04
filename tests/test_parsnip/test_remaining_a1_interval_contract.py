"""predict(type='pred_int') must never silently return only .pred."""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import bayesian_ridge, huber_reg, naive_reg, null_model, quantile_reg


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(11)
    n = 100
    df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    df["y"] = 1.5 * df["x1"] - 0.5 * df["x2"] + rng.normal(scale=0.7, size=n)
    df["date"] = pd.date_range("2020-01-01", periods=n, freq="D")
    return df


def _check(preds, n):
    for col in (".pred", ".pred_lower", ".pred_upper"):
        assert col in preds.columns
    assert len(preds) == n
    assert (preds[".pred_lower"] <= preds[".pred"]).all()
    assert (preds[".pred"] <= preds[".pred_upper"]).all()
    assert (preds[".pred_upper"] > preds[".pred_lower"]).all()


@pytest.mark.parametrize("itype", ["pred_int", "conf_int"])
@pytest.mark.parametrize(
    "make",
    [
        lambda: huber_reg(),
        lambda: quantile_reg(),
        lambda: null_model(),
        lambda: bayesian_ridge(),
    ],
    ids=["huber_reg", "quantile_reg", "null_model", "bayesian_ridge"],
)
def test_standard_path_engines_return_interval(make, itype, data):
    fit = make().set_mode("regression").fit(data.iloc[:80], "y ~ x1 + x2")
    test = data.iloc[80:]
    _check(fit.predict(test, type=itype), len(test))


def test_naive_reg_returns_interval(data):
    fit = naive_reg(strategy="drift").set_mode("regression").fit(data.iloc[:80], "y ~ x1 + x2")
    test = data.iloc[80:]
    _check(fit.predict(test, type="pred_int"), len(test))


def test_alpha_widens_interval(data):
    fit = huber_reg().set_mode("regression").fit(data.iloc[:80], "y ~ x1 + x2")
    test = data.iloc[80:]
    narrow = fit.predict(test, type="pred_int", alpha=0.5)
    wide = fit.predict(test, type="pred_int", alpha=0.05)
    assert (wide[".pred_upper"] - wide[".pred_lower"]).mean() > (
        narrow[".pred_upper"] - narrow[".pred_lower"]
    ).mean()


def test_bayesian_ridge_numeric_unchanged(data):
    fit = bayesian_ridge().set_mode("regression").fit(data.iloc[:80], "y ~ x1 + x2")
    assert list(fit.predict(data.iloc[80:]).columns) == [".pred"]
