"""Review item #13: time-varying importance with method='shap'.

fit.explain() returns a long frame (variable / shap_value / abs_shap). The
helper indexed it as a dict, the KeyError was swallowed into a warning and the
result was always empty. It now aggregates mean |shap| per feature per window,
and explain() errors propagate instead of producing an empty frame.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_story.analysis import analyze_time_varying_importance
from py_workflows import Workflow


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    n = 365
    df = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
        }
    )
    df["y"] = 3.0 * df["x1"] + 0.1 * df["x2"] + rng.normal(0, 0.1, n)
    return df


@pytest.fixture(scope="module")
def fit(data):
    return Workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(data)


def test_shap_method_returns_per_window_importance(fit, data):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tv = analyze_time_varying_importance(
            fit, data, date_col="date", target_col="y", window_size="3 months", method="shap"
        )
    assert not any("SHAP computation failed" in str(w.message) for w in caught)
    assert not tv.empty
    assert set(tv["feature"]) == {"x1", "x2"}
    assert tv.groupby("date")["feature"].nunique().eq(2).all()
    assert tv["date"].max() == data["date"].max()
    # x1 has a 30x larger coefficient, so it ranks first in every window.
    top = tv[tv["importance_rank"] == 1.0]
    assert set(top["feature"]) == {"x1"}


def test_shap_importance_is_mean_abs_shap_of_the_window(fit, data):
    tv = analyze_time_varying_importance(
        fit, data, date_col="date", target_col="y", window_size="3 months", method="shap"
    )
    last_end = tv["date"].max()
    window = data[(data["date"] >= last_end - pd.DateOffset(months=3)) & (data["date"] <= last_end)]
    shap_long = fit.explain(window)
    expected = shap_long.groupby("variable")["abs_shap"].mean()
    got = tv[tv["date"] == last_end].set_index("feature")["importance"]
    for feature in ("x1", "x2"):
        assert got[feature] == pytest.approx(expected[feature], rel=1e-9)


def test_shap_errors_are_not_swallowed(data):
    from py_parsnip import arima_reg

    ts_fit = (
        Workflow()
        .add_formula("y ~ date")
        .add_model(arima_reg(non_seasonal_ar=1, non_seasonal_differences=0, non_seasonal_ma=0))
        .fit(data)
    )
    with pytest.raises(NotImplementedError, match="raw-path"):
        analyze_time_varying_importance(
            ts_fit, data, date_col="date", target_col="y", window_size="3 months", method="shap"
        )
