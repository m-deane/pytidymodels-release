"""calculate_vif's closed form gives the same VIFs as one regression per column.

``calculate_vif`` now returns ``diag(inv(corr(X)))`` when the inputs are
well-conditioned and otherwise runs the per-column regressions it always ran.
These tests compare it with that loop, kept here verbatim as the reference.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from py_parsnip.utils import vif_utils
from py_parsnip.utils.vif_utils import calculate_vif, calculate_vif_list


def _loop_vif(X_df):
    """The per-column regression VIF, as calculate_vif computed it before."""
    col_names = list(X_df.columns)
    if len(col_names) < 2:
        return {col: np.nan for col in col_names}
    vifs = {}
    for i, col_name in enumerate(col_names):
        if col_name in vif_utils._INTERCEPT_NAMES:
            vifs[col_name] = np.nan
            continue
        try:
            X_i = X_df.iloc[:, i : i + 1]
            X_not_i = X_df.drop(X_df.columns[i], axis=1)
            if X_not_i.shape[1] > 0:
                model = LinearRegression().fit(X_not_i, X_i)
                r2 = model.score(X_not_i, X_i)
                vifs[col_name] = 1.0 / (1.0 - r2) if r2 < 0.9999 else np.nan
            else:
                vifs[col_name] = np.nan
        except (np.linalg.LinAlgError, ValueError, ZeroDivisionError):
            vifs[col_name] = np.nan
    return vifs


def _assert_same(old, new, rtol=1e-9):
    assert list(old) == list(new)
    for key in old:
        a, b = old[key], new[key]
        if np.isnan(a) or np.isnan(b):
            assert np.isnan(a) and np.isnan(b), (key, a, b)
        else:
            assert abs(a - b) <= rtol * abs(a), (key, a, b)


def _random_design(rng):
    n = int(rng.integers(5, 200))
    p = int(rng.integers(1, 12))
    X = rng.normal(size=(n, p)) * rng.uniform(0.01, 1000, p) + rng.normal(0, 100, p)
    if p > 1 and rng.random() < 0.4:
        j = int(rng.integers(1, p))
        X[:, j] = X[:, 0] * rng.normal() + rng.normal(size=n) * 10 ** rng.uniform(-6, 1)
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(p)])
    if rng.random() < 0.5:
        df.insert(0, "Intercept", 1.0)
    if rng.random() < 0.1:
        df["xi"] = rng.integers(0, 5, n)
    return df


def test_matches_the_regression_loop_on_random_designs():
    rng = np.random.default_rng(20261125)
    used = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(400):
            df = _random_design(rng)
            used += vif_utils._vif_closed_form(df) is not None
            _assert_same(_loop_vif(df), calculate_vif(df))
    assert used > 200  # the fast path really ran on most designs


@pytest.mark.parametrize(
    "case",
    ["constant", "nan", "duplicate", "near_collinear", "object", "one_col", "intercept_only"],
)
def test_awkward_inputs_take_the_loop_and_agree(case):
    rng = np.random.default_rng(7)
    df = pd.DataFrame(rng.normal(size=(40, 3)), columns=["a", "b", "c"])
    if case == "constant":
        df["c"] = 2.0
    elif case == "nan":
        df.loc[3, "a"] = np.nan
    elif case == "duplicate":
        df.columns = ["a", "a", "c"]
    elif case == "near_collinear":
        df["c"] = df["a"] + df["b"] + 1e-9 * rng.normal(size=40)
    elif case == "object":
        df["c"] = df["c"].astype(object)
    elif case == "one_col":
        df = df[["a"]]
    elif case == "intercept_only":
        df = pd.DataFrame({"Intercept": 1.0, "const": 1.0}, index=range(5))
    if case in {"constant", "nan", "duplicate", "near_collinear", "object"}:
        assert vif_utils._vif_closed_form(df) is None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _assert_same(_loop_vif(df), calculate_vif(df))


def test_vif_list_order_and_intercept():
    rng = np.random.default_rng(3)
    df = pd.DataFrame(rng.normal(size=(50, 3)), columns=["x1", "x2", "x3"])
    df.insert(0, "Intercept", 1.0)
    vifs = calculate_vif_list(df, ["Intercept", "x3", "x1", "missing"])
    old = _loop_vif(df)
    assert np.isnan(vifs[0]) and np.isnan(vifs[3])
    assert vifs[1] == pytest.approx(old["x3"], rel=1e-9)
    assert vifs[2] == pytest.approx(old["x1"], rel=1e-9)
