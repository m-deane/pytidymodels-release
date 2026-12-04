"""Optional-dependency steps raise a clear ImportError (package + pip command).

Absence is simulated by setting ``sys.modules[name] = None`` so the tests hold
whether or not the package is installed.
"""

import pickle
import sys

import numpy as np
import pandas as pd
import pytest

from py_recipes import recipe
from py_recipes.selectors import where, all_numeric_predictors


def _block(monkeypatch, *names):
    for name in names:
        monkeypatch.setitem(sys.modules, name, None)
        for sub in [m for m in list(sys.modules) if m.startswith(name + ".")]:
            monkeypatch.setitem(sys.modules, sub, None)


def _series(n=120, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
            "y": rng.normal(size=n).cumsum(),
        }
    )


def _ohlc(n=60, seed=1):
    rng = np.random.default_rng(seed)
    close = 100 + rng.normal(size=n).cumsum()
    return pd.DataFrame(
        {
            "date": pd.date_range("2021-01-01", periods=n, freq="D"),
            "close": close,
            "high": close + 1.0,
            "low": close - 1.0,
        }
    )


def test_pcmci_missing_tigramite(monkeypatch):
    _block(monkeypatch, "tigramite")
    rec = recipe().step_select_pcmci(outcome="y", tau_max=1)
    with pytest.raises(ImportError, match=r"tigramite.*pip install tigramite"):
        rec.prep(_series())


def test_detect_regime_missing_ruptures(monkeypatch):
    _block(monkeypatch, "ruptures")
    rec = recipe().step_detect_regime(columns=["y"])
    with pytest.raises(ImportError, match=r"ruptures.*pip install ruptures"):
        rec.prep(_series())


def test_safe_missing_ruptures(monkeypatch):
    from sklearn.ensemble import GradientBoostingRegressor

    _block(monkeypatch, "ruptures")
    rec = recipe().step_safe(GradientBoostingRegressor(random_state=0), outcome="y")
    with pytest.raises(ImportError, match=r"ruptures.*pip install ruptures"):
        rec.prep(_series())


def test_clean_anomalies_missing_pytimetk(monkeypatch):
    _block(monkeypatch, "pytimetk")
    rec = recipe().step_clean_anomalies(date_column="date", value_columns=["y"])
    with pytest.raises(ImportError, match=r"pytimetk.*pip install pytimetk"):
        rec.prep(_series())


@pytest.mark.parametrize(
    "build",
    [
        lambda r: r.step_oscillators(date_col="date", close_col="close"),
        lambda r: r.step_trend(date_col="date", close_col="close", high_col="high", low_col="low"),
        lambda r: r.step_volatility(
            date_col="date", close_col="close", high_col="high", low_col="low"
        ),
        lambda r: r.step_risk(date_col="date", close_col="close"),
    ],
    ids=["oscillators", "trend", "volatility", "risk"],
)
def test_finance_steps_missing_pytimetk(monkeypatch, build):
    _block(monkeypatch, "pytimetk")
    df = _ohlc()
    with pytest.raises(ImportError, match=r"pytimetk.*pip install pytimetk"):
        build(recipe()).prep(df).bake(df)


def test_sage_missing_package(monkeypatch):
    from sklearn.ensemble import RandomForestRegressor

    _block(monkeypatch, "sage")
    df = _series()
    rec = recipe().step_select_sage(
        outcome="y",
        estimator=RandomForestRegressor(n_estimators=5, random_state=0).fit(
            df[["x1", "x2"]], df["y"]
        ),
        n_background=16,
        n_permutations=4,
        random_state=0,
    )
    with pytest.raises(ImportError, match=r"sage-importance.*pip install sage-importance"):
        rec.prep(df[["x1", "x2", "y"]])


def _big_value(s):
    return bool(pd.api.types.is_numeric_dtype(s) and s.max() > 1.5)


def test_where_module_level_predicate_pickles_in_fitted_recipe():
    df = _series()
    assert where(_big_value)(df)
    prepped = recipe().step_normalize(where(_big_value)).prep(df)
    clone = pickle.loads(pickle.dumps(prepped))
    pd.testing.assert_frame_equal(clone.bake(df), prepped.bake(df))


def test_where_lambda_gives_explicit_typeerror_at_pickle_time(monkeypatch):
    # Without the optional cloudpickle extra the explicit TypeError remains.
    monkeypatch.setitem(sys.modules, "cloudpickle", None)
    sel = where(lambda s: pd.api.types.is_numeric_dtype(s) and s.max() > 0)
    df = _series()
    assert sel(df)  # still usable for selection
    with pytest.raises(TypeError, match=r"module-level function"):
        pickle.dumps(sel)
    # other selectors are unaffected
    assert pickle.loads(pickle.dumps(all_numeric_predictors()))(df)
