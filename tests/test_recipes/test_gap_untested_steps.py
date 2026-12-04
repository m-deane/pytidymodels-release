"""Call-site tests for recipe steps that previously had no direct test.

``step_select_knockoff`` and ``step_select_purged_background_shap`` need
optional packages. The missing-dependency path always runs. The success path
is skipped unless knockpy / shap import.
"""

import sys

import numpy as np
import pandas as pd
import pytest

from py_recipes import recipe


def _bake(rec, data):
    fitted = rec.prep(data)
    return fitted.bake(data)


def _prices(n=40, seed=0):
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0, 0.4, n))
    high = close + rng.uniform(0.2, 1.0, n)
    low = close - rng.uniform(0.2, 1.0, n)
    returns = np.concatenate([[0.0], np.diff(close)])
    return pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "close": close,
            "high": high,
            "low": low,
            "returns": returns,
        }
    )


def test_step_ratio_adds_quotient():
    data = pd.DataFrame({"x1": [2.0, 4.0, 6.0], "x2": [1.0, 2.0, 3.0]})
    baked = _bake(recipe().step_ratio(ratios=[("x1", "x2")]), data)
    assert "x1_per_x2" in baked.columns
    np.testing.assert_allclose(baked["x1_per_x2"].to_numpy(), [2.0, 2.0, 2.0])


def test_step_cut_bins_column():
    data = pd.DataFrame({"x": np.linspace(0.0, 10.0, 21)})
    baked = _bake(recipe().step_cut(columns=["x"], breaks={"x": [0.0, 5.0, 10.0]}), data)
    assert baked["x"].notna().any()
    assert str(baked["x"].dtype) == "category" or baked["x"].dtype == object


def test_step_kpca_replaces_columns():
    rng = np.random.default_rng(1)
    data = pd.DataFrame(rng.normal(size=(30, 3)), columns=["x1", "x2", "x3"])
    baked = _bake(recipe().step_kpca(columns=["x1", "x2", "x3"], num_comp=2, kernel="rbf"), data)
    assert "KPC1" in baked.columns
    assert "KPC2" in baked.columns
    assert "x1" not in baked.columns
    assert np.isfinite(baked["KPC1"]).all()


def test_step_timeseries_signature_extracts_year():
    data = pd.DataFrame({"date": pd.date_range("2021-03-01", periods=5, freq="D")})
    baked = _bake(
        recipe().step_timeseries_signature(date_column="date", features=["year", "month"]),
        data,
    )
    assert list(baked["year"]) == [2021] * 5
    assert list(baked["month"]) == [3] * 5


def test_step_fractional_diff_adds_column():
    data = _prices(48)
    data = data.rename(columns={"close": "price"})
    baked = _bake(recipe().step_fractional_diff(columns=["price"], d=0.4), data)
    assert "frac_diff_price" in baked.columns
    assert np.isfinite(baked["frac_diff_price"]).any()


def test_step_volatility_ewm_adds_column():
    data = _prices(40)
    baked = _bake(
        recipe().step_volatility_ewm(return_col="returns", span=5, use_returns=True), data
    )
    assert "vol_ewm_returns" in baked.columns
    assert np.isfinite(baked["vol_ewm_returns"].iloc[5:]).all()


def test_step_permutation_entropy_adds_column():
    data = _prices(40)
    baked = _bake(
        recipe().step_permutation_entropy(columns=["returns"], window=12, order=3),
        data,
    )
    assert "perm_entropy_returns" in baked.columns
    assert np.isfinite(baked["perm_entropy_returns"]).any()


def test_step_weight_time_decay_adds_weight():
    data = _prices(20)
    baked = _bake(recipe().step_weight_time_decay(date_col="date", decay_rate=0.05), data)
    assert "weight" in baked.columns
    assert np.isfinite(baked["weight"]).all()
    assert baked["weight"].iloc[-1] >= baked["weight"].iloc[0]


def test_step_oscillators_adds_columns():
    data = _prices(40)
    baked = _bake(
        recipe().step_oscillators(
            date_col="date",
            close_col="close",
            rsi_periods=[5],
            macd=True,
            macd_fast=4,
            macd_slow=8,
            macd_signal=3,
        ),
        data,
    )
    added = [col for col in baked.columns if col not in data.columns]
    assert added
    assert baked[added].apply(np.isfinite).any().any()


def test_step_volatility_bbands_adds_columns():
    data = _prices(40)
    baked = _bake(
        recipe().step_volatility(
            date_col="date",
            close_col="close",
            bbands=True,
            bbands_period=5,
            atr=False,
        ),
        data,
    )
    added = [col for col in baked.columns if col not in data.columns]
    assert added


def test_step_trend_adx_adds_columns():
    data = _prices(40)
    baked = _bake(
        recipe().step_trend(
            date_col="date",
            close_col="close",
            high_col="high",
            low_col="low",
            adx_periods=[5],
        ),
        data,
    )
    added = [col for col in baked.columns if col not in data.columns]
    assert added


def test_step_risk_drawdown_adds_columns():
    data = _prices(40)
    baked = _bake(
        recipe().step_risk(date_col="date", close_col="close", drawdown=True, hurst=False),
        data,
    )
    added = [col for col in baked.columns if col not in data.columns]
    assert added


def test_step_select_knockoff_missing_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "knockpy", None)
    data = pd.DataFrame(
        {
            "x1": np.linspace(0, 1, 30),
            "x2": np.linspace(1, 2, 30),
            "y": np.linspace(0, 1, 30),
        }
    )
    rec = recipe().step_select_knockoff(outcome="y", columns=["x1", "x2"])
    with pytest.raises(ImportError, match="knockpy"):
        rec.prep(data)


def test_step_select_knockoff_prep_when_installed():
    pytest.importorskip("knockpy")
    rng = np.random.default_rng(0)
    x1 = rng.normal(size=80)
    data = pd.DataFrame(
        {"x1": x1, "x2": rng.normal(size=80), "y": x1 + rng.normal(scale=0.1, size=80)}
    )
    baked = _bake(recipe().step_select_knockoff(outcome="y"), data)
    assert "y" in baked.columns
    assert baked.shape[1] >= 1


def test_step_select_purged_background_shap_missing_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "shap", None)
    rng = np.random.default_rng(2)
    data = pd.DataFrame(
        {
            "x1": rng.normal(size=40),
            "x2": rng.normal(size=40),
            "y": rng.normal(size=40),
        }
    )
    rec = recipe().step_select_purged_background_shap(outcome="y", n_background=8)
    with pytest.raises(ImportError, match="shap"):
        rec.prep(data)


def test_step_select_purged_background_shap_prep_when_installed():
    pytest.importorskip("shap")
    rng = np.random.default_rng(3)
    x1 = rng.normal(size=40)
    data = pd.DataFrame(
        {"x1": x1, "x2": rng.normal(size=40), "y": x1 + rng.normal(scale=0.2, size=40)}
    )
    baked = _bake(
        recipe().step_select_purged_background_shap(outcome="y", n_background=8),
        data,
    )
    assert "y" in baked.columns
