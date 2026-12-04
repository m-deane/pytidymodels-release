"""Optional-dependency steps: construct without the package, raise at prep().

Part 1 simulates an absent package by setting ``sys.modules[name] = None`` (valid
whether or not it is installed).  Part 2 exercises the real backends on small
seeded synthetic data and runs only when the package imports (``importorskip``
inside each test so part 1 always runs).
"""

import sys
import types

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor

from py_recipes import recipe


def _block(monkeypatch, *names):
    for name in names:
        monkeypatch.setitem(sys.modules, name, None)
        for sub in [m for m in list(sys.modules) if m.startswith(name + ".")]:
            monkeypatch.setitem(sys.modules, sub, None)


def _panel(n=120, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
            "y": rng.normal(size=n).cumsum(),
        }
    )


def _fitted_surrogate():
    df = _panel()
    return GradientBoostingRegressor(n_estimators=5, random_state=0).fit(df[["x1", "x2"]], df["y"])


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


# --------------------------------------------------------------------------- #
# Part 1: construction succeeds, prep() raises a clear ImportError
# --------------------------------------------------------------------------- #


def test_step_safe_recipe_method_constructs_then_prep_raises(monkeypatch):
    # recipe.step_safe() builds the v2 implementation
    _block(monkeypatch, "ruptures")
    rec = recipe().step_safe(GradientBoostingRegressor(random_state=0), outcome="y")
    with pytest.raises(ImportError, match=r"requires the 'ruptures'.*pip install ruptures"):
        rec.prep(_panel())


def test_step_safe_class_constructs_then_prep_raises(monkeypatch):
    from py_recipes.steps import StepSafe

    _block(monkeypatch, "ruptures")
    step = StepSafe(surrogate_model=_fitted_surrogate(), outcome="y")
    with pytest.raises(
        ImportError, match=r"step_safe requires the 'ruptures'.*pip install ruptures"
    ):
        step.prep(_panel())


def test_safe_v2_constructs_then_prep_raises(monkeypatch):
    _block(monkeypatch, "ruptures")
    rec = recipe().step_safe_v2(GradientBoostingRegressor(random_state=0), outcome="y")
    with pytest.raises(
        ImportError, match=r"step_safe_v2 requires the 'ruptures'.*pip install ruptures"
    ):
        rec.prep(_panel())


@pytest.mark.parametrize("pkg", ["scipy", "kneed"])
def test_step_safe_class_other_deps_deferred_to_prep(monkeypatch, pkg):
    from py_recipes.steps import StepSafe

    # ruptures is checked first. Stub it so a machine without the optional
    # package still isolates the scipy/kneed prep-time error this case owns.
    monkeypatch.setitem(sys.modules, "ruptures", types.ModuleType("ruptures"))
    _block(monkeypatch, pkg)
    step = StepSafe(surrogate_model=_fitted_surrogate(), outcome="y")
    with pytest.raises(ImportError, match=rf"'{pkg}'.*pip install {pkg}"):
        step.prep(_panel())


@pytest.mark.parametrize(
    "build, step",
    [
        (lambda r: r.step_oscillators(date_col="date", close_col="close"), "step_oscillators"),
        (
            lambda r: r.step_trend(
                date_col="date", close_col="close", high_col="high", low_col="low"
            ),
            "step_trend",
        ),
        (
            lambda r: r.step_volatility(
                date_col="date", close_col="close", high_col="high", low_col="low"
            ),
            "step_volatility",
        ),
        (lambda r: r.step_risk(date_col="date", close_col="close"), "step_risk"),
    ],
    ids=["oscillators", "trend", "volatility", "risk"],
)
def test_finance_steps_raise_at_prep_not_bake(monkeypatch, build, step):
    _block(monkeypatch, "pytimetk")
    df = _ohlc()
    rec = build(recipe())  # construction succeeds
    with pytest.raises(ImportError, match=rf"{step} requires the 'pytimetk'.*pip install pytimetk"):
        rec.prep(df)  # fails at prep, before any bake


def test_detect_regime_constructs_then_prep_raises(monkeypatch):
    _block(monkeypatch, "ruptures")
    rec = recipe().step_detect_regime(columns=["y"])
    with pytest.raises(ImportError, match=r"ruptures.*pip install ruptures"):
        rec.prep(_panel())


def test_clean_anomalies_constructs_then_prep_raises(monkeypatch):
    _block(monkeypatch, "pytimetk")
    rec = recipe().step_clean_anomalies(date_column="date", value_columns=["y"])
    with pytest.raises(ImportError, match=r"pytimetk.*pip install pytimetk"):
        rec.prep(_panel())


def test_pcmci_constructs_then_prep_raises(monkeypatch):
    _block(monkeypatch, "tigramite")
    rec = recipe().step_select_pcmci(outcome="y", tau_max=1)
    with pytest.raises(ImportError, match=r"tigramite.*pip install tigramite"):
        rec.prep(_panel())


def test_sage_constructs_then_prep_raises(monkeypatch):
    _block(monkeypatch, "sage")
    df = _panel()
    est = RandomForestRegressor(n_estimators=5, random_state=0).fit(df[["x1", "x2"]], df["y"])
    rec = recipe().step_select_sage(
        outcome="y", estimator=est, n_background=16, n_permutations=4, random_state=0
    )
    with pytest.raises(ImportError, match=r"sage-importance.*pip install sage-importance"):
        rec.prep(df[["x1", "x2", "y"]])


# --------------------------------------------------------------------------- #
# Part 2: real behaviour (only when the backend package is importable)
# --------------------------------------------------------------------------- #


def test_detect_regime_finds_planted_mean_shift():
    pytest.importorskip("ruptures")
    rng = np.random.default_rng(0)
    y = np.r_[rng.normal(0, 1, 100), rng.normal(6, 1, 100)]
    df = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=200, freq="D"), "y": y})
    prepped = recipe().step_detect_regime(columns=["y"], n_bkps=1, min_size=10).prep(df)
    step = prepped.prepared_steps[0]
    (bkp,) = step._breakpoints["y"]
    assert abs(bkp - 100) <= 3
    regime = prepped.bake(df)["regime_y"]
    assert regime.nunique() == 2
    assert regime.iloc[:90].nunique() == 1 and regime.iloc[110:].nunique() == 1
    assert regime.iloc[50] != regime.iloc[150]


def test_sage_ranks_planted_signal_above_noise():
    pytest.importorskip("sage")
    rng = np.random.default_rng(0)
    m = 500
    X = pd.DataFrame(
        {"sig": rng.normal(size=m), "n1": rng.normal(size=m), "n2": rng.normal(size=m)}
    )
    y = 3 * X["sig"] + rng.normal(scale=0.3, size=m)
    est = RandomForestRegressor(n_estimators=30, random_state=0).fit(X, y)
    prepped = (
        recipe()
        .step_select_sage(
            outcome="y",
            estimator=est,
            n_background=64,
            n_permutations=64,
            random_state=0,
            top_n=1,
        )
        .prep(X.assign(y=y))
    )
    vals = prepped.prepared_steps[0]._sage_values
    assert vals["sig"] > 10 * max(vals["n1"], vals["n2"])
    assert vals["sig"] == max(vals.values())
    assert list(prepped.bake(X.assign(y=y)).columns) == ["y", "sig"]


def test_pcmci_selects_lagged_driver():
    pytest.importorskip("tigramite")
    rng = np.random.default_rng(0)
    n = 400
    driver, noise, n2 = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 0.8 * driver[t - 1] + 0.1 * rng.normal()
    df = pd.DataFrame({"driver": driver, "noise": noise, "n2": n2, "y": y})
    prepped = recipe().step_select_pcmci(outcome="y", tau_max=2, pc_alpha=0.05, top_n=1).prep(df)
    assert list(prepped.bake(df).columns) == ["driver", "y"]


def test_clean_anomalies_repairs_planted_spike_only():
    pytest.importorskip("pytimetk")
    rng = np.random.default_rng(0)
    n = 240
    t = np.arange(n)
    v = 10 + 2 * np.sin(2 * np.pi * t / 12) + rng.normal(scale=0.1, size=n)
    v[100] += 30
    df = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=n, freq="MS"), "v": v})
    prepped = (
        recipe().step_clean_anomalies(date_column="date", value_columns=["v"], period=12).prep(df)
    )
    out = prepped.bake(df)
    assert df["v"].iloc[100] > 35
    assert abs(out["v"].iloc[100] - 12.0) < 3.0  # spike pulled back to the seasonal level
    changed = (out["v"] - df["v"]).abs() > 1e-9
    assert changed.iloc[100]
    assert changed.sum() <= 15  # the rest of the series is left essentially untouched


def test_oscillators_real_pytimetk_columns():
    pytest.importorskip("pytimetk")
    df = _ohlc(n=80)
    out = recipe().step_oscillators(date_col="date", close_col="close").prep(df).bake(df)
    assert "close_rsi_14" in out.columns
    rsi = out["close_rsi_14"].dropna()
    assert len(rsi) > 0 and rsi.between(0, 100).all()
