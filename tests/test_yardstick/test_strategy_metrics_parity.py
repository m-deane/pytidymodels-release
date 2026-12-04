"""G12: yardstick strategy metrics match QS-Omega Strategy Lab at 7350089.

The oracle is a verbatim copy of ``main/strategy_lab/metrics.py``. The
yardstick functions are the port Strategy Lab can call; these tests check
the floats, not a re-derivation.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from py_tune.racing import _is_maximize_metric
from py_tune.tune import TuneResults, _INFER, _resolve_maximize
from py_workflowsets.workflowset import _is_lower_better
from py_yardstick.directions import get_metric_direction
from py_yardstick.strategy_metrics import (
    calmar,
    cagr,
    compute_pbo,
    deflated_sharpe_from_returns,
    deflated_sharpe_ratio,
    max_drawdown,
    sharpe,
    sortino,
    to_returns,
)

_ORACLE_PATH = Path(__file__).parent / "fixtures" / "qs_strategy_lab_metrics_7350089.py"
# git blob of m-deane/qs-omega main/strategy_lab/metrics.py at 7350089.
_QS_BLOB = "31b6a89008c75db23dba16fac4066639fb173512"
_PORTED = (
    "sharpe",
    "sortino",
    "calmar",
    "cagr",
    "max_drawdown",
    "to_returns",
    "deflated_sharpe_ratio",
    "deflated_sharpe_from_returns",
    "compute_pbo",
)


def _load_oracle():
    spec = importlib.util.spec_from_file_location("qs_strategy_lab_metrics_7350089", _ORACLE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def qs():
    return _load_oracle()


def _returns(seed: int, n: int = 250, loc: float = 0.0004, scale: float = 0.01) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(loc, scale, n), name="ret")


def _equity(returns: pd.Series, start: float = 100.0) -> pd.Series:
    return pd.Series(start * (1.0 + returns.to_numpy()).cumprod(), name="equity")


def _assert_close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12, equal_nan=True)


def test_oracle_is_the_pinned_strategy_lab_blob():
    digest = subprocess.check_output(["git", "hash-object", str(_ORACLE_PATH)], text=True).strip()
    assert digest == _QS_BLOB


def test_directions_registered_for_tune_and_workflowsets():
    expected = {
        "sharpe": "maximize",
        "sortino": "maximize",
        "calmar": "maximize",
        "deflated_sharpe": "maximize",
        "dsr": "maximize",
        "pbo": "minimize",
    }
    for name, direction in expected.items():
        assert get_metric_direction(name) == direction
        assert _is_maximize_metric(name) is (direction == "maximize")
        assert _is_lower_better(name) is (direction == "minimize")
        assert _resolve_maximize(name, _INFER) is (direction == "maximize")


def test_directions_survive_a_fresh_interpreter():
    script = """
from py_yardstick.directions import get_metric_direction
assert get_metric_direction("sharpe") == "maximize"
assert get_metric_direction("sortino") == "maximize"
assert get_metric_direction("calmar") == "maximize"
assert get_metric_direction("deflated_sharpe") == "maximize"
assert get_metric_direction("DSR") == "maximize"
assert get_metric_direction("pbo") == "minimize"
assert get_metric_direction("rank_ic") == "maximize"
"""
    subprocess.check_call([sys.executable, "-c", script])


def test_select_best_uses_registered_directions():
    metrics = pd.DataFrame(
        {
            ".config": ["c1", "c1", "c1", "c2", "c2", "c2"],
            "metric": ["rank_ic", "pbo", "dsr", "rank_ic", "pbo", "dsr"],
            "value": [0.50, 0.90, 0.40, 0.10, 0.20, 0.95],
        }
    )
    grid = pd.DataFrame({".config": ["c1", "c2"], "penalty": [1.0, 0.01]})
    results = TuneResults(metrics=metrics, grid=grid)
    assert results.select_best("rank_ic")["penalty"] == 1.0
    assert results.select_best("pbo")["penalty"] == 0.01
    assert results.select_best("dsr")["penalty"] == 0.01
    assert results.show_best("pbo", n=1).iloc[0]["mean"] == pytest.approx(0.20)


@pytest.mark.parametrize("seed", [0, 1, 7])
@pytest.mark.parametrize("rf", [0.0, 0.02])
@pytest.mark.parametrize("periods", [252, 365])
def test_sharpe_sortino_match_strategy_lab(qs, seed, rf, periods):
    returns = _returns(seed)
    _assert_close(
        sharpe(returns, rf=rf, periods_per_year=periods),
        qs.sharpe(returns, rf=rf, periods_per_year=periods),
    )
    _assert_close(
        sortino(returns, rf=rf, periods_per_year=periods),
        qs.sortino(returns, rf=rf, periods_per_year=periods),
    )


def test_sharpe_matches_hand_formula_not_only_the_oracle():
    returns = pd.Series([0.01, -0.02, 0.015, 0.005, -0.01, 0.012, -0.004, 0.008])
    rf = 0.03
    periods = 252
    excess = returns - rf / periods
    expected = float(excess.mean() / excess.std(ddof=1) * np.sqrt(periods))
    _assert_close(sharpe(returns, rf=rf, periods_per_year=periods), expected)
    downside = excess[excess < 0]
    sortino_expected = float(excess.mean() / downside.std(ddof=1) * np.sqrt(periods))
    _assert_close(sortino(returns, rf=rf, periods_per_year=periods), sortino_expected)


def test_degenerate_return_series_match_strategy_lab(qs):
    empty = pd.Series(dtype=float)
    constant = pd.Series([0.01, 0.01, 0.01, 0.01])
    positive = pd.Series(np.linspace(0.001, 0.02, 30))
    with_nan = _returns(3)
    with_nan.iloc[4] = np.nan
    for series in (empty, constant, positive, with_nan):
        _assert_close(sharpe(series), qs.sharpe(series))
        _assert_close(sortino(series), qs.sortino(series))
        _assert_close(
            deflated_sharpe_from_returns(series, 8), qs.deflated_sharpe_from_returns(series, 8)
        )


@pytest.mark.parametrize("seed", [2, 9])
@pytest.mark.parametrize("periods", [252, 12])
def test_calmar_matches_strategy_lab(qs, seed, periods):
    equity = _equity(_returns(seed, n=400))
    _assert_close(
        calmar(equity, periods_per_year=periods), qs.calmar(equity, periods_per_year=periods)
    )
    _assert_close(cagr(equity, periods_per_year=periods), qs.cagr(equity, periods_per_year=periods))
    _assert_close(max_drawdown(equity), qs.max_drawdown(equity))
    pd.testing.assert_series_equal(to_returns(equity), qs.to_returns(equity))


def test_calmar_edges_match_strategy_lab(qs):
    rising = pd.Series(np.linspace(10, 20, 40))
    empty = pd.Series(dtype=float)
    flat = pd.Series([5.0, 5.0, 5.0, 5.0])
    nonpositive = pd.Series([0.0, 1.0, 1.2])
    for equity in (rising, empty, flat, nonpositive):
        _assert_close(calmar(equity), qs.calmar(equity))
        _assert_close(max_drawdown(equity), qs.max_drawdown(equity))


def test_calmar_hand_formula():
    equity = pd.Series([100.0, 110.0, 90.0, 120.0])
    # 4 points, 252 periods/year -> n_years = 4/252
    n_years = 4 / 252
    growth = (120.0 / 100.0) ** (1.0 / n_years) - 1.0
    # peak 100, 110, 110, 120 -> drawdowns 0, 0, 90/110-1, 0; max dd = 90/110-1
    mdd = abs(90.0 / 110.0 - 1.0)
    _assert_close(calmar(equity), growth / mdd)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"observed_sharpe_pp": 0.05, "n_trials": 1, "n_obs": 250, "skew": 0.0, "kurt": 3.0},
        {"observed_sharpe_pp": 0.08, "n_trials": 20, "n_obs": 500, "skew": -0.4, "kurt": 4.5},
        {"observed_sharpe_pp": 0.02, "n_trials": 100, "n_obs": 80, "skew": 0.3, "kurt": 6.0},
        {
            "observed_sharpe_pp": 0.04,
            "n_trials": 5,
            "n_obs": 200,
            "skew": 0.1,
            "kurt": 3.2,
            "sr_benchmark": 0.01,
        },
        {"observed_sharpe_pp": 0.0, "n_trials": 0, "n_obs": 250},
        {"observed_sharpe_pp": 0.1, "n_trials": 4, "n_obs": 9},
    ],
)
def test_deflated_sharpe_matches_strategy_lab(qs, kwargs):
    _assert_close(deflated_sharpe_ratio(**kwargs), qs.deflated_sharpe_ratio(**kwargs))


@pytest.mark.parametrize("n_trials", [1, 3, 25])
def test_deflated_sharpe_from_returns_matches_strategy_lab(qs, n_trials):
    returns = _returns(11, n=180, loc=0.0008, scale=0.012)
    returns.iloc[10] = np.nan
    _assert_close(
        deflated_sharpe_from_returns(returns, n_trials),
        qs.deflated_sharpe_from_returns(returns, n_trials),
    )


def test_pbo_matches_strategy_lab(qs):
    rng = np.random.default_rng(4)
    n = 180
    panel = {
        "alpha": pd.Series(rng.normal(0.001, 0.01, n)),
        "beta": pd.Series(rng.normal(0.0, 0.01, n)),
        "gamma": pd.Series(rng.normal(-0.0005, 0.012, n)),
    }
    panel["beta"].iloc[5] = np.nan
    _assert_close(compute_pbo(panel, n_folds=6), qs.compute_pbo(panel, n_folds=6))
    _assert_close(
        compute_pbo(panel, n_folds=4, periods_per_year=365),
        qs.compute_pbo(panel, n_folds=4, periods_per_year=365),
    )
    one = {"alpha": panel["alpha"]}
    _assert_close(compute_pbo(one), qs.compute_pbo(one))
    short = {name: series.iloc[:30] for name, series in panel.items()}
    _assert_close(compute_pbo(short, n_folds=6), qs.compute_pbo(short, n_folds=6))


def test_ported_names_exist_on_the_oracle(qs):
    for name in _PORTED:
        assert callable(getattr(qs, name))
