"""Chow / CUSUM / sup-F break tests (no ruptures)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from py_recipes import chow_test, cusum_test, sup_f_test
from py_recipes.steps.breakpoint_dummies import _detect_breakpoints_native

DATA = "_md/__data/european_gas_demand_weather_data.csv"


def _step_series(n=120, k=60, jump=5.0, seed=1):
    rng = np.random.default_rng(seed)
    return np.r_[np.zeros(k), np.full(n - k, jump)] + rng.normal(0, 1, n)


def test_chow_known_break_and_no_break():
    y = _step_series()
    assert chow_test(y, break_index=60)["p_value"] < 1e-6
    flat = np.random.default_rng(2).normal(0, 1, 120)
    assert chow_test(flat, break_index=60)["p_value"] > 0.05


def test_chow_matches_hand_computation():
    y = np.array([1.0, 2, 3, 10, 11, 12, 1.5, 2.5])
    r = chow_test(y, break_index=4)
    ssr = lambda v: float(((v - v.mean()) ** 2).sum())
    exp = ((ssr(y) - ssr(y[:4]) - ssr(y[4:])) / 1) / ((ssr(y[:4]) + ssr(y[4:])) / 6)
    assert np.isclose(r["statistic"], exp)


def test_supf_locates_break():
    r = sup_f_test(_step_series(), n_boot=99)
    assert abs(r["break_index"] - 60) <= 3 and r["p_value"] < 0.05


def test_cusum_detects_slope_change_only_when_present():
    rng = np.random.default_rng(3)
    x = np.arange(200.0)
    y = np.where(x < 100, 0.5 * x, 50 - 0.5 * (x - 100)) + rng.normal(0, 1, 200)
    assert cusum_test(y, x)["p_value"] < 0.05
    y2 = 0.5 * x + rng.normal(0, 1, 200)
    assert cusum_test(y2, x)["p_value"] > 0.05


def test_breakpoint_dummies_supf_method_without_ruptures():
    idx = _detect_breakpoints_native(_step_series(), method="supf", min_segment_size=10)
    assert len(idx) == 1 and abs(idx[0] - 60) <= 3


def test_supf_locates_known_level_shift_and_cusum_quiet_without_break():
    n, k = 200, 120
    rng = np.random.default_rng(11)
    y = np.r_[np.zeros(k), np.full(n - k, 4.0)] + rng.normal(0, 1, n)
    r = sup_f_test(y, n_boot=99)
    assert abs(r["break_index"] - k) <= 5 and r["p_value"] < 0.05
    x = np.arange(float(n))
    quiet = 1.0 + 0.3 * x + np.random.default_rng(12).normal(0, 1, n)
    assert cusum_test(quiet, x)["p_value"] > 0.05


def test_real_data_wti_volatility_regime_shift_april_2020():
    commodities = Path("_md/__data/all_commodities_futures_collection.csv")
    if not commodities.is_file():
        pytest.skip("gitignored commodities series is not in this checkout")
    d = pd.read_csv(commodities, parse_dates=["date"])
    w = d[d.commodity == "Crude Oil"].sort_values("date").set_index("date").close
    vol = w.diff().dropna().abs()["2018":"2022"]  # daily absolute price change
    k = int(vol.index.get_loc(vol.index[vol.index >= "2020-04-20"][0]))
    ch = chow_test(vol.to_numpy(), break_index=k)
    # Observed: 1259 obs, break_index 577, F=24.79, p=7.3e-07; mean |dP| 0.94 before vs 1.62 after.
    assert ch["p_value"] < 0.01
    assert vol.iloc[k:].mean() > vol.iloc[:k].mean()
