"""Root-cause fixes found by the Feature Selection tab audit (2026-11).

- step_select_autocorr_filter prewhitens on statsmodels 0.15 (AutoReg has no
  ``old_names`` argument there, so every AR fit raised and the step silently
  used the raw series).
- step_h_stat accepts integer predictors (sklearn partial_dependence refuses
  integer columns).
- step_select_consensus_boruta does not call completed runs that confirmed no
  feature "failed".
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_recipes.steps.autocorr_filter import _fit_ar_residuals


def test_autocorr_prewhitening_fits_an_ar_model():
    rng = np.random.default_rng(0)
    e = rng.normal(size=200)
    s = np.empty(200)
    s[0] = e[0]
    for t in range(1, 200):
        s[t] = 0.8 * s[t - 1] + e[t]
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the "AR fitting failed" fallback warns
        resid = _fit_ar_residuals(s, None, 5)
    assert len(resid) < len(s)  # AR residuals drop the first p observations


def test_h_stat_accepts_integer_predictors():
    from py_recipes.steps.timeseries_transformations import StepHStat

    rng = np.random.default_rng(1)
    n = 120
    df = pd.DataFrame(
        {
            "a": rng.integers(0, 5, n),
            "b": rng.normal(size=n),
            "c": rng.integers(0, 3, n),
        }
    )
    df["y"] = df["a"] * df["b"] + rng.normal(scale=0.1, size=n)
    StepHStat(outcome="y", n_estimators=30).prep(df)  # raised "contains integer data" before


def test_consensus_boruta_empty_runs_are_not_failures(monkeypatch):
    from py_recipes.steps.ensemble_selection import StepSelectConsensusBoruta

    monkeypatch.setattr(StepSelectConsensusBoruta, "_run_boruta", lambda self, X, y, s: [])
    rng = np.random.default_rng(2)
    df = pd.DataFrame(rng.normal(size=(60, 3)), columns=["a", "b", "c"])
    df["y"] = rng.normal(size=60)
    step = StepSelectConsensusBoruta(outcome="y", n_runs=3)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        prepared = step.prep(df)
    messages = [str(w.message) for w in caught]
    assert not any("All Boruta runs failed" in m for m in messages)
    assert any("completed Boruta runs" in m for m in messages)
    assert prepared._selected_features == ["a"]


def test_vif_says_what_it_needs_when_it_keeps_everything():
    from py_recipes.steps.advanced_selection import StepVif

    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "y": [1.0, 2.0, 2.5]})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        StepVif(outcome="y").prep(df)
    messages = [str(w.message) for w in caught]
    assert any(
        "VIF needs at least 2 numeric columns and 2 complete rows; got 1 column(s)" in m
        for m in messages
    ), messages
