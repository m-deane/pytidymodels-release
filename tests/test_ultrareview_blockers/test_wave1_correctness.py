"""Regression fixtures for ultrareview Wave 1 release blockers.

Covers:
- REC-VIF: step_vif excludes formula outcome by default
- WF-LAG-PRED: predict() uses training history for lag recipes
- REC-SELECTOR: naomit / integer / cut accept selector callables
- TUNE-EMPTY: fit_resamples raises when every fold fails
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_recipes import all_numeric_predictors, all_nominal, recipe
from py_rsample import time_series_cv
from py_tune import fit_resamples
from py_workflows import workflow
from py_yardstick import metric_set, rmse


def test_step_vif_excludes_formula_outcome_without_explicit_outcome():
    """REC-VIF: target-correlated predictors must not be pruned by the outcome."""
    rng = np.random.default_rng(0)
    n = 80
    df = pd.DataFrame(
        {
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
        }
    )
    # x1 ≈ sales so VIF between them is huge; x2 is nearly independent.
    df["sales"] = 2.0 * df["x1"] + 0.05 * df["x2"] + rng.normal(scale=0.01, size=n)

    baked = recipe("sales ~ x1 + x2", data=df).step_vif(threshold=5.0).prep(df).bake(df)
    assert "x1" in baked.columns, "signal predictor dropped because outcome entered VIF"
    assert "x2" in baked.columns
    assert "sales" in baked.columns


def test_predict_uses_lag_training_history_like_evaluate():
    """WF-LAG-PRED: contiguous OOS predict must match evaluate row count."""
    dates = pd.date_range("2020-01-01", periods=30, freq="D")
    ts = pd.DataFrame(
        {
            "date": dates,
            "x": np.arange(30, dtype=float),
            "y": np.arange(30, dtype=float) * 1.5,
        }
    )
    train, test = ts.iloc[:20].copy(), ts.iloc[20:].copy()
    rec = recipe("y ~ x + date", data=train).step_lag(["x"], lags=[1]).step_naomit()
    fit = workflow().add_recipe(rec).add_model(linear_reg()).fit(train)

    preds = fit.predict(test)
    evaluated = fit.evaluate(test, outcome_col="y")
    outs, _, _ = evaluated.extract_outputs()
    n_test = int((outs["split"] == "test").sum()) if "split" in outs.columns else 0

    assert len(preds) == len(test)
    assert n_test == len(test)


def test_step_naomit_accepts_all_numeric_predictors_selector():
    """REC-SELECTOR: selector callables must resolve, not TypeError."""
    df = pd.DataFrame({"y": [1.0, 2.0, np.nan], "x1": [1.0, np.nan, 3.0]})
    baked = recipe("y ~ x1", data=df).step_naomit(all_numeric_predictors()).prep(df).bake(df)
    assert len(baked) == 2
    assert baked["x1"].isna().sum() == 0


def test_step_integer_and_cut_accept_selectors():
    from py_recipes.steps.categorical_extended import StepInteger
    from py_recipes.steps.discretization import StepCut

    d = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": ["x", "y", "x"], "y": [0.0, 1.0, 0.0]})
    d._recipe_outcome = "y"  # type: ignore[attr-defined]

    prepared_int = StepInteger(columns=all_nominal()).prep(d)
    assert "b" in prepared_int.columns

    prepared_cut = StepCut(
        columns=all_numeric_predictors(),
        breaks={"a": [0.5, 1.5, 2.5, 3.5]},
    ).prep(d)
    assert "a" in prepared_cut.columns


def test_fit_resamples_raises_when_all_folds_fail():
    """TUNE-EMPTY: empty metrics after total fold failure must not look successful."""

    class _Boom:
        def prep(self, data, training=True):
            raise RuntimeError("forced fold failure")

        def bake(self, data):
            return data

    dates = pd.date_range("2020-01-01", periods=40, freq="D")
    df = pd.DataFrame({"date": dates, "x1": np.arange(40.0), "y": np.arange(40.0)})
    # A recipe that always fails during prep via a bogus step is awkward; instead
    # force naomit(selector) BEFORE the selector fix would have failed — use an
    # intentionally broken recipe by adding a step that raises.
    rec = recipe("y ~ x1 + date", data=df)
    rec.steps.append(_Boom())
    wf = workflow().add_recipe(rec).add_model(linear_reg())
    cv = time_series_cv(df, date_column="date", initial=20, assess=5, slice_limit=2)

    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        with pytest.raises(RuntimeError, match="failed on all"):
            fit_resamples(wf, resamples=cv, metrics=metric_set(rmse))
