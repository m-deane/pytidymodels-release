"""Holdout feature selection for the five dashboard regression models.

Recipes use ``y ~ .`` so a dropped predictor does not break mold. Supervised
steps see the training outcome only. ``arima_boost`` is raw-path: ``fit_raw``
expands that formula against the baked frame, so the booster's exogenous
columns are the columns selection kept.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from py_parsnip.models.arima_boost import arima_boost
from py_parsnip.models.boost_tree import boost_tree
from py_parsnip.models.gam_boost import gam_boost
from py_parsnip.models.linear_reg import linear_reg
from py_parsnip.models.lm_boost import lm_boost
from py_recipes import recipe
from py_rsample import initial_time_split
from py_workflows.workflow import Workflow
from py_yardstick.metrics import mae, r_squared, rmse


def _frame(n=220, n_noise=6, seed=0):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    decoy = 0.85 * x1 + 0.05 * rng.normal(size=n)
    noise = {f"n{i}": rng.normal(size=n) for i in range(n_noise)}
    y = 2.0 * x1 + 0.2 * rng.normal(size=n)
    return pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "y": y,
            "x1": x1,
            "decoy": decoy,
            **noise,
        }
    )


def _split(df):
    split = initial_time_split(df, prop=0.8, date_column="date")
    return split.training(), split.testing()


def _model(name):
    if name == "linear_reg":
        return linear_reg(engine="sklearn")
    if name == "boost_tree":
        pytest.importorskip("xgboost")
        return boost_tree(trees=25, tree_depth=2, learn_rate=0.1, seed=0, engine="xgboost")
    if name == "lm_boost":
        pytest.importorskip("xgboost")
        return lm_boost(
            trees=20,
            tree_depth=2,
            learn_rate=0.1,
            penalty=0.1,
            mixture=0.0,
            engine="hybrid_lm_xgboost",
        )
    if name == "gam_boost":
        pytest.importorskip("xgboost")
        pytest.importorskip("pygam")
        return gam_boost(
            trees=15,
            tree_depth=2,
            learn_rate=0.1,
            n_splines=4,
            select_features=False,
            engine="hybrid_gam_xgboost",
        )
    if name == "arima_boost":
        pytest.importorskip("xgboost")
        return arima_boost(
            seasonal_period=7,
            non_seasonal_ar=1,
            trees=15,
            tree_depth=2,
            learn_rate=0.1,
            engine="hybrid_arima_xgboost",
        )
    raise AssertionError(name)


MODELS = ["linear_reg", "boost_tree", "lm_boost", "gam_boost", "arima_boost"]


def _fit(model, rec, train):
    return Workflow().add_recipe(rec).add_model(model).fit(train)


def _predictors(baked):
    return [
        col
        for col in baked.columns
        if col not in ("y", "date") and not pd.api.types.is_datetime64_any_dtype(baked[col])
    ]


def _score(fit, test):
    preds = fit.predict(test)
    assert ".pred" in preds.columns
    assert len(preds) == len(test)
    estimate = preds[".pred"].to_numpy()
    assert np.isfinite(estimate).all()
    truth = test["y"]
    return {
        "rmse": float(rmse(truth, estimate)["value"].iloc[0]),
        "mae": float(mae(truth, estimate)["value"].iloc[0]),
        "r_squared": float(r_squared(truth, estimate)["value"].iloc[0]),
    }


def _corr_recipe(train):
    return (
        recipe("y ~ .", train)
        .step_normalize()
        .step_select_corr("y", threshold=0.3, method="outcome")
    )


def _plain_recipe(train):
    return recipe("y ~ .", train).step_normalize()


def _pvalue_recipe(train):
    return (
        recipe("y ~ .", train)
        .step_normalize()
        .step_pvalue(outcome="y", threshold=0.05, fdr_method="by")
    )


@pytest.mark.parametrize("name", MODELS)
def test_outcome_corr_keeps_signal_and_holdout(name):
    df = _frame()
    train, test = _split(df)
    selected = _fit(_model(name), _corr_recipe(train), train)
    baked = selected.pre.bake(train)
    kept = _predictors(baked)
    assert "x1" in kept
    assert "n0" not in kept
    assert "date" not in kept

    plain = _fit(_model(name), _plain_recipe(train), train)
    selected_score = _score(selected, test)
    plain_score = _score(plain, test)
    assert selected_score["rmse"] <= plain_score["rmse"] * 1.10
    assert selected_score["r_squared"] > 0.5


@pytest.mark.parametrize("name", MODELS)
def test_pvalue_keeps_signal_on_training_rows_only(name):
    df = _frame(seed=1)
    train, test = _split(df)
    fit = _fit(_model(name), _pvalue_recipe(train), train)
    kept = _predictors(fit.pre.bake(train))
    assert "x1" in kept
    score = _score(fit, test)
    assert score["rmse"] > 0
    # Prep saw the training outcome. The test frame is not part of that bake.
    assert len(fit.pre.bake(train)) == len(train)


def test_arima_boost_exog_is_the_baked_selection():
    pytest.importorskip("xgboost")
    df = _frame(n=160, seed=2)
    train, test = _split(df)
    fit = _fit(_model("arima_boost"), _corr_recipe(train), train)
    exog = list(fit.fit.fit_data["exog_vars"])
    baked_predictors = _predictors(fit.pre.bake(train))
    assert exog == baked_predictors
    assert "x1" in exog
    assert "n0" not in exog
    _score(fit, test)


def test_permutation_selection_fits_linear_reg():
    from sklearn.ensemble import RandomForestRegressor

    df = _frame(n=120, n_noise=3, seed=3)
    train, test = _split(df)
    selector = RandomForestRegressor(n_estimators=8, random_state=0, n_jobs=1)
    rec = recipe("y ~ .", train).step_select_permutation(
        outcome="y",
        model=selector,
        top_n=3,
        n_repeats=2,
        cv_folds=2,
        cv_type="timeseries",
        random_state=0,
        n_jobs=1,
    )
    fit = _fit(linear_reg(engine="sklearn"), rec, train)
    kept = _predictors(fit.pre.bake(train))
    assert "x1" in kept
    assert len(kept) <= 3
    _score(fit, test)


def test_select_for_model_rejects_linear_reg_spec_on_tree_path():
    df = _frame(n=80, n_noise=2, seed=4)
    rec = recipe("y ~ .", df).step_select_for_model(
        outcome="y",
        model_type="boost_tree",
        estimator=linear_reg(engine="sklearn"),
        top_n=2,
    )
    with pytest.raises(ValueError, match="cannot coerce"):
        rec.prep(df)


def test_select_for_model_accepts_boost_tree_spec():
    df = _frame(n=80, n_noise=2, seed=4)
    rec = recipe("y ~ .", df).step_select_for_model(
        outcome="y",
        model_type="boost_tree",
        estimator=boost_tree(trees=10, tree_depth=2, engine="xgboost"),
        top_n=2,
    )
    prepared = rec.prep(df)
    baked = prepared.bake(df)
    assert "x1" in baked.columns
    assert "y" in baked.columns
