"""
LightGBM / CatBoost residual-booster engines for arima_boost (manual and auto ARIMA).

Real fits on a seeded daily series with exogenous predictors; no mocks.
"""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import arima_boost
from py_parsnip.engine_registry import get_engine

lightgbm = pytest.importorskip("lightgbm")
catboost = pytest.importorskip("catboost")

ENGINES = [
    "hybrid_arima_lightgbm",
    "hybrid_arima_catboost",
    "hybrid_auto_arima_lightgbm",
    "hybrid_auto_arima_catboost",
]
BOOSTER_CLASS = {
    "lightgbm": lightgbm.LGBMRegressor,
    "catboost": catboost.CatBoostRegressor,
}


def _needs_pmdarima(engine):
    if "auto_arima" in engine:
        pytest.importorskip("pmdarima")


@pytest.fixture(scope="module")
def series():
    rng = np.random.default_rng(123)
    n = 200
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    x1 = rng.normal(0, 1, n)
    x2 = rng.uniform(-2, 2, n)
    t = np.arange(n)
    y = 50 + 0.1 * t + 5 * np.sin(2 * np.pi * t / 7) + 3 * x1 + 4 * np.where(x2 > 0, x2**2, 0)
    y = y + rng.normal(0, 1, n)
    df = pd.DataFrame({"date": dates, "x1": x1, "x2": x2, "y": y})
    return df.iloc[:170].reset_index(drop=True), df.iloc[170:].reset_index(drop=True)


def _spec(engine):
    return arima_boost(
        non_seasonal_ar=1,
        non_seasonal_differences=1,
        non_seasonal_ma=0,
        trees=60,
        tree_depth=3,
        learn_rate=0.1,
        min_n=5,
        engine=engine,
    )


@pytest.mark.parametrize("engine", ENGINES)
def test_engine_registered(engine):
    eng = get_engine("arima_boost", engine)
    assert hasattr(eng, "fit_raw") and hasattr(eng, "predict_raw")


@pytest.mark.parametrize("engine", ENGINES)
def test_fit_predict_rows_and_booster_type(engine, series):
    _needs_pmdarima(engine)
    train, test = series
    fit = _spec(engine).fit(train, "y ~ date + x1 + x2")

    booster = engine.rsplit("_", 1)[1]
    assert fit.fit_data["booster"] == booster
    assert isinstance(fit.fit_data["booster_model"], BOOSTER_CLASS[booster])
    assert fit.fit_data["engine"] == engine
    # Stage-2 fit is non-trivial: booster correction is not identically zero
    assert np.std(fit.fit_data["xgb_fitted"]) > 0
    assert len(fit.fit_data["fitted"]) == len(train)

    preds = fit.predict(test)
    assert len(preds) == len(test)
    assert ".pred" in preds.columns
    assert np.isfinite(preds[".pred"].to_numpy()).all()

    ci = fit.predict(test, type="conf_int")
    assert len(ci) == len(test)
    assert {".pred", ".pred_lower", ".pred_upper"}.issubset(ci.columns)
    assert (ci[".pred_lower"] <= ci[".pred_upper"]).all()


@pytest.mark.parametrize("engine", ENGINES)
def test_extract_outputs_three_frames(engine, series):
    _needs_pmdarima(engine)
    train, test = series
    fit = _spec(engine).fit(train, "y ~ date + x1 + x2").evaluate(test)
    outputs, coefs, stats = fit.extract_outputs()

    for frame in (outputs, coefs, stats):
        assert isinstance(frame, pd.DataFrame)
        assert len(frame) > 0
    assert {"actuals", "fitted", "forecast", "residuals", "split"}.issubset(outputs.columns)
    assert set(outputs["split"]) >= {"train", "test"}
    assert (outputs["split"] == "test").sum() == len(test)

    prefix = "lgbm" if engine.endswith("lightgbm") else "catboost"
    assert f"{prefix}_fitted" in outputs.columns
    assert "xgb_fitted" not in outputs.columns
    metrics = set(stats["metric"].astype(str))
    assert not any(m.startswith("xgb_") for m in metrics)
    assert any(m.startswith(f"{prefix}_") for m in metrics)
    assert stats.loc[stats["metric"] == "engine", "value"].tolist() == [engine]
    assert {"rmse", "mae"}.issubset(metrics)


def test_lightgbm_and_catboost_differ_from_xgboost(series):
    train, test = series
    preds = {
        e: _spec(e).fit(train, "y ~ date + x1 + x2").predict(test)[".pred"].to_numpy()
        for e in ["hybrid_arima_xgboost", "hybrid_arima_lightgbm", "hybrid_arima_catboost"]
    }
    assert not np.allclose(preds["hybrid_arima_xgboost"], preds["hybrid_arima_lightgbm"])
    assert not np.allclose(preds["hybrid_arima_xgboost"], preds["hybrid_arima_catboost"])
    # All three share the same ARIMA stage, so forecasts stay in the same ballpark
    for p in preds.values():
        assert np.all(np.abs(p - test["y"].to_numpy()) < 50)


def test_param_mapping_lightgbm(series):
    train, _ = series
    spec = arima_boost(
        non_seasonal_ar=1,
        trees=40,
        tree_depth=2,
        learn_rate=0.05,
        min_n=7,
        loss_reduction=0.1,
        sample_size=0.8,
        mtry=0.9,
        engine="hybrid_arima_lightgbm",
    )
    fit = spec.fit(train, "y ~ date + x1 + x2")
    params = fit.fit_data["booster_model"].get_params()
    assert params["n_estimators"] == 40
    assert params["max_depth"] == 2
    assert params["learning_rate"] == 0.05
    assert params["min_child_samples"] == 7
    assert params["min_split_gain"] == 0.1
    assert params["subsample"] == 0.8 and params["subsample_freq"] == 1
    assert params["colsample_bytree"] == 0.9


def test_param_mapping_catboost(series):
    train, _ = series
    spec = arima_boost(
        non_seasonal_ar=1,
        trees=40,
        tree_depth=2,
        learn_rate=0.05,
        min_n=7,
        sample_size=0.8,
        mtry=0.9,
        engine="hybrid_arima_catboost",
    )
    fit = spec.fit(train, "y ~ date + x1 + x2")
    params = fit.fit_data["booster_model"].get_params()
    assert params["iterations"] == 40
    assert params["depth"] == 2
    assert params["learning_rate"] == 0.05
    assert params["min_data_in_leaf"] == 7
    assert params["subsample"] == 0.8
    assert params["rsm"] == 0.9
    assert params["allow_writing_files"] is False


@pytest.mark.parametrize("engine", ["hybrid_arima_lightgbm", "hybrid_auto_arima_catboost"])
def test_workflow_fit_and_predict(engine, series):
    _needs_pmdarima(engine)
    from py_workflows import workflow

    train, test = series
    wf = workflow().add_formula("y ~ date + x1 + x2").add_model(_spec(engine))
    wf_fit = wf.fit(train)
    preds = wf_fit.predict(test)
    assert len(preds) == len(test)
    assert np.isfinite(preds[".pred"].to_numpy()).all()
