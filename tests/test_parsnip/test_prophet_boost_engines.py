"""
LightGBM / CatBoost residual-booster engines for prophet_boost.

Real Prophet + booster fits on a seeded daily series with exogenous predictors.
"""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("prophet")
lightgbm = pytest.importorskip("lightgbm")
catboost = pytest.importorskip("catboost")

from py_parsnip import prophet_boost  # noqa: E402
from py_parsnip.engine_registry import get_engine  # noqa: E402

ENGINES = ["hybrid_prophet_lightgbm", "hybrid_prophet_catboost"]
BOOSTER_CLASS = {
    "lightgbm": lightgbm.LGBMRegressor,
    "catboost": catboost.CatBoostRegressor,
}


@pytest.fixture(scope="module")
def series():
    rng = np.random.default_rng(7)
    n = 200
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    x1 = rng.normal(0, 1, n)
    x2 = rng.uniform(-2, 2, n)
    t = np.arange(n)
    y = 100 + 0.2 * t + 6 * np.sin(2 * np.pi * t / 7) + 3 * x1 + 5 * np.abs(x2)
    y = y + rng.normal(0, 1, n)
    df = pd.DataFrame({"date": dates, "x1": x1, "x2": x2, "y": y})
    return df.iloc[:170].reset_index(drop=True), df.iloc[170:].reset_index(drop=True)


def _spec(engine):
    return prophet_boost(trees=60, tree_depth=3, learn_rate=0.1, min_n=5, engine=engine)


@pytest.mark.parametrize("engine", ENGINES)
def test_engine_registered(engine):
    eng = get_engine("prophet_boost", engine)
    assert hasattr(eng, "fit_raw") and hasattr(eng, "predict_raw")


@pytest.mark.parametrize("engine", ENGINES)
def test_fit_predict_rows_and_booster_type(engine, series):
    train, test = series
    fit = _spec(engine).fit(train, "y ~ date + x1 + x2")

    booster = engine.rsplit("_", 1)[1]
    assert fit.fit_data["booster"] == booster
    assert isinstance(fit.fit_data["booster_model"], BOOSTER_CLASS[booster])
    assert fit.fit_data["use_exog"] is True
    assert np.std(fit.fit_data["xgb_fitted"]) > 0
    assert len(fit.fit_data["fitted"]) == len(train)

    preds = fit.predict(test)
    assert len(preds) == len(test)
    assert np.isfinite(preds[".pred"].to_numpy()).all()
    # exogenous signal (|x2|) is captured: forecast error well below the |x2| amplitude
    mae = np.mean(np.abs(preds[".pred"].to_numpy() - test["y"].to_numpy()))
    assert mae < 10

    ci = fit.predict(test, type="conf_int")
    assert len(ci) == len(test)
    assert (ci[".pred_lower"] <= ci[".pred_upper"]).all()


@pytest.mark.parametrize("engine", ENGINES)
def test_extract_outputs_three_frames(engine, series):
    train, test = series
    fit = _spec(engine).fit(train, "y ~ date + x1 + x2").evaluate(test)
    outputs, coefs, stats = fit.extract_outputs()

    for frame in (outputs, coefs, stats):
        assert isinstance(frame, pd.DataFrame)
        assert len(frame) > 0
    assert set(outputs["split"]) >= {"train", "test"}
    assert (outputs["split"] == "test").sum() == len(test)

    prefix = "lgbm" if engine.endswith("lightgbm") else "catboost"
    assert f"{prefix}_fitted" in outputs.columns
    assert not any(str(v).startswith("xgb_") for v in coefs["variable"])
    assert any(str(v).startswith(f"{prefix}_") for v in coefs["variable"])
    metrics = set(stats["metric"].astype(str))
    assert not any(m.startswith("xgb_") for m in metrics)
    assert stats.loc[stats["metric"] == "engine", "value"].tolist() == [engine]


def test_no_exog_fallback_warns(series):
    train, test = series
    with pytest.warns(UserWarning, match="cyclical time features"):
        fit = _spec("hybrid_prophet_lightgbm").fit(train[["date", "y"]], "y ~ date")
    preds = fit.predict(test[["date"]])
    assert len(preds) == len(test)
