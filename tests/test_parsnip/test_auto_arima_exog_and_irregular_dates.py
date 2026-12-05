"""auto_arima exogenous predictors, differencing lead-in and irregular dates.

Real-use audit of the dashboard (clusters C11, C15, C16):

* pmdarima 2.x takes exogenous data as ``X``; the engine passed the removed
  ``exogenous`` keyword, pmdarima absorbed it into ``**kwargs`` and fitted with
  no predictors at all (``y = 5x`` gave a sigma2-only model).
* The first fitted value of a differenced model is a placeholder (0.0), which
  was stored, shown and scored as a real prediction.
* A date index with no inferable frequency (business days with holidays) made
  every out-of-sample ARIMA forecast raise "No supported index is available".
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import arima_reg, arima_boost

pytest.importorskip("pmdarima")


def _linear_frame(n=120, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    return pd.DataFrame(
        {
            "date": pd.date_range("2015-01-01", periods=n, freq="MS"),
            "x": x,
            "y": 5 * x + rng.normal(scale=0.5, size=n),
        }
    )


def _irregular_frame(n=260, seed=1):
    """Business days with holidays removed: pandas cannot infer a frequency."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=n + 12)
    dates = dates.delete([15, 40, 77, 120, 151, 190, 222, 240, 250, 255, 260, 265])[:n]
    assert pd.infer_freq(dates) is None
    return pd.DataFrame({"date": dates, "y": 100 + np.cumsum(rng.normal(size=n))})


def test_auto_arima_uses_exogenous_predictors():
    df = _linear_frame()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = arima_reg().set_engine("auto_arima").fit(df.iloc[:100], "y ~ x")

    assert fit.fit_data["model"].arima_res_.model.exog is not None
    coefs = fit.extract_outputs()[1].set_index("variable")["coefficient"]
    assert "x" in coefs.index
    assert coefs["x"] == pytest.approx(5.0, abs=0.3)

    preds = fit.predict(df.iloc[100:])[".pred"].to_numpy()
    rmse = float(np.sqrt(np.mean((preds - df["y"].iloc[100:].to_numpy()) ** 2)))
    assert rmse < 1.0  # noise sd is 0.5; a model without x is ~5


def test_arima_boost_auto_arima_stage_uses_exogenous_predictors():
    pytest.importorskip("xgboost")
    df = _linear_frame()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = (
            arima_boost(trees=10)
            .set_engine("hybrid_auto_arima_xgboost")
            .fit(df.iloc[:100], "y ~ x")
        )
    assert fit.fit_data["arima_model"].arima_res_.model.exog is not None


def test_differenced_lead_in_fitted_value_is_missing_not_zero():
    df = _irregular_frame()  # a random walk: auto_arima picks d=1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = arima_reg().set_engine("auto_arima").fit(df, "y ~ date")
    assert fit.fit_data["order"][1] >= 1
    fitted = np.asarray(fit.fit_data["fitted"], dtype=float)
    assert np.isnan(fitted[0])
    assert np.isfinite(fitted[1:]).all()

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # no "dropped rows" metric warning
        outputs, _, stats = fit.extract_outputs()
    assert pd.isna(outputs.loc[0, "fitted"])
    train = stats[stats["split"] == "train"].set_index("metric")["value"]
    actual = df["y"].to_numpy()[1:]
    expected_rmse = float(np.sqrt(np.mean((actual - fitted[1:]) ** 2)))
    assert float(train["rmse"]) == pytest.approx(expected_rmse)
    assert np.isfinite(float(train["durbin_watson"]))


@pytest.mark.parametrize("engine", ["auto_arima", "statsmodels"])
def test_forecast_on_dates_without_a_frequency(engine):
    df = _irregular_frame()
    train, test = df.iloc[:220], df.iloc[220:]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = arima_reg().set_engine(engine).fit(train, "y ~ date")
        preds = fit.predict(test)
        conf = fit.predict(test, type="conf_int")
        evaluated = fit.evaluate(test)

    assert len(preds) == len(test)
    assert np.isfinite(preds[".pred"]).all()
    assert list(pd.DatetimeIndex(preds.index)) == list(test["date"])
    assert np.isfinite(conf[[".pred_lower", ".pred_upper"]].to_numpy()).all()
    outputs = evaluated.extract_outputs()[0]
    assert (outputs["split"] == "test").sum() == len(test)
