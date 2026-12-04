"""hybrid_model routes: prophet_reg / auto-ARIMA model1 with LightGBM / CatBoost model2.

Real data: statsmodels' bundled US macrodata (quarterly), no synthetic series.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("prophet")
sm = pytest.importorskip("statsmodels.api")

from py_parsnip import arima_reg, boost_tree, hybrid_model, prophet_reg  # noqa: E402

FORMULA = "y ~ x1 + x2 + date"


@pytest.fixture(scope="module")
def macro():
    d = sm.datasets.macrodata.load_pandas().data
    return pd.DataFrame(
        {
            "date": pd.period_range("1959Q1", periods=len(d), freq="Q").to_timestamp(),
            "y": d["realgdp"].values,
            "x1": d["realcons"].values,
            "x2": d["unemp"].values,
        }
    )


def _model1(kind):
    if kind == "prophet":
        return prophet_reg()
    pytest.importorskip("pmdarima")
    return arima_reg().set_engine("auto_arima")


def _model2(engine):
    pytest.importorskip(engine)
    return boost_tree(trees=30).set_engine(engine)


@pytest.mark.parametrize(
    "kind,engine",
    [("prophet", "lightgbm"), ("prophet", "catboost"), ("auto_arima", "lightgbm")],
)
def test_hybrid_route_fit_predict_outputs(macro, kind, engine):
    train, test = macro.iloc[:160], macro.iloc[160:]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = hybrid_model(model1=_model1(kind), model2=_model2(engine)).fit(train, FORMULA)
        pred = fit.predict(test)
        outputs, coefs, stats = fit.extract_outputs()

    assert len(pred) == len(test)
    assert ".pred" in pred.columns
    assert np.isfinite(pred[".pred"].to_numpy()).all()

    train_out = outputs[outputs["split"] == "train"]
    assert len(train_out) == len(train)
    assert np.isfinite(train_out["fitted"].to_numpy()).all()
    # Hybrid fit tracks the real series (residual boosting should not blow up).
    resid = train["y"].to_numpy() - train_out["fitted"].to_numpy()
    assert np.sqrt(np.mean(resid**2)) < 0.5 * train["y"].std()
    assert isinstance(coefs, pd.DataFrame) and isinstance(stats, pd.DataFrame)
