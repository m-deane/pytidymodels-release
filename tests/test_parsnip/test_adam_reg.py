"""Tests for adam_reg (ADAM: joint ETS + ARIMA + regression state-space model)."""

import sys

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.skipif(sys.version_info < (3, 11), reason="smooth requires Python >= 3.11")

pytest.importorskip("smooth")

from py_parsnip import adam_reg  # noqa: E402
from py_parsnip.engine_registry import get_engine  # noqa: E402
from py_workflows import workflow  # noqa: E402


@pytest.fixture(scope="module")
def monthly_series():
    rng = np.random.default_rng(42)
    n = 120
    dates = pd.date_range("2012-01-01", periods=n, freq="MS")
    t = np.arange(n)
    x1 = rng.normal(0.0, 1.0, n)
    y = 100 + 0.4 * t + 8 * np.sin(2 * np.pi * t / 12) + 2.5 * x1 + rng.normal(0, 1.5, n)
    return pd.DataFrame({"date": dates, "y": y, "x1": x1})


@pytest.fixture(scope="module")
def fitted_workflow(monthly_series):
    train = monthly_series.iloc[:108]
    spec = adam_reg(distribution="laplace", orders={"ar": 1, "i": 0, "ma": 0})
    wf = workflow().add_formula("y ~ x1").add_model(spec)
    return wf.fit(train)


def test_spec_creation_defaults():
    spec = adam_reg()
    assert spec.model_type == "adam_reg"
    assert spec.engine == "smooth"
    assert spec.mode == "regression"
    assert spec.args["model"] == "ZZZ"
    assert "distribution" not in spec.args
    assert "orders" not in spec.args


def test_spec_component_and_distribution_mapping():
    spec = adam_reg(
        error="additive",
        trend="damped_additive",
        season="multiplicative",
        distribution="inverse_gaussian",
        orders=(1, 1, 2),
    )
    assert spec.args["model"] == "AAdM"
    assert spec.args["distribution"] == "dinvgauss"
    assert spec.args["orders"] == {"ar": 1, "i": 1, "ma": 2}


def test_spec_rejects_unknown_values():
    with pytest.raises(ValueError, match="distribution"):
        adam_reg(distribution="poisson")
    with pytest.raises(ValueError, match="trend"):
        adam_reg(trend="quadratic")
    with pytest.raises(ValueError, match="orders"):
        adam_reg(orders=(1, 2))


def test_engine_is_registered():
    engine = get_engine("adam_reg", "smooth")
    assert engine is not None
    assert hasattr(engine, "fit_raw")
    assert hasattr(engine, "predict_raw")


def test_engine_rejects_standard_path():
    engine = get_engine("adam_reg", "smooth")
    with pytest.raises(NotImplementedError):
        engine.fit(adam_reg(), None)
    with pytest.raises(NotImplementedError):
        engine.predict(None, None, "numeric")


def test_raw_path_fit_produces_real_states(fitted_workflow):
    fit_data = fitted_workflow.fit.fit_data
    assert fit_data["nobs"] == 108
    assert len(fit_data["fitted"]) == 108
    assert np.isfinite(fit_data["fitted"]).all()
    # Fitted values must actually track the series, not be a constant.
    corr = np.corrcoef(fit_data["y_train"], fit_data["fitted"])[0, 1]
    assert corr > 0.9
    assert np.std(fit_data["fitted"]) > 0


def test_ets_and_arima_selection_round_trips(fitted_workflow):
    fit_data = fitted_workflow.fit.fit_data
    name = fit_data["model_name"]
    # ADAM reports the jointly-selected structure in its model name.
    assert "ARIMA(1,0,0)" in name, name
    assert "ETS" in name, name
    assert fit_data["error_type"] in ("A", "M")
    assert len(fit_data["model_type"]) in (3, 4)
    assert fit_data["orders"]["ar"][0] == 1
    assert fit_data["lags"] == [12]


def test_non_normal_distribution_is_honoured(monthly_series):
    train = monthly_series.iloc[:108]
    wf_laplace = (
        workflow()
        .add_formula("y ~ x1")
        .add_model(adam_reg(error="additive", trend="none", season="none", distribution="laplace"))
        .fit(train)
    )
    wf_normal = (
        workflow()
        .add_formula("y ~ x1")
        .add_model(adam_reg(error="additive", trend="none", season="none", distribution="normal"))
        .fit(train)
    )

    assert wf_laplace.fit.fit_data["distribution"] == "dlaplace"
    assert wf_normal.fit.fit_data["distribution"] == "dnorm"

    # The distribution changes the likelihood, so it must change the fit --
    # proving it is not silently ignored.
    ll_laplace = wf_laplace.fit.fit_data["model"].loglik
    ll_normal = wf_normal.fit.fit_data["model"].loglik
    assert ll_laplace != ll_normal

    lap_coefs = wf_laplace.fit.fit_data["coef_values"]
    norm_coefs = wf_normal.fit.fit_data["coef_values"]
    assert not np.allclose(lap_coefs, norm_coefs)


def test_predict_numeric(fitted_workflow, monthly_series):
    future = monthly_series.iloc[108:]
    preds = fitted_workflow.predict(future)
    assert ".pred" in preds.columns
    assert len(preds) == len(future)
    assert np.isfinite(preds[".pred"]).all()
    # Forecasts must be in the neighbourhood of the held-out truth.
    assert np.corrcoef(preds[".pred"], future["y"].to_numpy())[0, 1] > 0.5


def test_predict_conf_int(fitted_workflow, monthly_series):
    future = monthly_series.iloc[108:]
    preds = fitted_workflow.fit.predict(future, type="conf_int", alpha=0.05)
    for col in (".pred", ".pred_lower", ".pred_upper"):
        assert col in preds.columns
    assert np.isfinite(preds[".pred_lower"]).all()
    assert np.isfinite(preds[".pred_upper"]).all()
    assert (preds[".pred_lower"] < preds[".pred"]).all()
    assert (preds[".pred_upper"] > preds[".pred"]).all()


def test_conf_int_width_reflects_distribution(monthly_series):
    """Intervals come from ADAM under the chosen distribution, not a shared Normal."""
    train, future = monthly_series.iloc[:108], monthly_series.iloc[108:]
    widths = {}
    for dist in ("normal", "laplace"):
        wf = (
            workflow()
            .add_formula("y ~ x1")
            .add_model(adam_reg(error="additive", trend="none", season="none", distribution=dist))
            .fit(train)
        )
        p = wf.fit.predict(future, type="conf_int", alpha=0.05)
        widths[dist] = float((p[".pred_upper"] - p[".pred_lower"]).mean())
    assert widths["normal"] > 0 and widths["laplace"] > 0
    assert widths["normal"] != widths["laplace"]


def test_conf_int_alpha_widens_interval(fitted_workflow, monthly_series):
    future = monthly_series.iloc[108:]
    narrow = fitted_workflow.fit.predict(future, type="conf_int", alpha=0.2)
    wide = fitted_workflow.fit.predict(future, type="conf_int", alpha=0.01)
    assert (
        (wide[".pred_upper"] - wide[".pred_lower"])
        > (narrow[".pred_upper"] - narrow[".pred_lower"])
    ).all()


def test_predict_requires_exog_and_date(fitted_workflow, monthly_series):
    future = monthly_series.iloc[108:]
    with pytest.raises(ValueError, match="x1"):
        fitted_workflow.predict(future.drop(columns=["x1"]))
    with pytest.raises(ValueError, match="date"):
        fitted_workflow.predict(future.drop(columns=["date"]))


def test_extract_outputs_three_frame_coherence(fitted_workflow):
    outputs, coefficients, stats = fitted_workflow.fit.extract_outputs()

    assert set(["date", "actuals", "fitted", "forecast", "residuals", "split"]).issubset(
        outputs.columns
    )
    assert len(outputs) == 108
    train_rows = outputs[outputs["split"] == "train"]
    np.testing.assert_allclose(
        train_rows["residuals"].to_numpy(),
        train_rows["actuals"].to_numpy() - train_rows["fitted"].to_numpy(),
        atol=1e-8,
    )

    assert {"term", "estimate", "component"}.issubset(coefficients.columns)
    assert len(coefficients) > 0
    terms = set(coefficients["term"])
    assert "alpha" in terms, terms
    assert "x1" in terms, terms
    assert (coefficients["component"] == "arima_order").any()
    assert np.isfinite(coefficients["estimate"].astype(float)).all()

    assert {"metric", "value", "split"}.issubset(stats.columns)
    metrics = dict(zip(stats["metric"], stats["value"]))
    for key in ("rmse", "mae", "r_squared", "aicc", "aic", "bic", "loglik"):
        assert key in metrics, metrics.keys()
    assert metrics["rmse"] > 0
    assert metrics["r_squared"] <= 1.0

    # stats must agree with outputs -- the three frames describe the same fit.
    resid = train_rows["residuals"].to_numpy()
    assert metrics["rmse"] == pytest.approx(float(np.sqrt(np.mean(resid**2))), rel=1e-8)
    assert metrics["mae"] == pytest.approx(float(np.mean(np.abs(resid))), rel=1e-8)


def test_seasonal_period_engine_arg(monthly_series):
    train = monthly_series.iloc[:108]
    spec = adam_reg(error="additive", trend="none", season="additive").set_engine(
        "smooth", seasonal_period=4
    )
    fit = workflow().add_formula("y ~ x1").add_model(spec).fit(train)
    assert fit.fit.fit_data["lags"] == [4]
