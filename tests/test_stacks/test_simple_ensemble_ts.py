"""Time-series-aware SimpleEnsemble (modeltime.ensemble ensemble_average /
ensemble_weighted parity): type="mean"|"median", scale_loadings, forecast(h),
residual-calibrated prediction intervals and refit(data).

All members are real fits on seeded synthetic data.
"""

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import arima_reg, exp_smoothing, linear_reg
from py_stacks import SimpleEnsemble
from py_workflows import workflow

warnings.filterwarnings("ignore", message="No frequency information")


@pytest.fixture(scope="module")
def series():
    rng = np.random.default_rng(42)
    n = 140
    t = np.arange(n)
    df = pd.DataFrame(
        {
            "date": pd.date_range("2021-01-01", periods=n, freq="D"),
            "x": rng.normal(0, 1, n),
        }
    )
    df["y"] = 20 + 0.05 * t + 1.5 * df["x"] + np.sin(t / 7 * 2 * np.pi) + rng.normal(0, 0.4, n)
    return df


@pytest.fixture(scope="module")
def splits(series):
    return series.iloc[:100].reset_index(drop=True), series.iloc[100:120].reset_index(drop=True)


@pytest.fixture(scope="module")
def ts_members(splits):
    train, _ = splits
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = (
            workflow()
            .add_formula("y ~ date")
            .add_model(arima_reg(non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=0))
            .fit(train)
        )
        b = workflow().add_formula("y ~ date").add_model(exp_smoothing(trend="additive")).fit(train)
    return {"arima": a, "ets": b}


@pytest.fixture(scope="module")
def reg_members(splits):
    train, _ = splits
    a = workflow().add_formula("y ~ x").add_model(linear_reg()).fit(train)
    b = workflow().add_formula("y ~ x + date").add_model(linear_reg()).fit(train)
    return {"lm_x": a, "lm_xd": b}


def _member_preds(models, data):
    return {k: m.predict(data)[".pred"].to_numpy() for k, m in models.items()}


# ---------------------------------------------------------------------------
# type= mean / median
# ---------------------------------------------------------------------------


def test_default_type_is_mean_and_exact(reg_members, splits):
    _, test = splits
    ens = SimpleEnsemble(models=reg_members, weights={"lm_x": 3.0, "lm_xd": 1.0})
    assert ens.type == "mean"
    assert ens.scale_loadings is True
    p = _member_preds(reg_members, test)
    expected = 0.75 * p["lm_x"] + 0.25 * p["lm_xd"]
    np.testing.assert_allclose(ens.predict(test)[".pred"].to_numpy(), expected)


def test_median_type(reg_members, ts_members, splits):
    _, test = splits
    models = {**reg_members, "arima": ts_members["arima"]}
    ens = SimpleEnsemble(models=models, type="median")
    p = _member_preds(models, test)
    expected = np.median(np.vstack(list(p.values())), axis=0)
    np.testing.assert_allclose(ens.predict(test)[".pred"].to_numpy(), expected)
    # median is unweighted -> reported weights are equal
    assert np.allclose(ens.get_model_weights()["weight"], 1 / 3)


def test_median_with_weights_raises(reg_members):
    with pytest.raises(ValueError, match="median.*weights"):
        SimpleEnsemble(models=reg_members, weights={"lm_x": 1.0, "lm_xd": 2.0}, type="median")


def test_invalid_type_raises(reg_members):
    with pytest.raises(ValueError, match="type must be"):
        SimpleEnsemble(models=reg_members, type="mode")


# ---------------------------------------------------------------------------
# scale_loadings
# ---------------------------------------------------------------------------


def test_scale_loadings_false_uses_raw_weights(reg_members, splits):
    _, test = splits
    ens = SimpleEnsemble(
        models=reg_members, weights={"lm_x": 0.6, "lm_xd": 0.6}, scale_loadings=False
    )
    assert ens.weights == {"lm_x": 0.6, "lm_xd": 0.6}
    p = _member_preds(reg_members, test)
    np.testing.assert_allclose(
        ens.predict(test)[".pred"].to_numpy(), 0.6 * p["lm_x"] + 0.6 * p["lm_xd"]
    )


def test_scale_loadings_true_normalizes(reg_members):
    ens = SimpleEnsemble(models=reg_members, weights={"lm_x": 2.0, "lm_xd": 6.0})
    assert ens.weights == pytest.approx({"lm_x": 0.25, "lm_xd": 0.75})


def test_scale_loadings_false_rejects_nonfinite(reg_members):
    with pytest.raises(ValueError, match="finite"):
        SimpleEnsemble(
            models=reg_members, weights={"lm_x": np.nan, "lm_xd": 1.0}, scale_loadings=False
        )


# ---------------------------------------------------------------------------
# forecast(h)
# ---------------------------------------------------------------------------


def test_forecast_combines_member_forecasts(ts_members):
    ens = SimpleEnsemble(models=ts_members, weights={"arima": 1.0, "ets": 3.0})
    fc = ens.forecast(h=7)
    fa = ts_members["arima"].forecast(horizon=7)
    fb = ts_members["ets"].forecast(horizon=7)
    assert list(fc.columns) == ["date", ".pred"]
    assert len(fc) == 7
    np.testing.assert_allclose(
        fc[".pred"].to_numpy(), 0.25 * fa[".pred"].to_numpy() + 0.75 * fb[".pred"].to_numpy()
    )
    expected_dates = pd.date_range("2021-04-11", periods=7, freq="D")
    assert pd.DatetimeIndex(fc["date"]).equals(expected_dates)
    assert isinstance(fc.index, pd.RangeIndex)


def test_forecast_median_and_horizon_alias(ts_members, reg_members, splits):
    ens = SimpleEnsemble(models=ts_members, type="median")
    fc = ens.forecast(horizon=4)
    fa = ts_members["arima"].forecast(horizon=4)[".pred"].to_numpy()
    fb = ts_members["ets"].forecast(horizon=4)[".pred"].to_numpy()
    np.testing.assert_allclose(fc[".pred"].to_numpy(), np.median([fa, fb], axis=0))
    with pytest.raises(ValueError, match="only one of"):
        ens.forecast(h=3, horizon=4)


def test_forecast_with_new_data_exogenous(reg_members, splits):
    _, test = splits
    future = test.drop(columns=["y"]).iloc[:5].reset_index(drop=True)
    ens = SimpleEnsemble(models=reg_members)
    fc = ens.forecast(new_data=future)
    p = _member_preds(reg_members, future)
    np.testing.assert_allclose(fc[".pred"].to_numpy(), 0.5 * p["lm_x"] + 0.5 * p["lm_xd"])
    assert len(fc) == 5


# ---------------------------------------------------------------------------
# prediction intervals
# ---------------------------------------------------------------------------


def test_calibrate_and_pred_int(ts_members, splits, series):
    _, test = splits
    ens = SimpleEnsemble(models=ts_members).calibrate(test)
    pred_test = ens.predict(test)[".pred"].to_numpy()
    resid = test["y"].to_numpy() - pred_test
    np.testing.assert_allclose(ens.get_calibration_residuals(), resid)

    alpha = 0.2
    n = len(resid)
    k = int(np.ceil((n + 1) * (1 - alpha)))  # the k-th smallest |residual|
    q = np.sort(np.abs(resid))[k - 1]

    future = series.iloc[120:130].reset_index(drop=True)
    out = ens.predict(future, type="pred_int", alpha=alpha)
    assert list(out.columns) == [".pred", ".pred_lower", ".pred_upper"]
    np.testing.assert_allclose(out[".pred_upper"] - out[".pred"], q)
    np.testing.assert_allclose(out[".pred"] - out[".pred_lower"], q)

    fc = ens.forecast(h=10, alpha=alpha)
    assert list(fc.columns) == ["date", ".pred", ".pred_lower", ".pred_upper"]
    np.testing.assert_allclose(fc[".pred_upper"] - fc[".pred"], q)

    # wider coverage -> wider (or equal) interval
    fc95 = ens.forecast(h=10, alpha=0.05)
    assert (fc95[".pred_upper"] - fc95[".pred"]).iloc[0] >= q


def test_pred_int_coverage_on_holdout(reg_members, splits, series):
    """Calibrated on one window, the 90% interval covers most of the next one."""
    _, test = splits
    ens = SimpleEnsemble(models=reg_members).calibrate(test)
    holdout = series.iloc[120:].reset_index(drop=True)
    out = ens.predict(holdout, type="pred_int", alpha=0.1)
    y = holdout["y"].to_numpy()
    covered = np.mean((y >= out[".pred_lower"]) & (y <= out[".pred_upper"]))
    assert covered >= 0.7


def test_pred_int_falls_back_to_training_residuals(reg_members, splits):
    train, test = splits
    ens = SimpleEnsemble(models=reg_members)
    with pytest.warns(UserWarning, match="in-sample"):
        out = ens.predict(test, type="pred_int", alpha=0.1)
    # in-sample ensemble residuals: weighted combination of member fitted values
    fitted = {k: m.predict(train)[".pred"].to_numpy() for k, m in reg_members.items()}
    resid = train["y"].to_numpy() - 0.5 * (fitted["lm_x"] + fitted["lm_xd"])
    np.testing.assert_allclose(np.sort(ens.get_calibration_residuals()), np.sort(resid))
    n = len(resid)
    q = np.sort(np.abs(resid))[int(np.ceil((n + 1) * 0.9)) - 1]
    np.testing.assert_allclose(out[".pred_upper"] - out[".pred"], q)


def test_invalid_alpha_and_type(reg_members, splits):
    _, test = splits
    ens = SimpleEnsemble(models=reg_members)
    with pytest.raises(ValueError, match="alpha"):
        ens.predict(test, type="pred_int", alpha=1.5)
    with pytest.raises(ValueError, match="type"):
        ens.predict(test, type="prob")


def test_calibrate_requires_outcome(reg_members, splits):
    _, test = splits
    with pytest.raises(ValueError, match="outcome"):
        SimpleEnsemble(models=reg_members).calibrate(test.drop(columns=["y"]))


# ---------------------------------------------------------------------------
# refit(data)
# ---------------------------------------------------------------------------


def test_refit_refits_all_members(ts_members, series, splits):
    full = series.iloc[:120].reset_index(drop=True)
    _, test = splits
    ens = SimpleEnsemble(models=ts_members, weights={"arima": 1.0, "ets": 1.0}).calibrate(test)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        refit = ens.refit(full)
    assert refit is not ens
    assert set(refit.models) == {"arima", "ets"}
    assert refit.weights == ens.weights
    # original untouched
    assert ens.models["arima"] is ts_members["arima"]
    # members refitted on the full window: forecasts start after 2021-04-30
    fc = refit.forecast(h=3, alpha=0.1)
    assert pd.Timestamp(fc["date"].iloc[0]) == pd.Timestamp("2021-05-01")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        direct = (
            workflow()
            .add_formula("y ~ date")
            .add_model(exp_smoothing(trend="additive"))
            .fit(full)
            .forecast(horizon=3)
        )
    np.testing.assert_allclose(
        refit.models["ets"].forecast(horizon=3)[".pred"].to_numpy(), direct[".pred"].to_numpy()
    )
    # calibration residuals carried over (modeltime_refit keeps calibration)
    np.testing.assert_allclose(refit.get_calibration_residuals(), ens.get_calibration_residuals())


def test_refit_preserves_median_and_raw_loadings(reg_members, series):
    full = series.iloc[:120].reset_index(drop=True)
    med = SimpleEnsemble(models=reg_members, type="median").refit(full)
    assert med.type == "median"
    raw = SimpleEnsemble(
        models=reg_members, weights={"lm_x": 2.0, "lm_xd": 2.0}, scale_loadings=False
    ).refit(full)
    assert raw.weights == {"lm_x": 2.0, "lm_xd": 2.0}
    assert raw.scale_loadings is False


def test_pickle_roundtrip_with_calibration(reg_members, splits):
    _, test = splits
    ens = SimpleEnsemble(models=reg_members, type="median").calibrate(test)
    clone = pickle.loads(pickle.dumps(ens))
    np.testing.assert_allclose(
        clone.predict(test, type="pred_int")[".pred_upper"],
        ens.predict(test, type="pred_int")[".pred_upper"],
    )
