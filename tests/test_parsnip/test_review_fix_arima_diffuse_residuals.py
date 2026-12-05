"""Review fix #3: ARIMA diffuse-initialisation rows are masked as unfitted.

statsmodels' SARIMAX starts the differenced (and, with
``enforce_stationarity=False``, the AR) states from an approximate diffuse prior,
so the first in-sample one-step predictions are ~0 and their residuals are of
the order of the series level (~1000 here). Those rows inflated the train RMSE
to ~70 on a unit-variance random walk, widened the in-sample intervals to
~280 and became the XGBoost stage-2 target of ``arima_boost``.

The engines now set those leading rows' fitted values and residuals to NaN
(row counts unchanged), and metrics, residual-based interval widths and the
boost target skip them.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import arima_boost, arima_reg

INNOVATION_SD = 1.0


@pytest.fixture
def random_walk():
    rng = np.random.default_rng(0)
    n = 200
    return pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "y": 1000 + np.cumsum(rng.normal(0, INNOVATION_SD, n)),
        }
    )


def _train_metric(stats, name):
    row = stats[(stats["metric"] == name) & (stats["split"] == "train")]
    return float(row["value"].iloc[0])


def _fit(spec, data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return spec.fit(data, "y ~ date")


def test_statsmodels_d1_train_rmse_matches_innovation_sd(random_walk):
    fit = _fit(
        arima_reg(non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=0).set_engine(
            "statsmodels"
        ),
        random_walk,
    )
    outputs, _, stats = fit.extract_outputs()
    train = outputs[outputs["split"] == "train"]
    rmse = _train_metric(stats, "rmse")
    assert 0.7 * INNOVATION_SD < rmse < 1.3 * INNOVATION_SD  # was ~70

    # Row count unchanged; the diffuse rows are NaN (unfitted), not dropped.
    assert len(train) == len(random_walk)
    burn = fit.fit_data["burn_in"]
    assert burn >= 1
    assert train["fitted"].iloc[:burn].isna().all()
    assert train["residuals"].iloc[:burn].isna().all()
    assert train["fitted"].iloc[burn:].notna().all()

    # Residual sd after the burn-in is the reference the train RMSE must match.
    resid_sd = float(np.nanstd(train["residuals"].iloc[burn:]))
    assert rmse == pytest.approx(resid_sd, rel=0.1)
    assert _train_metric(stats, "r_squared") > 0.9
    assert np.isfinite(_train_metric(stats, "shapiro_wilk_p"))


def test_statsmodels_in_sample_interval_width_uses_post_burn_residuals(random_walk):
    fit = _fit(
        arima_reg(non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=0).set_engine(
            "statsmodels"
        ),
        random_walk,
    )
    ci = fit.predict(random_walk.iloc[:30], type="conf_int")
    width = (ci[".pred_upper"] - ci[".pred_lower"]).to_numpy()
    assert np.nanmedian(width) < 6.0  # was ~280
    burn = fit.fit_data["burn_in"]
    assert np.isnan(width[:burn]).all()
    # 95% width of a unit-sd series is about 2 * 1.96; it was ~280 before.
    assert np.nanmax(width[burn:]) < 6.0


def test_statsmodels_seasonal_differencing_masks_d_plus_D_times_s(random_walk):
    fit = _fit(
        arima_reg(
            non_seasonal_ar=0,
            non_seasonal_differences=1,
            non_seasonal_ma=1,
            seasonal_ar=0,
            seasonal_differences=1,
            seasonal_ma=0,
            seasonal_period=7,
        ).set_engine("statsmodels"),
        random_walk,
    )
    _, _, stats = fit.extract_outputs()
    assert _train_metric(stats, "rmse") < 2.0 * INNOVATION_SD
    assert fit.fit_data["burn_in"] >= 1 + 7


def test_statsforecast_reports_selected_order_and_masks_burn_in(random_walk):
    pytest.importorskip("statsforecast")
    fit = _fit(
        arima_reg(non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=0).set_engine(
            "statsforecast"
        ),
        random_walk,
    )
    # statsforecast stores the orders in model_["arma"]; they used to read as (0, 0, 0).
    arma = fit.fit_data["model"].model_["arma"]
    assert fit.fit_data["order"] == (int(arma[0]), int(arma[5]), int(arma[1]))
    d = fit.fit_data["order"][1]
    assert fit.fit_data["burn_in"] == d
    outputs, _, stats = fit.extract_outputs()
    train = outputs[outputs["split"] == "train"]
    assert len(train) == len(random_walk)
    assert train["fitted"].iloc[:d].isna().all()
    rmse = _train_metric(stats, "rmse")
    assert 0.7 * INNOVATION_SD < rmse < 1.3 * INNOVATION_SD


def test_arima_boost_target_excludes_diffuse_rows(random_walk):
    fit = _fit(
        arima_boost(
            non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=0, trees=50
        ).set_inner_n_jobs(1),
        random_walk,
    )
    fd = fit.fit_data
    # The booster was trained on the post-burn residuals only, so its
    # corrections are on the residual scale (~1). Trained on the ~1000
    # diffuse residual it shifted every fitted value by ~200.
    xgb_fitted = np.asarray(fd["xgb_fitted"], dtype=float)
    assert np.max(np.abs(xgb_fitted)) < 5.0

    burn = fd["burn_in"]
    assert burn >= 1
    assert np.isnan(fd["arima_fitted"][:burn]).all()
    assert np.isnan(fd["fitted"][:burn]).all()
    arima_resid = random_walk["y"].to_numpy()[burn:] - fd["arima_fitted"][burn:]
    assert np.max(np.abs(xgb_fitted)) <= np.max(np.abs(arima_resid)) + 1e-9

    outputs, _, stats = fit.extract_outputs()
    assert len(outputs[outputs["split"] == "train"]) == len(random_walk)
    assert _train_metric(stats, "rmse") < 1.3 * INNOVATION_SD

    # Forecasts stay on the series level (no ~200 offset from the booster).
    future = pd.DataFrame(
        {"date": pd.date_range(random_walk["date"].iloc[-1], periods=6, freq="D")[1:]}
    )
    pred = fit.predict(future)[".pred"].to_numpy()
    assert np.all(np.abs(pred - random_walk["y"].iloc[-1]) < 10)
