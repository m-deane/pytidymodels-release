"""Tests for arfima_reg (ARFIMA(p, d, q), engine "mle")."""

import numpy as np
import pandas as pd
import pytest

import py_parsnip.engines.arfima_mle as arfima_mle  # registers ("arfima_reg", "mle")
from py_parsnip.models.arfima_reg import arfima_reg


def _frame(y, start="2000-01-01"):
    return pd.DataFrame({"date": pd.date_range(start, periods=len(y), freq="D"), "y": y})


def _future(train, h):
    last = train["date"].iloc[-1]
    return pd.DataFrame({"date": pd.date_range(last, periods=h + 1, freq="D")[1:]})


@pytest.fixture(scope="module")
def arfima_0d0():
    y = arfima_mle.simulate_arfima(2000, d=0.3, seed=11)
    return _frame(y)


@pytest.fixture(scope="module")
def arfima_1d0():
    y = arfima_mle.simulate_arfima(2000, d=0.2, ar=[0.5], seed=23)
    return _frame(y)


class TestSpec:
    def test_defaults(self):
        spec = arfima_reg()
        assert spec.model_type == "arfima_reg"
        assert spec.engine == "mle"
        assert spec.args["fractional_d"] == "estimate"
        assert spec.args["method"] == "whittle"

    def test_none_means_estimate(self):
        assert arfima_reg(fractional_d=None).args["fractional_d"] == "estimate"

    @pytest.mark.parametrize("bad", [0.5, -0.6, "fixed", True])
    def test_bad_fractional_d(self, bad):
        with pytest.raises(ValueError):
            arfima_reg(fractional_d=bad)

    def test_bad_orders_and_method(self):
        with pytest.raises(ValueError):
            arfima_reg(non_seasonal_ar=-1)
        with pytest.raises(ValueError):
            arfima_reg(method="exact")


class TestFilters:
    def test_frac_weights_integer_d_is_difference(self):
        np.testing.assert_allclose(arfima_mle.frac_diff_weights(1.0, 4), [1, -1, 0, 0])

    def test_pi_psi_are_inverse(self):
        pi = arfima_mle.ar_inf_weights(0.3, np.array([0.4]), np.array([0.2]), 50)
        psi = arfima_mle.ma_inf_weights(0.3, np.array([0.4]), np.array([0.2]), 50)
        prod = np.convolve(pi, psi)[:50]
        np.testing.assert_allclose(prod, np.r_[1.0, np.zeros(49)], atol=1e-10)


class TestEstimation:
    def test_recovers_d_arfima_0_03_0(self, arfima_0d0):
        fit = arfima_reg().fit(arfima_0d0, "y ~ date")
        assert abs(fit.fit_data["d"] - 0.3) < 0.1
        # Asymptotic se of d for ARFIMA(0,d,0) is sqrt(6 / (pi^2 n)) ~= 0.0174.
        assert 0.01 < fit.fit_data["se_d"] < 0.03

    def test_recovers_d_arfima_0_03_0_css(self, arfima_0d0):
        fit = arfima_reg(method="css").fit(arfima_0d0, "y ~ date")
        assert abs(fit.fit_data["d"] - 0.3) < 0.1

    def test_recovers_d_arfima_1_02_0(self, arfima_1d0):
        fit = arfima_reg(non_seasonal_ar=1).fit(arfima_1d0, "y ~ date")
        assert abs(fit.fit_data["d"] - 0.2) < 0.1
        assert abs(fit.fit_data["ar"][0] - 0.5) < 0.15

    def test_white_noise_gives_d_near_zero(self):
        rng = np.random.default_rng(5)
        fit = arfima_reg().fit(_frame(rng.normal(size=1500)), "y ~ date")
        assert abs(fit.fit_data["d"]) < 0.08

    def test_fixed_d_is_held(self, arfima_1d0):
        fit = arfima_reg(non_seasonal_ar=1, fractional_d=0.2).fit(arfima_1d0, "y ~ date")
        assert fit.fit_data["d"] == pytest.approx(0.2)
        assert np.isnan(fit.fit_data["se_d"])
        assert abs(fit.fit_data["ar"][0] - 0.5) < 0.15

    def test_integer_difference_plus_fractional(self):
        x = arfima_mle.simulate_arfima(1500, d=0.25, seed=3)
        y = np.cumsum(x) + 100.0
        fit = arfima_reg(non_seasonal_differences=1).fit(_frame(y), "y ~ date")
        assert abs(fit.fit_data["d"] - 0.25) < 0.1
        assert np.isnan(fit.fit_data["fitted"][0])
        assert np.isfinite(fit.fit_data["fitted"][1:]).all()


class TestForecast:
    def test_forecast_finite_and_widening(self, arfima_1d0):
        fit = arfima_reg(non_seasonal_ar=1).fit(arfima_1d0, "y ~ date")
        pred = fit.predict(_future(arfima_1d0, 30), type="conf_int")
        assert list(pred.columns) == [".pred", ".pred_lower", ".pred_upper"]
        assert np.isfinite(pred.to_numpy()).all()
        width = (pred[".pred_upper"] - pred[".pred_lower"]).to_numpy()
        assert (np.diff(width) > 0).all()
        assert (pred[".pred_lower"] < pred[".pred"]).all()

    def test_forecast_reverts_slowly_to_mean(self, arfima_0d0):
        fit = arfima_reg().fit(arfima_0d0, "y ~ date")
        pred = fit.predict(_future(arfima_0d0, 200))[".pred"].to_numpy()
        mean = arfima_0d0["y"].mean()
        assert abs(pred[-1] - mean) < abs(pred[0] - mean) + 1e-12

    def test_alpha_controls_width(self, arfima_0d0):
        fit = arfima_reg().fit(arfima_0d0, "y ~ date")
        fut = _future(arfima_0d0, 5)
        w95 = fit.predict(fut, type="conf_int")
        w80 = fit.predict(fut, type="conf_int", alpha=0.2)
        assert (
            (w95[".pred_upper"] - w95[".pred_lower"]) > (w80[".pred_upper"] - w80[".pred_lower"])
        ).all()

    def test_quantile(self, arfima_0d0):
        fit = arfima_reg().fit(arfima_0d0, "y ~ date")
        pred = fit.predict(_future(arfima_0d0, 4), type="quantile", alpha=[0.1, 0.9])
        assert (pred[".pred_q10"] < pred[".pred"]).all()
        assert (pred[".pred_q90"] > pred[".pred"]).all()

    def test_in_sample_dates_return_fitted(self, arfima_0d0):
        fit = arfima_reg().fit(arfima_0d0, "y ~ date")
        sub = arfima_0d0.iloc[100:110][["date"]]
        pred = fit.predict(sub)
        np.testing.assert_allclose(pred[".pred"].to_numpy(), fit.fit_data["fitted"][100:110])

    def test_integrated_forecast_continues_level(self):
        x = arfima_mle.simulate_arfima(800, d=0.2, seed=8)
        y = np.cumsum(x) + 50.0
        df = _frame(y)
        fit = arfima_reg(non_seasonal_differences=1).fit(df, "y ~ date")
        pred = fit.predict(_future(df, 10), type="conf_int")
        assert abs(pred[".pred"].iloc[0] - y[-1]) < 5 * np.sqrt(fit.fit_data["sigma2"])
        width = (pred[".pred_upper"] - pred[".pred_lower"]).to_numpy()
        assert (np.diff(width) > 0).all()

    def test_exogenous_regression(self):
        rng = np.random.default_rng(1)
        n = 1200
        x = rng.normal(size=n + 10)
        noise = arfima_mle.simulate_arfima(n + 10, d=0.3, seed=2)
        y = 2.0 + 1.5 * x + noise
        df = _frame(y[:n])
        df["x"] = x[:n]
        fit = arfima_reg().fit(df, "y ~ x")
        assert fit.fit_data["beta"][1] == pytest.approx(1.5, abs=0.1)
        fut = _future(df, 10)
        fut["x"] = x[n:]
        pred = fit.predict(fut)
        assert np.isfinite(pred[".pred"]).all()
        with pytest.raises(ValueError, match="missing"):
            fit.predict(_future(df, 3))


class TestOutputs:
    def test_extract_outputs(self, arfima_1d0):
        fit = arfima_reg(non_seasonal_ar=1).fit(arfima_1d0, "y ~ date")
        outputs, coefs, stats = fit.extract_outputs()
        assert len(outputs) == len(arfima_1d0)
        assert {"actuals", "fitted", "residuals", "split"} <= set(outputs.columns)
        assert list(coefs["variable"]) == ["d", "ar.L1", "intercept", "sigma2"]
        d_row = coefs.set_index("variable").loc["d"]
        assert np.isfinite(d_row["std_error"]) and d_row["p_value"] < 0.05
        assert {"rmse", "aic", "bic", "d"} <= set(stats["metric"])

    def test_evaluate_adds_test_split(self, arfima_0d0):
        train, test = arfima_0d0.iloc[:1900], arfima_0d0.iloc[1900:]
        fit = arfima_reg().fit(train, "y ~ date").evaluate(test)
        outputs, _, stats = fit.extract_outputs()
        assert set(outputs["split"]) == {"train", "test"}
        assert "test" in set(stats["split"])

    def test_too_short_raises(self):
        with pytest.raises(ValueError, match="at least"):
            arfima_reg().fit(_frame(np.arange(10.0)), "y ~ date")
