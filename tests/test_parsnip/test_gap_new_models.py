"""Fits for the gap-review models: nnetar, zero-inflated, hurdle, VECM, dynamic factor, temporal hierarchy."""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import (
    dynamic_factor_reg,
    hurdle_reg,
    nnetar_reg,
    temporal_hierarchy,
    vecm_reg,
    zero_inflated_reg,
)


def _dates(n, start="2020-01-01"):
    return pd.date_range(start, periods=n, freq="D")


def _future(n, start):
    return pd.DataFrame({"date": pd.date_range(start, periods=n, freq="D")})


class TestNnetar:
    def test_recursive_forecast_is_finite(self):
        rng = np.random.default_rng(0)
        n = 48
        y = np.cumsum(rng.normal(scale=0.4, size=n)) + 10
        data = pd.DataFrame({"date": _dates(n), "y": y})
        spec = nnetar_reg(
            non_seasonal_ar=2, seasonal_period=0, hidden_units=2, repeats=1, max_iter=40
        )
        fit = spec.fit(data, "y ~ date")
        pred = fit.predict(_future(3, "2020-02-18"))
        assert list(pred.columns)[:1] == [".pred"]
        assert len(pred) == 3
        assert np.isfinite(pred[".pred"]).all()
        outputs, coefficients, stats = fit.extract_outputs()
        assert len(outputs) == n
        assert "lag_1" in set(coefficients["variable"])
        assert (stats["metric"] == "rmse").any()

    def test_conf_int_brackets_the_point(self):
        rng = np.random.default_rng(1)
        n = 36
        data = pd.DataFrame({"date": _dates(n), "y": np.cumsum(rng.normal(size=n)) + 5})
        fit = nnetar_reg(max_iter=30, repeats=1).fit(data, "y ~ date")
        pred = fit.predict(_future(2, "2020-02-06"), type="conf_int")
        assert (pred[".pred_lower"] <= pred[".pred"]).all()
        assert (pred[".pred"] <= pred[".pred_upper"]).all()


class TestCountModels:
    @pytest.fixture
    def counts(self):
        rng = np.random.default_rng(2)
        n = 80
        x = rng.normal(size=n)
        mu = np.exp(0.4 + 0.3 * x)
        y = rng.poisson(mu)
        y[rng.random(n) < 0.35] = 0
        return pd.DataFrame({"y": y, "x": x})

    def test_zero_inflated_mean_and_interval(self, counts):
        fit = zero_inflated_reg().fit(counts, "y ~ x")
        pred = fit.predict(counts, type="conf_int")
        assert len(pred) == len(counts)
        assert np.isfinite(pred[".pred"]).all()
        assert (pred[".pred"] >= 0).all()
        assert (pred[".pred_lower"] <= pred[".pred_upper"]).all()
        _, coefficients, _ = fit.extract_outputs()
        assert len(coefficients) >= 2

    def test_hurdle_mean_is_non_negative(self, counts):
        fit = hurdle_reg().fit(counts, "y ~ x")
        pred = fit.predict(counts)
        assert len(pred) == len(counts)
        assert np.isfinite(pred[".pred"]).all()
        assert (pred[".pred"] >= 0).all()

    def test_rejects_negative_outcomes(self):
        data = pd.DataFrame({"y": [-1, 0, 1, 2, 0, 1], "x": [1, 2, 3, 4, 5, 6]})
        with pytest.raises(ValueError, match="non-negative"):
            zero_inflated_reg().fit(data, "y ~ x")


class TestMultivariate:
    @pytest.fixture
    def panel(self):
        rng = np.random.default_rng(3)
        n = 80
        shock = rng.normal(scale=0.3, size=n)
        a = np.cumsum(shock)
        b = 0.7 * a + rng.normal(scale=0.15, size=n)
        return pd.DataFrame({"date": _dates(n), "a": a, "b": b})

    def test_vecm_forecast_columns(self, panel):
        fit = vecm_reg(k_ar_diff=1, coint_rank=1, deterministic="n").fit(panel, "a + b ~ date")
        pred = fit.predict(_future(3, "2020-03-21"), type="conf_int")
        for name in ("a", "b"):
            assert ".pred_{0}".format(name) in pred.columns
            assert np.isfinite(pred[".pred_{0}".format(name)]).all()
            lower = pred[".pred_{0}_lower".format(name)]
            upper = pred[".pred_{0}_upper".format(name)]
            assert (lower <= upper).all()
        outputs, coefficients, _ = fit.extract_outputs()
        assert set(outputs["outcome_variable"]) == {"a", "b"}
        assert coefficients["variable"].str.startswith("beta_").any() or len(coefficients) >= 1

    def test_vecm_requires_two_outcomes(self, panel):
        with pytest.raises(ValueError, match="at least 2"):
            vecm_reg().fit(panel, "a ~ date")

    def test_dynamic_factor_forecast(self, panel):
        fit = dynamic_factor_reg(k_factors=1, factor_order=1, error_order=0).fit(
            panel, "a + b ~ date"
        )
        pred = fit.predict(_future(2, "2020-03-21"), type="conf_int")
        assert np.isfinite(pred[".pred_a"]).all()
        assert np.isfinite(pred[".pred_b"]).all()
        assert (pred[".pred_a_lower"] <= pred[".pred_a_upper"]).all()


class TestTemporalHierarchy:
    def _series(self):
        n = 36
        t = np.arange(n)
        seasonal = np.sin(2 * np.pi * t / 12)
        trend = 0.05 * t
        return pd.DataFrame(
            {"date": pd.date_range("2020-01-01", periods=n, freq="MS"), "y": trend + seasonal}
        )

    def test_bottom_up_matches_seasonal_naive(self):
        data = self._series()
        fit = temporal_hierarchy(seasonal_period=12, agg_period=3, method="bottom_up").fit(
            data, "y ~ date"
        )
        pred = fit.predict(
            pd.DataFrame({"date": pd.date_range("2023-01-01", periods=6, freq="MS")})
        )
        y = data["y"].to_numpy()
        expected = np.array([y[-12 + (i % 12)] for i in range(6)])
        assert np.allclose(pred[".pred"].to_numpy(), expected)
        outputs, coefficients, stats = fit.extract_outputs()
        assert len(outputs) == len(data)
        assert set(coefficients["variable"]) == {"seasonal_period", "agg_period"}
        assert (stats["metric"] == "n_aggregate").any()

    def test_average_is_finite_and_not_identical_when_levels_disagree(self):
        rng = np.random.default_rng(4)
        n = 36
        t = np.arange(n)
        y = np.sin(2 * np.pi * t / 12) + 0.4 * rng.normal(size=n) + 0.02 * t
        data = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=n, freq="MS"), "y": y})
        future = pd.DataFrame({"date": pd.date_range("2023-01-01", periods=6, freq="MS")})
        bottom = temporal_hierarchy(method="bottom_up").fit(data, "y ~ date").predict(future)
        average = temporal_hierarchy(method="average").fit(data, "y ~ date").predict(future)
        assert np.isfinite(average[".pred"]).all()
        assert len(average) == 6
        # Noise breaks the exact seasonal identity, so the aggregate level moves the average.
        assert not np.allclose(bottom[".pred"].to_numpy(), average[".pred"].to_numpy())

    def test_agg_period_must_divide(self):
        with pytest.raises(ValueError, match="divide"):
            temporal_hierarchy(seasonal_period=12, agg_period=5)
