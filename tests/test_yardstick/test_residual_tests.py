"""Residual metrics: ljung_box (statsmodels 0.14/0.15), mse, gini, runs_test."""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_yardstick import (
    get_metric_direction,
    gini,
    ljung_box,
    metric_set,
    mse,
    rmse,
    runs_test,
)


def _ar1(n=300, phi=0.8, seed=0):
    rng = np.random.default_rng(seed)
    e = rng.normal(size=n)
    x = np.empty(n)
    x[0] = e[0]
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


def _value(frame, metric):
    return float(frame.loc[frame["metric"] == metric, "value"].iloc[0])


# ---------------------------------------------------------------- ljung_box


class TestLjungBox:
    def test_white_noise_finite_large_p(self):
        resid = pd.Series(np.random.default_rng(42).normal(size=300))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = ljung_box(resid, lags=10)
        stat = _value(out, "ljung_box_stat")
        p = _value(out, "ljung_box_p")
        assert np.isfinite(stat) and np.isfinite(p)
        assert p > 0.05

    def test_ar1_residuals_small_p(self):
        out = ljung_box(pd.Series(_ar1()), lags=10)
        assert _value(out, "ljung_box_p") < 1e-6
        assert _value(out, "ljung_box_stat") > 100

    def test_matches_statsmodels_last_lag(self):
        from statsmodels.stats.diagnostic import acorr_ljungbox

        x = _ar1(n=200, phi=0.3, seed=3)
        ref = acorr_ljungbox(x, lags=[5])
        ref = ref if isinstance(ref, pd.DataFrame) else None
        out = ljung_box(pd.Series(x), lags=5)
        assert _value(out, "ljung_box_stat") == pytest.approx(float(ref["lb_stat"].iloc[-1]))
        assert _value(out, "ljung_box_p") == pytest.approx(float(ref["lb_pvalue"].iloc[-1]))

    def test_too_short_warns_not_silent(self):
        with pytest.warns(UserWarning, match="ljung_box"):
            out = ljung_box(pd.Series([0.1, -0.2, 0.3]), lags=10)
        assert out["value"].isna().all()

    def test_constant_residuals_warn(self):
        with pytest.warns(RuntimeWarning, match="ljung_box"):
            out = ljung_box(pd.Series(np.zeros(50)), lags=5)
        assert out["value"].isna().all()


# ---------------------------------------------------------------- mse


class TestMSE:
    def test_known_vector(self):
        truth = pd.Series([1.0, 2.0, 3.0, 4.0])
        est = pd.Series([1.5, 2.0, 2.0, 6.0])
        # errors: -0.5, 0, 1, -2 -> squares 0.25, 0, 1, 4 -> mean 1.3125
        out = mse(truth, est)
        assert list(out.columns) == ["metric", "value"]
        assert out["metric"].iloc[0] == "mse"
        assert out["value"].iloc[0] == pytest.approx(1.3125)

    def test_equals_rmse_squared(self):
        rng = np.random.default_rng(1)
        t, e = rng.normal(size=50), rng.normal(size=50)
        assert mse(t, e)["value"].iloc[0] == pytest.approx(rmse(t, e)["value"].iloc[0] ** 2)

    def test_nan_dropped_with_warning(self):
        with pytest.warns(UserWarning, match="dropped 1"):
            out = mse(pd.Series([1.0, np.nan, 3.0]), pd.Series([1.0, 2.0, 5.0]))
        assert out["value"].iloc[0] == pytest.approx(2.0)

    def test_direction_and_metric_set(self):
        assert get_metric_direction("mse") == "minimize"
        res = metric_set(mse, rmse)(pd.Series([1.0, 2.0]), pd.Series([2.0, 2.0]))
        assert _value(res, "mse") == pytest.approx(0.5)


# ---------------------------------------------------------------- gini


class TestGini:
    def test_hand_computed_value(self):
        # truth=[1,2,3,4], estimate=[0.1,0.4,0.3,0.9]
        # order by estimate desc -> truth [4,2,3,1]; total=10
        # cumsum share: .4,.6,.9,1.0 ; minus null .25,.5,.75,1.0
        # -> .15,.10,.15,0 sum .40 /4 = 0.10
        # perfect order truth [4,3,2,1]: .4,.7,.9,1 -> .15,.2,.15,0 = .5/4 = .125
        # normalized = 0.10/0.125 = 0.8
        out = gini(pd.Series([1, 2, 3, 4]), pd.Series([0.1, 0.4, 0.3, 0.9]))
        assert out["metric"].iloc[0] == "gini"
        assert out["value"].iloc[0] == pytest.approx(0.8)

    def test_perfect_and_reversed(self):
        t = pd.Series([1.0, 5.0, 2.0, 8.0, 3.0])
        assert gini(t, t * 10)["value"].iloc[0] == pytest.approx(1.0)
        assert gini(t, -t)["value"].iloc[0] == pytest.approx(-1.0)

    def test_scale_invariant_in_estimate(self):
        rng = np.random.default_rng(7)
        t = rng.gamma(2.0, size=100)
        e = t + rng.normal(scale=0.5, size=100)
        g1 = gini(t, e)["value"].iloc[0]
        g2 = gini(t, 3 * e + 10)["value"].iloc[0]
        assert g1 == pytest.approx(g2)
        assert 0 < g1 <= 1

    def test_degenerate_truth_warns(self):
        with pytest.warns(RuntimeWarning, match="gini"):
            out = gini(pd.Series([2.0, 2.0, 2.0]), pd.Series([1.0, 2.0, 3.0]))
        assert np.isnan(out["value"].iloc[0])

    def test_direction(self):
        assert get_metric_direction("gini") == "maximize"


# ---------------------------------------------------------------- runs_test


class TestRunsTest:
    def test_alternating_signs_many_runs(self):
        resid = pd.Series(np.tile([1.0, -1.0], 30))
        out = runs_test(resid)
        assert list(out["metric"]) == ["runs_test_stat", "runs_test_p"]
        # 60 runs, n1=n2=30: mu=31, var=30*29/59 -> z = 29/sqrt(14.745..)
        assert _value(out, "runs_test_stat") == pytest.approx(29 / np.sqrt(870 / 59))
        assert _value(out, "runs_test_stat") > 0
        assert _value(out, "runs_test_p") < 1e-6

    def test_clustered_signs_few_runs(self):
        resid = pd.Series(np.r_[np.ones(30), -np.ones(30)])
        out = runs_test(resid)
        assert _value(out, "runs_test_stat") < 0
        assert _value(out, "runs_test_p") < 1e-6

    def test_white_noise_rejection_rate_near_nominal(self):
        # Under the null the 5% test should reject roughly 5% of the time.
        ps = np.array(
            [
                _value(
                    runs_test(pd.Series(np.random.default_rng(s).normal(size=400))),
                    "runs_test_p",
                )
                for s in range(300)
            ]
        )
        assert np.isfinite(ps).all()
        assert 0.02 <= (ps < 0.05).mean() <= 0.10

    def test_ar1_residuals_rejected(self):
        assert _value(runs_test(pd.Series(_ar1(phi=0.9))), "runs_test_p") < 1e-3

    def test_truth_estimate_form_and_metric_set(self):
        rng = np.random.default_rng(9)
        t = pd.Series(rng.normal(size=80))
        e = pd.Series(rng.normal(size=80))
        direct = runs_test(t - e)
        via = runs_test(t, e)
        pd.testing.assert_frame_equal(direct, via)
        res = metric_set(mse, runs_test)(t, e)
        assert set(res["metric"]) == {"mse", "runs_test_stat", "runs_test_p"}

    def test_single_sign_warns(self):
        with pytest.warns(RuntimeWarning, match="runs_test"):
            out = runs_test(pd.Series([1.0, 2.0, 3.0, 0.5]))
        assert out["value"].isna().all()
