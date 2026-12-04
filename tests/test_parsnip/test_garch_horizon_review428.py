"""Review #428 LOW-7: GARCH-family predict_raw must use each row's own horizon.

Before the fix, if any requested row was after the training end, every row
(in-sample rows, rows after a gap, unsorted rows) was forecast as steps
1..len(new_data) in row order, and future exog was taken in row order.
"""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("arch")

import py_parsnip.engines.mgarch_dcc  # noqa: F401,E402  (registers the engine)
from py_parsnip import garch_reg  # noqa: E402
from py_parsnip.models.garch_multivariate_reg import garch_multivariate_reg  # noqa: E402


def _simulate(n=800, seed=0, exog=False):
    rng = np.random.default_rng(seed)
    omega, a, b = 0.05, 0.1, 0.85
    h = omega / (1 - a - b)
    r = np.empty(n)
    for t in range(n):
        r[t] = np.sqrt(h) * rng.standard_normal()
        h = omega + a * r[t] ** 2 + b * h
    df = pd.DataFrame({"date": pd.bdate_range("2010-01-04", periods=n + 10), "r": np.nan})
    df = df.iloc[:n].copy()
    df["r"] = r
    if exog:
        df["x"] = rng.standard_normal(n)
        df["r"] = df["r"] + 0.8 * df["x"] + 0.3 * np.r_[0.0, df["r"].to_numpy()[:-1]]
    return df


def _future_dates(df, h):
    return pd.bdate_range(df["date"].iloc[-1] + pd.offsets.BDay(1), periods=h)


@pytest.fixture(scope="module")
def uni():
    df = _simulate()
    return df, garch_reg().fit(df, "r ~ date")


@pytest.fixture(scope="module")
def uni_x():
    df = _simulate(seed=3, exog=True)
    return df, garch_reg(mean="ar", ar_lags=1).fit(df, "r ~ x + date")


def test_mixed_in_and_out_of_sample_rows(uni):
    df, fit = uni
    fut = _future_dates(df, 3)
    pure = fit.predict(pd.DataFrame({"date": fut}))
    mixed = fit.predict(pd.DataFrame({"date": list(df["date"].iloc[-2:]) + list(fut)}))
    fd = fit.fit_data
    # in-sample rows: fitted mean and filtered conditional variance
    np.testing.assert_allclose(mixed[".pred"].to_numpy()[:2], fd["fitted"][-2:])
    np.testing.assert_allclose(mixed[".pred_variance"].to_numpy()[:2], fd["cond_var"][-2:])
    # future rows keep their own horizon (h=1..3), not h=3..5
    np.testing.assert_allclose(
        mixed[".pred_variance"].to_numpy()[2:], pure[".pred_variance"].to_numpy()
    )


def test_gap_and_unsorted_future_rows(uni):
    df, fit = uni
    fut = _future_dates(df, 6)
    pure = fit.predict(pd.DataFrame({"date": fut}), type="conf_int")
    # rows 5, 1, 3 (one-based steps), out of order and with gaps
    req = pd.DataFrame({"date": [fut[4], fut[0], fut[2]]})
    got = fit.predict(req, type="conf_int")
    exp = pure.iloc[[4, 0, 2]]
    for col in (".pred", ".pred_lower", ".pred_upper", ".pred_variance"):
        np.testing.assert_allclose(got[col].to_numpy(), exp[col].to_numpy())
    assert list(got.index) == list(req["date"])


def test_off_frequency_future_date_raises(uni):
    df, fit = uni
    saturday = pd.Timestamp(df["date"].iloc[-1]) + pd.Timedelta(days=1)
    while saturday.weekday() != 5:
        saturday += pd.Timedelta(days=1)
    with pytest.raises(ValueError, match="frequency"):
        fit.predict(pd.DataFrame({"date": [saturday]}))


def test_exog_aligned_by_date_when_unsorted(uni_x):
    df, fit = uni_x
    fut = _future_dates(df, 3)
    xs = np.array([2.0, -1.0, 0.5])
    sorted_pred = fit.predict(pd.DataFrame({"date": fut, "x": xs}))
    perm = [2, 0, 1]
    shuffled = fit.predict(pd.DataFrame({"date": fut[perm], "x": xs[perm]}))
    np.testing.assert_allclose(shuffled[".pred"].to_numpy(), sorted_pred[".pred"].to_numpy()[perm])


def test_exog_mixed_rows_use_fitted_in_sample(uni_x):
    df, fit = uni_x
    fut = _future_dates(df, 2)
    pure = fit.predict(pd.DataFrame({"date": fut, "x": [1.0, -1.0]}))
    mixed = fit.predict(
        pd.DataFrame({"date": [df["date"].iloc[-1], *fut], "x": [df["x"].iloc[-1], 1.0, -1.0]})
    )
    assert mixed[".pred"].iloc[0] == pytest.approx(fit.fit_data["fitted"][-1])
    np.testing.assert_allclose(mixed[".pred"].to_numpy()[1:], pure[".pred"].to_numpy())


def test_exog_gap_raises(uni_x):
    df, fit = uni_x
    fut = _future_dates(df, 3)
    with pytest.raises(ValueError, match="every step"):
        fit.predict(pd.DataFrame({"date": [fut[0], fut[2]], "x": [0.1, 0.2]}))


# ----------------------------------------------------------- multivariate (mgarch)
@pytest.fixture(scope="module")
def mv():
    n = 600
    a, b = _simulate(n, seed=5)["r"].to_numpy(), _simulate(n, seed=6)["r"].to_numpy()
    df = pd.DataFrame({"date": pd.date_range("2015-01-01", periods=n, freq="D"), "r1": a, "r2": b})
    df["r2"] = 0.5 * df["r1"] + df["r2"]
    return df, garch_multivariate_reg(type="dcc").fit(df, "r1 + r2 ~ date")


def _mv_future(df, h):
    return pd.date_range(
        pd.Timestamp(df["date"].iloc[-1]) + pd.Timedelta(days=1), periods=h, freq="D"
    )


def test_mgarch_mixed_rows(mv):
    df, fit = mv
    fut = _mv_future(df, 3)
    pure = fit.predict(pd.DataFrame({"date": fut}))
    mixed = fit.predict(pd.DataFrame({"date": [df["date"].iloc[-1], *fut]}))
    fd = fit.fit_data
    assert mixed[".pred_r1_variance"].iloc[0] == pytest.approx(fd["cond_var"][-1, 0])
    np.testing.assert_allclose(
        mixed[".pred_r1_variance"].to_numpy()[1:], pure[".pred_r1_variance"].to_numpy()
    )


def test_mgarch_unsorted_gap_correlation_steps(mv):
    df, fit = mv
    fut = _mv_future(df, 5)
    pure = fit.predict(pd.DataFrame({"date": fut}), type="correlation")
    got = fit.predict(pd.DataFrame({"date": [fut[4], fut[1]]}), type="correlation")
    assert got[".step"].tolist() == [5, 2]
    exp = pure.set_index(".step").loc[[5, 2], ".pred_correlation"].to_numpy()
    np.testing.assert_allclose(got[".pred_correlation"].to_numpy(), exp)


def test_mgarch_in_sample_correlation_is_filtered_path(mv):
    df, fit = mv
    got = fit.predict(pd.DataFrame({"date": df["date"].iloc[[10, 20]]}), type="correlation")
    assert got[".step"].tolist() == [0, 0]
    np.testing.assert_allclose(
        got[".pred_correlation"].to_numpy(), fit.fit_data["cond_corr"][[10, 20], 0, 1]
    )


def test_irregular_calendar_uses_date_order_steps():
    """Trading days with holidays have no inferable frequency: the distinct future
    dates are consecutive steps in date order (a Friday->Monday step is one step)."""
    df = _simulate(seed=9)
    df = df.drop(index=df.index[[50, 200, 333, 610]]).reset_index(drop=True)
    fit = garch_reg().fit(df, "r ~ date")
    fut = _future_dates(df, 4)
    pure = fit.predict(pd.DataFrame({"date": fut}))
    req = pd.DataFrame({"date": [fut[3], df["date"].iloc[-1], fut[0], fut[1], fut[2]]})
    got = fit.predict(req)
    assert got[".pred_variance"].iloc[1] == pytest.approx(fit.fit_data["cond_var"][-1])
    np.testing.assert_allclose(
        got[".pred_variance"].to_numpy()[[2, 3, 4, 0]], pure[".pred_variance"].to_numpy()
    )


def test_mgarch_numeric_index_new_data_keeps_row_order_forecast():
    """Verifier: a model fit on a DatetimeIndex predicted on a plain RangeIndex frame.

    The numbers 0, 1, ... must not be read as 1970 epoch dates (which made every row an
    in-sample, non-training date and returned all-NaN); row k stays forecast step k.
    """
    rng = np.random.default_rng(7)
    n = 300
    df = pd.DataFrame(
        {"a": rng.standard_normal(n), "b": rng.standard_normal(n)},
        index=pd.bdate_range("2015-01-01", periods=n),
    )
    fit = garch_multivariate_reg().fit(df, "a + b ~ .")
    assert fit.fit_data["date_col"] == "__index__"
    dated = fit.predict(pd.DataFrame(index=pd.bdate_range(df.index[-1], periods=4)[1:]))
    plain = fit.predict(pd.DataFrame({"z": [0.0, 0.0, 0.0]}))
    assert np.all(np.isfinite(plain.to_numpy()))
    np.testing.assert_allclose(plain.to_numpy(), dated.to_numpy())


def _seconds_fit(seed=5, n=400):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=n, freq="s"),
            "r": rng.standard_normal(n),
        }
    )
    return df, garch_reg().fit(df, "r ~ date")


def test_far_future_date_on_seconds_fit_raises_quickly():
    """A far-future row must hit the step cap, not materialise ~1e10 timestamps."""
    import time

    from py_parsnip.engines.arch_garch import MAX_FORECAST_STEPS, _plan_horizon

    df, fit = _seconds_fit()
    far = pd.Timestamp("2200-01-01")
    t0 = time.perf_counter()
    with pytest.raises(ValueError, match="MAX_FORECAST_STEPS"):
        fit.predict(pd.DataFrame({"date": [far]}))
    with pytest.raises(ValueError, match="MAX_FORECAST_STEPS"):
        _plan_horizon([far], df["date"], model="garch_multivariate_reg")
    assert time.perf_counter() - t0 < 5.0
    # the cap itself is inclusive: exactly MAX_FORECAST_STEPS steps is accepted
    edge = df["date"].iloc[-1] + pd.Timedelta(seconds=MAX_FORECAST_STEPS)
    _, _, steps, H = _plan_horizon([edge], df["date"], model="garch_reg")
    assert H == MAX_FORECAST_STEPS and steps[0] == MAX_FORECAST_STEPS


def test_seconds_fit_steps_counted_arithmetically():
    from py_parsnip.engines.arch_garch import _plan_horizon

    df, _ = _seconds_fit()
    last = df["date"].iloc[-1]
    req = [last + pd.Timedelta(seconds=s) for s in (7, 1, 3)]
    _, future, steps, H = _plan_horizon(req, df["date"], model="garch_reg")
    assert future.all() and list(steps) == [7, 1, 3] and H == 7
    with pytest.raises(ValueError, match="frequency"):
        _plan_horizon([last + pd.Timedelta(milliseconds=1500)], df["date"], model="garch_reg")


def test_far_future_business_day_raises():
    from py_parsnip.engines.arch_garch import _plan_horizon

    df = _simulate(n=50)
    with pytest.raises(ValueError, match="MAX_FORECAST_STEPS"):
        _plan_horizon([pd.Timestamp("2200-01-05")], df["date"], model="garch_reg")
