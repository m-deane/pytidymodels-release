"""vintaged_forecast_from_backtest and signals_from_workflow(keep_fits=...)."""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_backtest import VintageCV
from py_parsnip import linear_reg
from py_signals.core.alignment import align
from py_signals.core.forward_curve import ForwardCurve
from py_signals.core.settlements import Settlements
from py_signals.tidymodels import signals_from_workflow, vintaged_forecast_from_backtest
from py_workflows import workflow
from py_workflowsets import WorkflowSet
from py_yardstick import metric_set, rmse


def _panel(date_name):
    rng = np.random.default_rng(1)
    dates = pd.date_range("2018-01-01", periods=48, freq="MS")
    rows = []
    for d in dates:
        x, z = rng.normal(), rng.normal()
        y = 2 * x + rng.normal(0.3)
        for r in range(2):
            rows.append(
                {
                    date_name: d,
                    "as_of": d + pd.DateOffset(months=1 + r),
                    "x": x + 0.01 * r,
                    "z": z,
                    "y": y + 0.05 * r,
                }
            )
    return pd.DataFrame(rows)


def _backtest(date_name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wfs = WorkflowSet.from_cross(preproc=["y ~ x", "y ~ z"], models=[linear_reg()])
        cv = VintageCV(
            _panel(date_name),
            as_of_col="as_of",
            date_column=date_name,
            initial=24,
            assess=3,
            outcome_col="y",
            future_predictors="persistence",
        )
        return wfs.fit_backtests(cv, metrics=metric_set(rmse), suppress_warnings=True)


@pytest.fixture(scope="module")
def bt():
    return _backtest("date")


@pytest.fixture(scope="module")
def bt_ds():
    return _backtest("ds")


def test_rows_match_collect_predictions(bt):
    wid = sorted(bt.results)[0]
    preds = bt.collect_predictions()
    preds = preds[preds["wflow_id"] == wid]
    df = vintaged_forecast_from_backtest(bt, wflow_id=wid).to_dataframe()
    assert len(df) == len(preds)
    assert np.allclose(np.sort(df["value"]), np.sort(preds[".pred"]))
    assert set(df["target_period"]) == set(pd.to_datetime(preds["date"]).dt.strftime("%Y-%m"))
    assert set(pd.to_datetime(df["observation_date"])) == set(pd.to_datetime(preds["vintage_date"]))
    assert (pd.to_datetime(df["data_vintage"]) == pd.to_datetime(df["observation_date"])).all()


def test_reads_custom_date_col(bt, bt_ds):
    wid = sorted(bt.results)[0]
    a = vintaged_forecast_from_backtest(bt, wflow_id=wid).to_dataframe()
    b = vintaged_forecast_from_backtest(bt_ds, wflow_id=wid).to_dataframe()
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))


def test_wflow_id_required_and_validated(bt):
    ids = sorted(bt.results)
    with pytest.raises(ValueError) as exc:
        vintaged_forecast_from_backtest(bt)
    assert all(i in str(exc.value) for i in ids)
    with pytest.raises(ValueError, match="no_such_workflow"):
        vintaged_forecast_from_backtest(bt, wflow_id="no_such_workflow")


def test_output_feeds_align(bt):
    wid = sorted(bt.results)[0]
    vf = vintaged_forecast_from_backtest(bt, wflow_id=wid)
    df = vf.to_dataframe()
    fwd = df[["observation_date", "target_period"]].copy()
    fwd["forward_value"] = 1.0
    fc = ForwardCurve.from_dataframe(
        fwd,
        observation_date="observation_date",
        target_period="target_period",
        value_col="forward_value",
        product_type="spread",
    )
    periods = sorted(df["target_period"].unique())
    st = Settlements.from_dataframe(
        pd.DataFrame({"settlement_period": periods, "settlement_value": 1.5}),
        settlement_period="settlement_period",
        value_col="settlement_value",
        product_type="spread",
    )
    panel = align(vf, fc, st)
    assert len(panel.to_dataframe()) > 0


def _signal_inputs():
    rng = np.random.default_rng(11)
    vintages = list(pd.date_range("2024-01-31", periods=8, freq="MS") + pd.Timedelta(days=14))
    dates = pd.date_range("2022-01-01", periods=48, freq="MS")
    x = rng.normal(size=len(dates))
    hist = pd.DataFrame({"date": dates, "x": x, "y": 2.0 * x + rng.normal(0, 0.1, len(dates))})
    hist["publication_date"] = hist["date"] + pd.Timedelta(days=20)

    def frames_for(v):
        fit = hist[hist.publication_date <= v].copy()
        m0 = v.replace(day=1)
        pred = pd.DataFrame(
            {
                "date": [m0, m0 + pd.DateOffset(months=1)],
                "x": [1.0, 1.0],
                "publication_date": [v, v],
            }
        )
        return fit, pred

    rows, periods = [], set()
    for v in vintages:
        for off in (0, 1):
            p = v.replace(day=1) + pd.DateOffset(months=off)
            rows.append(
                {"observation_date": v, "target_period": f"{p:%Y-%m}", "forward_value": 1.5}
            )
            periods.add(f"{p:%Y-%m}")
    st = pd.DataFrame({"settlement_period": sorted(periods), "settlement_value": 2.0})
    wf = workflow().add_formula("y ~ x").add_model(linear_reg())
    return wf, vintages, frames_for, pd.DataFrame(rows), st


def _run(**extra):
    wf, vintages, frames_for, fwd, st = _signal_inputs()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = signals_from_workflow(
            wf, vintages, frames_for, fwd, st, predictors=["x"], outcome="y", assess=False, **extra
        )
    return vintages, res


def test_fits_none_by_default():
    _, res = _run()
    assert res.fits is None


def test_keep_fits_one_per_vintage():
    vintages, res = _run(keep_fits=True)
    assert list(res.fits) == vintages
    preds = [
        float(f.predict(pd.DataFrame({"x": [1.0]}))[".pred"].iloc[0]) for f in res.fits.values()
    ]
    assert len(set(np.round(preds, 12))) > 1


def test_keep_fits_with_fit_at_shares_one_fit():
    wf, vintages, frames_for, fwd, st = _signal_inputs()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = signals_from_workflow(
            wf,
            vintages,
            frames_for,
            fwd,
            st,
            predictors=["x"],
            outcome="y",
            assess=False,
            fit_at=vintages[0],
            keep_fits=True,
        )
    assert list(res.fits) == vintages
    assert len({id(f) for f in res.fits.values()}) == 1


def test_signal_result_positional_still_works():
    from py_signals.tidymodels import SignalResult

    r = SignalResult(None, None, pd.DataFrame())
    assert r.fits is None
