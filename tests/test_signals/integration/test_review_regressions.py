"""Regression tests from the 2026-10-26 py_signals library review (reviewer A)."""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_signals import DivergencePanel, ForwardCurve, VintagedForecast, align
from py_signals.analysis.bayesian import calibration_report
from py_signals.exceptions import ConfigurationError, VintageIntegrityError
from py_signals.tidymodels import (
    convergence_hit_rate,
    signal_ic,
    signals_from_workflow,
    vintaged_forecast_from_predictions,
)

FCAST = pd.Timestamp("2025-06-27")


def _frame(dates, pubs):
    return pd.DataFrame({"date": pd.to_datetime(dates), "publication_date": pd.to_datetime(pubs)})


# ---- A1: unknown publication dates must fail closed ------------------------
@pytest.mark.parametrize(
    "fit_pub,pred_pub",
    [(["2025-06-20"], [None]), ([None], ["2025-06-27"]), (["2025-06-20", None], ["2025-06-27"])],
)
def test_missing_publication_date_raises(fit_pub, pred_pub):
    fit = _frame(["2025-05-01"] * len(fit_pub), fit_pub)
    pred = _frame(["2025-07-01"], pred_pub)
    with pytest.raises(VintageIntegrityError, match="publication_date"):
        vintaged_forecast_from_predictions({FCAST: (fit, pred, np.array([1.0]))})


# ---- A2: prediction/row count mismatch must not truncate silently ----------
def test_prediction_length_mismatch_raises():
    fit = _frame(["2025-05-01"], ["2025-06-20"])
    pred = _frame(["2025-07-01", "2025-08-01"], ["2025-06-27", "2025-06-27"])
    with pytest.raises(ValueError, match="predictions"):
        vintaged_forecast_from_predictions({FCAST: (fit, pred, np.array([1.0]))})


# ---- A3: M+0 warning must not turn a harmless forward row into a crash -----
def test_align_unparsable_forward_only_period_does_not_crash():
    obs = pd.to_datetime(["2025-01-15", "2025-02-14"])
    fund = pd.DataFrame(
        [
            {"observation_date": o, "target_period": "2025-03", "value": 50.0, "data_vintage": o}
            for o in obs
        ]
    )
    fwd = pd.DataFrame(
        [
            {"observation_date": o, "target_period": p, "value": 52.0}
            for o in obs
            for p in ("2025-03", "garbage")
        ]
    )
    vf = VintagedForecast.from_dataframe(
        fund,
        observation_date="observation_date",
        target_period="target_period",
        value_col="value",
        data_vintage="data_vintage",
    )
    fc = ForwardCurve.from_dataframe(
        fwd, observation_date="observation_date", target_period="target_period", value_col="value"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        panel = align(vf, fc)
    assert len(panel.to_dataframe()) == 2


# ---- A4: NaN divergence must be dropped, not counted as a miss ------------
def _panel():
    obs = [pd.Timestamp(f"2025-{m:02d}-15") for m in range(1, 9)]
    rows_f, rows_w, periods = [], [], [f"{o:%Y-%m}" for o in obs]
    rng = np.random.default_rng(3)
    for i, o in enumerate(obs):
        nxt = f"{o.year + (o.month == 12)}-{o.month % 12 + 1:02d}"
        for p in (periods[i], nxt):
            rows_f.append(
                {
                    "observation_date": o,
                    "target_period": p,
                    "value": 10 + rng.normal(),
                    "data_vintage": o,
                }
            )
            rows_w.append({"observation_date": o, "target_period": p, "value": 10 + rng.normal()})
    vf = VintagedForecast.from_dataframe(
        pd.DataFrame(rows_f),
        observation_date="observation_date",
        target_period="target_period",
        value_col="value",
        data_vintage="data_vintage",
    )
    fc = ForwardCurve.from_dataframe(
        pd.DataFrame(rows_w),
        observation_date="observation_date",
        target_period="target_period",
        value_col="value",
    )
    return align(vf, fc)


def test_metrics_ignore_nan_divergence_and_report_valid_n():
    panel = _panel()
    df = panel.to_dataframe().copy()
    base_n = convergence_hit_rate(panel)["n"].iloc[0]
    assert base_n >= 5
    entry = df[df.relative_horizon == 1].index[0]
    df.loc[entry, "divergence"] = np.nan
    poisoned = DivergencePanel(df, validate=False)
    hit, ic = convergence_hit_rate(poisoned), signal_ic(poisoned)
    assert hit["n"].iloc[0] == base_n - 1
    assert ic["n"].iloc[0] == base_n - 1
    e = df[df.relative_horizon == 1].set_index("target_period")
    x = df[df.relative_horizon == 0].set_index("target_period")
    common = e.index.intersection(x.index)
    d = e.loc[common, "divergence"]
    m = x.loc[common, "forward_value"] - e.loc[common, "forward_value"]
    ok = d.notna()
    assert hit["value"].iloc[0] == pytest.approx((np.sign(d[ok]) == np.sign(m[ok])).mean())


# ---- A5/A6: calibration_report argument handling after the yardstick swap ---
def test_calibration_report_accepts_numpy_integer_bins():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 200)
    y = (rng.uniform(0, 1, 200) < p).astype(int)
    a = calibration_report(p, y, n_bins=10)
    b = calibration_report(p, y, n_bins=np.int64(10))
    assert b.expected_calibration_error == pytest.approx(a.expected_calibration_error)


def test_calibration_report_rejects_nan_probabilities():
    p = np.array([0.1, np.nan, 0.9, 0.5])
    y = np.array([0, 1, 1, 0])
    with pytest.raises(ConfigurationError):
        calibration_report(p, y)


# ---- A7: signals_from_workflow had no test (real linear_reg refits) ----------
def test_signals_from_workflow_end_to_end():
    from py_parsnip import linear_reg
    from py_workflows import workflow

    rng = np.random.default_rng(11)
    vintages = list(pd.date_range("2024-01-31", periods=14, freq="MS") + pd.Timedelta(days=14))
    hist_dates = pd.date_range("2022-01-01", periods=60, freq="MS")
    x_hist = rng.normal(size=len(hist_dates))
    hist = pd.DataFrame(
        {"date": hist_dates, "x": x_hist, "y": 2.0 * x_hist + rng.normal(0, 0.1, len(hist_dates))}
    )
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

    fwd_rows, periods = [], set()
    for v in vintages:
        for off in (0, 1):
            p = v.replace(day=1) + pd.DateOffset(months=off)
            fwd_rows.append(
                {
                    "observation_date": v,
                    "target_period": f"{p:%Y-%m}",
                    "forward_value": 1.5 + rng.normal(0, 0.3),
                }
            )
            periods.add(f"{p:%Y-%m}")
    forwards = pd.DataFrame(fwd_rows)
    settlements = pd.DataFrame({"settlement_period": sorted(periods), "settlement_value": 2.0})
    wf = workflow().add_formula("y ~ x").add_model(linear_reg())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = signals_from_workflow(
            wf, vintages, frames_for, forwards, settlements, predictors=["x"], outcome="y"
        )
    df = res.panel.to_dataframe()
    assert df["fundamental_value"].between(1.8, 2.2).all()
    assert set(res.metrics["metric"]) == {"signal_ic", "convergence_hit_rate"}
    assert (res.metrics["n"] > 5).all()
