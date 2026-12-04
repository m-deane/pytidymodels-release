"""Shared fixtures for the group / cadence / API-surface tests (monthly panels and a workflow)."""

import warnings

import numpy as np
import pandas as pd

from py_signals import ForwardCurve, Settlements, VintagedForecast, align


def monthly_frames(groups=None, seed=7, n_obs=36, max_h=3):
    """(fundamentals, forwards, settlements) long frames; one row per (group, obs, target)."""
    rng = np.random.default_rng(seed)
    obs = [pd.Timestamp(2022, 1, 15) + pd.DateOffset(months=i) for i in range(n_obs)]
    f_rows, w_rows, s_rows = [], [], []
    for gi, g in enumerate(groups or [None]):
        settle = {}
        for k in range(n_obs + max_h + 1):
            p = pd.Timestamp(2022, 1, 1) + pd.DateOffset(months=k)
            settle[f"{p:%Y-%m}"] = 50 + 5 * gi + rng.normal(0, 3)
        for o in obs:
            for h in range(0, max_h + 1):
                per = f"{o.replace(day=1) + pd.DateOffset(months=h):%Y-%m}"
                s = settle[per]
                base = {"observation_date": o, "target_period": per}
                if g is not None:
                    base["group"] = g
                f_rows.append({**base, "value": s + rng.normal(0, 1.0), "data_vintage": o})
                w_rows.append({**base, "value": s + h * rng.normal(0, 1.5)})
        for per, v in settle.items():
            r = {"settlement_period": per, "settlement_value": v}
            if g is not None:
                r["group"] = g
            s_rows.append(r)
    return pd.DataFrame(f_rows), pd.DataFrame(w_rows), pd.DataFrame(s_rows)


def build_inputs(f, w, s, group_col=None):
    vf = VintagedForecast.from_dataframe(
        f,
        observation_date="observation_date",
        target_period="target_period",
        value_col="value",
        data_vintage="data_vintage",
        group_col=group_col,
    )
    fc = ForwardCurve.from_dataframe(
        w,
        observation_date="observation_date",
        target_period="target_period",
        value_col="value",
        group_col=group_col,
    )
    st = Settlements.from_dataframe(
        s,
        settlement_period="settlement_period",
        value_col="settlement_value",
        group_col=group_col,
    )
    return vf, fc, st


def monthly_panel(seed=7):
    vf, fc, st = build_inputs(*monthly_frames(seed=seed))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return align(vf, fc, st)


def workflow_setup(n_vintages=14):
    """(wf, vintages, frames_for, forwards, settlements) for a one-driver linear workflow."""
    from py_parsnip import linear_reg
    from py_workflows import workflow

    rng = np.random.default_rng(11)
    vintages = list(
        pd.date_range("2024-01-31", periods=n_vintages, freq="MS") + pd.Timedelta(days=14)
    )
    dates = pd.date_range("2022-01-01", periods=60, freq="MS")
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
                {
                    "observation_date": v,
                    "target_period": f"{p:%Y-%m}",
                    "forward_value": 1.5 + rng.normal(0, 0.3),
                }
            )
            periods.add(f"{p:%Y-%m}")
    forwards = pd.DataFrame(rows)
    settlements = pd.DataFrame({"settlement_period": sorted(periods), "settlement_value": 2.0})
    wf = workflow().add_formula("y ~ x").add_model(linear_reg())
    return wf, vintages, frames_for, forwards, settlements
