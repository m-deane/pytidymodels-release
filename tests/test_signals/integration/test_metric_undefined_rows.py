"""Undefined-direction rows are excluded from signal_ic and convergence_hit_rate."""

import numpy as np
import pandas as pd

from py_signals import DivergencePanel, ForwardCurve, VintagedForecast, align
from py_signals.tidymodels import convergence_hit_rate, signal_ic


def _panel():
    obs = [pd.Timestamp(f"2025-{m:02d}-15") for m in range(1, 11)]
    periods = [f"{o:%Y-%m}" for o in obs]
    rng = np.random.default_rng(3)
    rows_f, rows_w = [], []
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


def _edit(panel, fn):
    df = panel.to_dataframe().copy()
    fn(df)
    return DivergencePanel(df, validate=False)


def test_baseline_has_valid_rows():
    panel = _panel()
    assert convergence_hit_rate(panel)["n"].iloc[0] >= 5
    assert not np.isnan(signal_ic(panel)["value"].iloc[0])


def test_constant_divergence_is_nan_for_both_metrics():
    def f(df):
        df.loc[df.relative_horizon == 1, "divergence"] = 0.0

    p = _edit(_panel(), f)
    ic, hit = signal_ic(p), convergence_hit_rate(p)
    # n counts the cohorts scored even though the rank correlation is undefined.
    assert np.isnan(ic["value"].iloc[0]) and ic["n"].iloc[0] == signal_ic(_panel())["n"].iloc[0]
    assert np.isnan(hit["value"].iloc[0]) and hit["n"].iloc[0] == 0


def test_constant_nonzero_divergence_ic_nan_hit_rate_defined():
    def f(df):
        df.loc[df.relative_horizon == 1, "divergence"] = 2.0

    p = _edit(_panel(), f)
    ic, hit = signal_ic(p), convergence_hit_rate(p)
    assert np.isnan(ic["value"].iloc[0]) and ic["n"].iloc[0] == signal_ic(_panel())["n"].iloc[0]
    assert hit["n"].iloc[0] >= 5 and 0.0 <= hit["value"].iloc[0] <= 1.0


def test_all_zero_moves_give_nan_not_zero():
    def f(df):
        entry = df[df.relative_horizon == 1].set_index("target_period")["forward_value"]
        m0 = df.relative_horizon == 0
        df.loc[m0, "forward_value"] = (
            df.loc[m0, "target_period"].map(entry).fillna(df.loc[m0, "forward_value"])
        )

    p = _edit(_panel(), f)
    hit, ic = convergence_hit_rate(p), signal_ic(p)
    assert np.isnan(hit["value"].iloc[0]) and hit["n"].iloc[0] == 0
    # Every cohort has a defined (zero) move, so all of them are counted.
    assert np.isnan(ic["value"].iloc[0]) and ic["n"].iloc[0] == signal_ic(_panel())["n"].iloc[0]


def test_mixed_rows_drop_zero_move_and_zero_divergence():
    base = _panel()
    n0 = convergence_hit_rate(base)["n"].iloc[0]
    df = base.to_dataframe()
    entry_idx = df[df.relative_horizon == 1].index

    def f(d):
        d.loc[entry_idx[0], "divergence"] = 0.0  # zero divergence row
        tp = d.loc[entry_idx[1], "target_period"]
        fv = d.loc[entry_idx[1], "forward_value"]
        d.loc[(d.relative_horizon == 0) & (d.target_period == tp), "forward_value"] = (
            fv  # zero move
        )

    p = _edit(base, f)
    hit = convergence_hit_rate(p)
    assert hit["n"].iloc[0] <= n0 - 1  # at least the zero-divergence row is gone
    assert hit["n"].iloc[0] >= 1
    assert 0.0 <= hit["value"].iloc[0] <= 1.0
    ic = signal_ic(p)
    assert ic["n"].iloc[0] >= 3 and not np.isnan(ic["value"].iloc[0])
