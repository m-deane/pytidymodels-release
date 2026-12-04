"""Group-aware signal_ic / convergence_hit_rate / _entry_exit (pytest form of AC1-AC4)."""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_signals import DivergencePanel
from py_signals.tidymodels import _entry_exit, convergence_hit_rate, signal_ic

warnings.simplefilter("ignore")


def frame(group, sign, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(12):
        tp = f"2024-{i + 1:02d}"
        base = pd.Timestamp("2023-12-01") + pd.offsets.MonthBegin(i)
        d = rng.normal()
        f1 = 100 + rng.normal()
        entry = base - pd.offsets.MonthBegin(1)
        rows.append(
            dict(
                observation_date=entry,
                target_period=tp,
                relative_horizon=1,
                fundamental_value=f1 + d,
                forward_value=f1,
                divergence=d,
                data_vintage=entry,
                settlement_value=np.nan,
                group=group,
            )
        )
        rows.append(
            dict(
                observation_date=base,
                target_period=tp,
                relative_horizon=0,
                fundamental_value=f1 + d,
                forward_value=f1 + sign * d * 0.5,
                divergence=0.0,
                data_vintage=base,
                settlement_value=f1 + sign * d * 0.5,
                group=group,
            )
        )
    return pd.DataFrame(rows)


A = frame("A", 1, 0)
B = frame("B", -1, 1)
STACKED = DivergencePanel(pd.concat([A, B], ignore_index=True))
PANEL_A = DivergencePanel(A)
PANEL_B = DivergencePanel(B)
PANEL_A_NOGROUP = DivergencePanel(A.drop(columns="group"))


COLS = ["group", "metric", "value", "n", "horizon"]
FUNCS = (signal_ic, convergence_hit_rate)


@pytest.mark.parametrize("fn", FUNCS)
def test_one_row_per_group_equals_single_group(fn):
    out = fn(STACKED, horizon=1)
    assert list(out.columns) == COLS
    assert out["group"].tolist() == ["A", "B"]
    for g, panel in (("A", PANEL_A), ("B", PANEL_B)):
        row = out[out["group"] == g].iloc[0]
        solo = fn(panel, horizon=1).iloc[0]
        assert row["n"] == solo["n"] == 12
        assert row["value"] == solo["value"]


def test_groups_differ_in_sign():
    out = signal_ic(STACKED, horizon=1).set_index("group")["value"]
    assert out["A"] > 0 > out["B"]


@pytest.mark.parametrize("fn", FUNCS)
def test_pooled_row(fn):
    out = fn(STACKED, horizon=1, pooled=True)
    assert out["group"].tolist() == ["A", "B", "(pooled)"]
    assert out["n"].iloc[-1] == out["n"].iloc[:-1].sum() == 24
    assert fn(STACKED, horizon=1)["group"].tolist() == ["A", "B"]


@pytest.mark.parametrize("fn", FUNCS)
def test_no_group_column_is_group_all(fn):
    out = fn(PANEL_A_NOGROUP, horizon=1)
    assert list(out.columns) == COLS
    assert len(out) == 1
    row = out.iloc[0]
    assert row["group"] == "all" and row["value"] == 1.0 and row["n"] == 12


def test_entry_exit_counts_every_group():
    div, move, n = _entry_exit(STACKED, 1)
    assert n == 24 and len(div) == len(move) == 24
