"""Shared fixture for the group-aware signal metrics acceptance checks.

Two groups with 12 monthly cohorts each. Group A converges (forward moves toward
fair value), group B diverges, so a correct per-group result differs by sign.
"""
import numpy as np
import pandas as pd

from py_signals import DivergencePanel


def frame(group, sign, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(12):
        tp = f"2024-{i + 1:02d}"
        base = pd.Timestamp("2023-12-01") + pd.offsets.MonthBegin(i)
        d = rng.normal()
        f1 = 100 + rng.normal()
        entry = base - pd.offsets.MonthBegin(1)
        rows.append(dict(observation_date=entry, target_period=tp, relative_horizon=1,
                         fundamental_value=f1 + d, forward_value=f1, divergence=d,
                         data_vintage=entry, settlement_value=np.nan, group=group))
        rows.append(dict(observation_date=base, target_period=tp, relative_horizon=0,
                         fundamental_value=f1 + d, forward_value=f1 + sign * d * 0.5,
                         divergence=0.0, data_vintage=base,
                         settlement_value=f1 + sign * d * 0.5, group=group))
    return pd.DataFrame(rows)


A = frame("A", 1, 0)
B = frame("B", -1, 1)
STACKED = DivergencePanel(pd.concat([A, B], ignore_index=True))
PANEL_A = DivergencePanel(A)
PANEL_B = DivergencePanel(B)
PANEL_A_NOGROUP = DivergencePanel(A.drop(columns="group"))
