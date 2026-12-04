"""S1: the "above random-entry 95th percentile" gate of the as-of trade simulation.

``py_signals.analysis.trading.random_entry_baseline`` reports ``percentile`` as
the share of random-entry totals below the simulated total, a number from 0 to
1. The trade stage turns it into the gate the Signals tab prints as "above
random-entry 95th percentile: yes/no".

Fair values here are real point-in-time refits of the single-variable baseline
on the generator's planted panel (strength 2). Entering four months ahead, the
holdout trades beat more than 99% of random entries, so the gate must say yes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import signals_gdist  # noqa: E402,F401  (puts the backend on sys.path)
from services import asof_signal_service as svc  # noqa: E402

STRENGTH = 2.0
N_SAMPLES = 1500
MIN_TRAIN_MONTHS = 14
SEED = 42


def _share(percentile: float) -> float:
    """The percentile as a 0-1 share, whether the result reports a share or a 0-100 percentile."""
    return percentile / 100.0 if percentile > 1.0 else percentile


@pytest.fixture(scope="module")
def panel():
    """Fair-value / forward / settlement panel and the tuning cutoff, as the job builds them."""
    inputs = svc.inputs_from_generator("planted", STRENGTH, SEED, N_SAMPLES, 2, 0.35)
    groups = sorted(inputs.monthly)
    months = list(inputs.monthly[groups[0]]["date"])
    as_of_dates = months[MIN_TRAIN_MONTHS - 1 : len(months) - svc.MAX_HORIZON]
    cutoff = as_of_dates[int(np.floor(len(as_of_dates) * svc.TUNING_FRACTION)) - 1]
    tables = {
        g: svc.build_vintage_table(inputs.monthly[g], inputs.features, SEED + i)
        for i, g in enumerate(groups)
    }
    first = pd.concat([inputs.monthly[g].head(MIN_TRAIN_MONTHS) for g in groups], ignore_index=True)
    corr = first[inputs.features].apply(lambda s: abs(s.corr(first["settlement"]))).fillna(0.0)
    top = list(corr.sort_values(ascending=False).index[:5])
    panel_df, _ = svc.fair_value_panels(
        inputs, tables, "baseline", top[0], top, as_of_dates, cutoff
    )
    return panel_df, cutoff


@pytest.mark.parametrize("entry_horizon", [4, 5, 6])
def test_gate_agrees_with_the_reported_percentile(panel, entry_horizon):
    panel_df, cutoff = panel
    trade = svc.trade_stage(
        panel_df, cutoff, entry_horizon, {}, f"acceptance-gate-{entry_horizon}", SEED
    )
    assert trade["status"] == "ok"
    share = _share(trade["holdout"]["baseline"]["percentile"])
    if entry_horizon == 4:
        assert (
            share > 0.99
        ), f"expected the planted holdout trades to beat 99% of random entries, got {share}"
    assert trade["gates"]["above_random_p95"] is (share >= 0.95), (
        f"holdout beats {share:.1%} of random entries but the gate says "
        f"{trade['gates']['above_random_p95']}"
    )
