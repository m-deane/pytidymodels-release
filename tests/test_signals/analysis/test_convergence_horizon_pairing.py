"""
Regression tests for horizon pairing in ConvergenceAnalysis.from_cohorts.

Planted panel: |divergence| at M+h is a fixed base_h (M+0 = 0.1), so the
compression from any further horizon a to a nearer horizon b is exactly
base_a - base_b, with directional consistency 1.0.
"""

import math

import numpy as np
import pandas as pd
import pytest

from py_signals.analysis.convergence import analyze_convergence
from py_signals.core.divergence_panel import DivergencePanel

BASE = {0: 0.1, 1: 0.2, 2: 1.0, 3: 2.0, 4: 3.0, 5: 4.0, 6: 5.0}


def _planted_panel(drop_horizons: tuple[int, ...] = ()) -> DivergencePanel:
    rows = []
    for t in pd.period_range("2020-01", "2023-12", freq="M"):
        for h, b in BASE.items():
            if h in drop_horizons:
                continue
            od = t.to_timestamp() - pd.DateOffset(months=h)
            rows.append(
                dict(
                    target_period=str(t),
                    observation_date=od,
                    relative_horizon=h,
                    data_vintage=od,
                    forward_value=50.0 + b,
                    fundamental_value=50.0,
                    divergence=b,
                    settlement_value=50.0 if h == 0 else np.nan,
                )
            )
    return DivergencePanel(pd.DataFrame(rows))


@pytest.mark.parametrize("h", [2, 3, 4, 5, 6])
def test_gap_in_requested_horizons_pairs_with_nearest_horizon_with_data(h):
    """[h, 0] slice with horizons=range(0, h+1): M+0 pairs with h, not h-1."""
    panel = _planted_panel()
    result = analyze_convergence(panel.at_horizon([h, 0]).as_cohorts(), horizons=range(0, h + 1))
    m0 = result.get_horizon(0)
    assert m0.compression_rate == pytest.approx(BASE[h] - BASE[0])
    assert m0.directional_consistency == pytest.approx(1.0)


def test_missing_intermediate_horizon_in_panel():
    """Panel without M+3: M+2 pairs with M+4, the nearest further horizon."""
    panel = _planted_panel(drop_horizons=(3,))
    result = analyze_convergence(panel.as_cohorts(), horizons=range(0, 7))
    assert 3 not in result.horizons
    m2 = result.get_horizon(2)
    assert m2.compression_rate == pytest.approx(BASE[4] - BASE[2])
    assert m2.directional_consistency == pytest.approx(1.0)
    # Dense neighbours are unchanged
    assert result.get_horizon(1).compression_rate == pytest.approx(BASE[2] - BASE[1])


def test_entry_to_settlement_pair_matches_planted():
    panel = _planted_panel()
    for h in range(1, 7):
        result = analyze_convergence(panel.as_cohorts(), horizons=[h, 0])
        m0 = result.get_horizon(0)
        assert m0.compression_rate == pytest.approx(BASE[h] - BASE[0])
        assert m0.directional_consistency == pytest.approx(1.0)


def test_aggregate_properties_nan_when_no_pair():
    """Only one horizon with data: aggregates are NaN, not a fake 0.0."""
    panel = _planted_panel()
    # Default horizons=range(1, 7) on an [h, 0] slice leaves only horizon h.
    result = analyze_convergence(panel.at_horizon([3, 0]).as_cohorts())
    assert result.horizons == [3]
    assert result.get_horizon(3).compression_rate is None
    assert math.isnan(result.compression_rate)
    assert math.isnan(result.directional_consistency)
