"""Regression: test_predictive_power's ``statistic`` must come from the same
test as its ``p_value`` (one-sided permutation vs the mechanical baseline).

Previously ``statistic`` was the OLS-HAC t of slope vs 0 (mechanically huge,
e.g. t=12.1) printed beside the permutation p (e.g. 0.54) — inconsistent.
"""

import numpy as np
import pandas as pd

from py_signals.analysis.validation import (
    test_predictive_power as run_predictive_power,
)
from py_signals.core.divergence_panel import DivergencePanel


def _panel(beta: float | None, n: int = 100, seed: int = 7) -> DivergencePanel:
    """exit = (1-beta)*entry + noise; beta=None -> exit independent of entry."""
    rng = np.random.default_rng(seed)
    base = pd.Timestamp("2018-01-01")
    rows = []
    for i in range(n):
        entry = float(rng.normal(0.0, 3.0))
        if beta is None:
            exit_ = float(rng.normal(0.0, 3.0))
        else:
            exit_ = (1.0 - beta) * entry + float(rng.normal(0.0, 0.5))
        target = (base + pd.DateOffset(months=i + 3)).strftime("%Y-%m")
        for obs, h, div in [
            (base + pd.DateOffset(months=i), 2, entry),
            (base + pd.DateOffset(months=i + 1), 1, exit_),
        ]:
            rows.append(
                {
                    "observation_date": obs,
                    "target_period": target,
                    "fundamental_value": 100.0 + div,
                    "forward_value": 100.0,
                    "divergence": div,
                    "relative_horizon": h,
                    "data_vintage": obs,
                    "settlement_value": np.nan,
                }
            )
    return DivergencePanel(pd.DataFrame(rows))


def test_null_signal_statistic_consistent_with_p():
    r = run_predictive_power(_panel(None), horizons=[2])
    # OLS t of slope vs 0 is large here (slope ~1 mechanically) ...
    assert r.details["ols_hac_tstat"] > 5
    # ... but the reported statistic must match the permutation p.
    assert abs(r.statistic) < 3, (r.statistic, r.p_value)
    if r.p_value > 0.5:
        assert r.statistic >= -0.1, (r.statistic, r.p_value)


def test_reversion_signal_statistic_negative_with_small_p():
    r = run_predictive_power(_panel(0.8), horizons=[2])
    assert r.p_value < 0.05
    assert r.statistic < 0, (r.statistic, r.p_value)
    b, m = r.details["beta"], r.details["null_mean_beta"]
    assert np.sign(r.statistic) == np.sign(b - m)
    assert "ols_hac_tstat" in r.details and "ols_hac_pvalue" in r.details
