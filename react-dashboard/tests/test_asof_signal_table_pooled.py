"""signal_table reports the pooled IC / n, matching the pooled Spearman p-value's rows.

Regression for the review of PRs #481-#487: ``signal_ic`` / ``convergence_hit_rate``
return one row per group, and ``signal_table`` used to read ``.iloc[0]`` (the first
group) while its p-value pooled every group. The panel below has two groups with
opposite relationships and different sizes, so the first group's row and the pooled
row disagree on both IC sign and n.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from services import asof_signal_service as svc  # noqa: E402

N_A, N_B = 40, 25


def _group_rows(group: str, n_months: int, sign: float, rng: np.random.Generator):
    rows, pairs = [], {h: [] for h in svc.HORIZONS}
    for i in range(n_months):
        target = pd.Period("2015-01", "M") + i
        settle = 100.0 + rng.normal()
        rows.append({"group": group, "target_period": target, "relative_horizon": 0,
                     "observation_date": target.to_timestamp(), "forward_value": settle,
                     "divergence": 0.0})
        for h in svc.HORIZONS:
            div = rng.normal()
            # Entry forward value chosen so the move to settlement follows sign * div.
            move = sign * div + 0.1 * rng.normal()
            rows.append({"group": group, "target_period": target, "relative_horizon": h,
                         "observation_date": (target - h).to_timestamp(),
                         "forward_value": settle - move, "divergence": div})
            pairs[h].append((div, move))
    return rows, pairs


def test_signal_table_uses_pooled_rows_for_ic_and_n():
    rng = np.random.default_rng(11)
    rows_a, pairs_a = _group_rows("A", N_A, 1.0, rng)
    rows_b, pairs_b = _group_rows("B", N_B, -1.0, rng)
    panel = pd.DataFrame(rows_a + rows_b)
    cutoff = pd.Timestamp("2100-01-01")  # every row is in the tuning slice

    table = svc.signal_table(panel, cutoff, "tuning")
    assert [r["horizon"] for r in table] == list(svc.HORIZONS)
    for r in table:
        h = r["horizon"]
        pooled = np.array(pairs_a[h] + pairs_b[h])
        # n counts both groups' cohorts, the same rows the pooled p-value uses.
        assert r["n"] == N_A + N_B
        rho, p = spearmanr(pooled[:, 0], pooled[:, 1])
        assert np.isclose(r["ic"], rho)
        assert np.isclose(r["p_value"], p)
        # Group A alone is strongly positive; the pooled IC is not group A's.
        rho_a = spearmanr(np.array(pairs_a[h])[:, 0], np.array(pairs_a[h])[:, 1])[0]
        assert rho_a > 0.9 and r["ic"] < rho_a - 0.3
