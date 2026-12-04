"""Sprint S1 regressions for py_parsnip.utils.metrics_utils edge cases."""

import numpy as np

from py_parsnip.utils.metrics_utils import calculate_engine_metrics


def test_constant_float_actuals_r_squared_is_nan_not_huge_negative():
    # np.full(10, 0.1) * 3 has float round-off variance (~3e-32), not exactly 0.
    actuals = np.full(10, 0.1) * 3
    m = calculate_engine_metrics(actuals, actuals + 0.01)
    assert np.isnan(m["r_squared"])


def test_real_variance_r_squared_unchanged():
    rng = np.random.default_rng(0)
    y = rng.normal(size=50)
    m = calculate_engine_metrics(y, y + rng.normal(scale=0.1, size=50))
    assert 0.9 < m["r_squared"] < 1.0
