"""calibration_report delegates Brier/ECE to py_yardstick; results match the original formulas."""

import numpy as np
import pandas as pd
import pytest

from py_signals.analysis.bayesian import calibration_report
from py_yardstick import brier_score, expected_calibration_error


def _legacy(probs, y, n_bins):
    brier = float(np.mean((probs - y) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(probs, edges[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(probs[m].mean() - y[m].mean())
    return brier, ece


@pytest.mark.parametrize("seed", [0, 1, 42])
@pytest.mark.parametrize("n_bins", [5, 10])
def test_matches_original_formulas_and_yardstick(seed, n_bins):
    rng = np.random.default_rng(seed)
    probs = rng.uniform(0, 1, 400)
    y = (rng.uniform(0, 1, 400) < probs * 0.8 + 0.1).astype(float)
    report = calibration_report(probs, y, n_bins=n_bins)
    brier, ece = _legacy(probs, y, n_bins)
    assert report.brier_score == pytest.approx(brier, abs=1e-6)
    assert report.expected_calibration_error == pytest.approx(ece, abs=1e-6)
    ys = pd.Series(y), pd.Series(probs)
    assert report.brier_score == pytest.approx(brier_score(*ys)["value"].iloc[0], abs=1e-6)
    assert report.expected_calibration_error == pytest.approx(
        expected_calibration_error(*ys, n_bins=n_bins)["value"].iloc[0], abs=1e-6
    )
