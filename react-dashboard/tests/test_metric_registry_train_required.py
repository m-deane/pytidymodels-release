"""Regression test for R-02 (dashboard side): create_metric_set_from_names must
not produce a metric set that hard-crashes the evaluate path.

Before the fix, ``create_metric_set_from_names(['mase'])`` returned a set that
raised ValueError on every call (no train series available), hard-crashing the
dashboard job. After the fix, train-requiring metrics are filtered out with a
clear warning when no training series is available.
"""

import sys
import warnings
from pathlib import Path

import pandas as pd

# Add backend to path so imports work
sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from services.metric_registry import create_metric_set_from_names  # noqa: E402


def test_train_required_metrics_filtered_without_train_series():
    """mase/rmsse dropped (with warning) when no train series; rmse/mae kept."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ms = create_metric_set_from_names(["rmse", "mae", "mase"])
        messages = [str(w.message) for w in caught]

    assert ms is not None
    assert "mase" not in ms.metrics
    assert "rmse" in ms.metrics and "mae" in ms.metrics
    assert any("mase" in m and "training series" in m for m in messages)

    # The returned set is actually callable on (truth, estimate) with no crash.
    truth = pd.Series([1.0, 2.0, 3.0])
    estimate = pd.Series([1.1, 1.9, 3.2])
    out = ms(truth, estimate)
    assert not out.empty
    assert "rmse" in set(out["metric"].values)


def test_only_train_required_metrics_returns_none():
    """A set of only mase/rmsse with no train series has nothing computable."""
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        ms = create_metric_set_from_names(["mase", "rmsse"])
    assert ms is None


def test_train_required_metrics_kept_when_train_available():
    """With has_train_series=True the caller will thread train, so keep them."""
    ms = create_metric_set_from_names(["rmse", "mase"], has_train_series=True)
    assert ms is not None
    assert "mase" in ms.metrics


def test_invalid_metric_still_returns_none():
    assert create_metric_set_from_names(["rmse", "definitely_not_a_metric"]) is None
