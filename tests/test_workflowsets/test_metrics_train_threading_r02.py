"""Regression test for R-02 (workflowsets side): the backtest evaluate paths
thread the fold's training-outcome series into the metric set so scale-free TS
metrics (mase/rmsse) are computed instead of crashing the fold.

The load-bearing logic lives in ``_compute_metrics_with_train``, used by both
``_fit_single_workflow_backtest`` and ``_fit_single_workflow_backtest_grouped``.
"""

import warnings

import numpy as np
import pandas as pd

from py_workflowsets.workflowset import _compute_metrics_with_train
from py_yardstick import metric_set, rmse, mae, mase, rmsse


def _series():
    train = pd.Series(np.linspace(10, 30, 40), name="train")
    truth = pd.Series([31.0, 32.0, 33.0], name="truth")
    estimate = pd.Series([31.2, 31.9, 33.1], name="estimate")
    return train, truth, estimate


def test_train_threaded_to_mase_rmsse():
    train, truth, estimate = _series()
    ms = metric_set(rmse, mae, mase, rmsse)
    out = _compute_metrics_with_train(ms, truth, estimate, train=train)

    assert not out.empty
    names = set(out["metric"].values)
    assert {"rmse", "mae", "mase", "rmsse"} <= names
    assert out["value"].notna().all()


def test_no_train_skips_with_warning_not_crash():
    _, truth, estimate = _series()
    ms = metric_set(rmse, mae, mase)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = _compute_metrics_with_train(ms, truth, estimate, train=None)
        messages = [str(w.message) for w in caught]

    assert not out.empty
    names = set(out["metric"].values)
    assert {"rmse", "mae"} <= names
    assert "mase" not in names
    assert any("mase" in m for m in messages)


def test_plain_metric_function_with_train_does_not_raise():
    # A bare metric (not a metric_set) that does not accept ``train`` must not
    # receive it — otherwise rmse() would raise TypeError.
    train, truth, estimate = _series()
    out = _compute_metrics_with_train(rmse, truth, estimate, train=train)
    assert not out.empty
    assert out["metric"].iloc[0] == "rmse"
