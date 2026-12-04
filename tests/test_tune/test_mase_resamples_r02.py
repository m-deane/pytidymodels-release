"""Regression test for R-02: mase/rmsse in fit_resamples must not silently
return an empty metrics frame.

Before the fix, ``fit_resamples(wf, cv, metrics=metric_set(rmse, mae, mase))``
crashed in every fold (mase raises ValueError without ``train``; metric_set
re-raised it), so ``collect_metrics()`` came back empty — a silent total loss.

After the fix, the fold's training-outcome series is threaded as ``train`` so
mase is computed (or gracefully skipped + warned, never silently dropped).
"""

import numpy as np
import pandas as pd

from py_tune import fit_resamples
from py_tune.tune import _fit_single_fold
from py_yardstick import metric_set, rmse, mae, mase, rmsse


def _make_data(n=120, seed=7):
    rng = np.random.default_rng(seed)
    x1 = rng.standard_normal(n)
    y = 2.0 * x1 + rng.standard_normal(n) * 0.2 + 5.0
    return pd.DataFrame({"x1": x1, "y": y})


def _make_wf():
    from py_workflows.workflow import workflow
    from py_parsnip import linear_reg

    return workflow().add_formula("y ~ x1").add_model(linear_reg())


def test_fit_single_fold_mase_metric_set_non_empty():
    """A metric_set containing mase yields a non-empty frame with mase present."""
    data = _make_data()
    wf = _make_wf()

    # Single chronological split: first 80 rows train, next 20 test.
    from dataclasses import dataclass
    from typing import Any

    @dataclass
    class _Split:
        _train: pd.DataFrame
        _test: pd.DataFrame
        in_id: Any = None
        out_id: Any = None

        def training(self):
            return self._train

        def testing(self):
            return self._test

    split = _Split(
        _train=data.iloc[:80].reset_index(drop=True),
        _test=data.iloc[80:100].reset_index(drop=True),
    )

    ms = metric_set(rmse, mae, mase)
    metrics_df, _, err = _fit_single_fold(
        wf, split, fold_idx=0, metrics=ms, save_pred=False, n_folds=1
    )

    assert err is None, f"Unexpected fold error: {err}"
    assert not metrics_df.empty, "metrics frame is empty — R-02 silent failure"
    names = set(metrics_df["metric"].values)
    # rmse/mae always present; mase must be present (train was threaded), never
    # silently dropped.
    assert {"rmse", "mae"} <= names
    assert "mase" in names, "mase silently dropped despite available train series"
    assert metrics_df.loc[metrics_df["metric"] == "mase", "value"].notna().all()


def test_fit_resamples_mase_rmsse_collect_metrics_non_empty():
    """End-to-end: fit_resamples + collect_metrics with mase/rmsse is non-empty."""
    from py_rsample import time_series_cv

    data = _make_data(n=150)
    data["date"] = pd.date_range("2020-01-01", periods=len(data), freq="D")

    cv = time_series_cv(
        data,
        date_column="date",
        initial=80,
        assess=20,
        skip=20,
        cumulative=True,
    )

    wf = _make_wf()
    ms = metric_set(rmse, mae, mase, rmsse)
    results = fit_resamples(wf, cv, metrics=ms)

    metrics = results.collect_metrics()
    assert not metrics.empty, "collect_metrics empty — R-02 silent failure"

    # The metric column may be named 'metric' or '.metric' depending on
    # aggregation; locate it robustly.
    metric_col = "metric" if "metric" in metrics.columns else metrics.columns[0]
    present = set(str(v) for v in metrics[metric_col].values)
    assert "rmse" in present
    # mase/rmsse should be present now that train is threaded per fold.
    assert "mase" in present, "mase missing from resample metrics (R-02)"
    assert "rmsse" in present, "rmsse missing from resample metrics (R-02)"
