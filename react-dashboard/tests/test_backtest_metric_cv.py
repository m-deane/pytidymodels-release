"""GET /api/backtest/results/{id}: the coefficient of variation across folds.

The Summary Metrics table used to head the fold standard deviation "Stability
(CV)" and colour it by ratio thresholds, so the colour depended on the series'
units. The route now returns the ratio as its own field, ``metric_cv`` (std /
|mean|), and leaves it null where a ratio says nothing: R-squared, a fold mean
at or near zero, fewer than two fold values.

The route test runs a real backtest on the GDIST synthetic as-of table (the
fitted job of ``acceptance_evo_notes_2026_11/test_compare_backtest_gdist.py``).
"""

from __future__ import annotations

import asyncio
import math
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "acceptance_evo_notes_2026_11"))

import test_compare_backtest_gdist as gdist  # noqa: E402

fitted_job = gdist.fitted_job


@pytest.fixture
def backtest_metrics(fitted_job, monkeypatch):
    from api.routes import backtest as backtest_routes
    from api.routes import data as data_routes
    from config import settings

    upload_dir, results_dir = fitted_job
    monkeypatch.setattr(settings, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(settings, "RESULTS_DIR", results_dir)
    data_routes._data_cache.pop(gdist.FILE_ID, None)
    run = asyncio.run(backtest_routes.run_backtest(gdist._tab_request(horizon=3, n_vintages=8)))
    assert run.status == "completed", f"status={run.status} error={run.error}"
    return asyncio.run(backtest_routes.get_backtest_results(run.backtest_id))


def _fold_values(metrics, name):
    values = [fold.get(name) for fold in metrics.fold_metrics]
    return [float(v) for v in values if v is not None and np.isfinite(v)]


def test_cv_is_std_over_abs_mean_of_the_fold_values(backtest_metrics):
    metrics = backtest_metrics
    checked = 0
    for name in ("rmse", "mae"):
        values = _fold_values(metrics, name)
        if len(values) < 2:
            continue
        expected = float(np.std(values)) / abs(float(np.mean(values)))
        assert metrics.metric_cv[name] == pytest.approx(expected)
        # The standard deviation keeps its own field and its own meaning.
        assert metrics.metric_stability[name] == pytest.approx(float(np.std(values)))
        checked += 1
    assert checked >= 1, f"no error metric with two fold values: {metrics.fold_metrics}"


def test_every_summary_metric_has_a_cv_entry_and_r_squared_has_none(backtest_metrics):
    metrics = backtest_metrics
    assert set(metrics.metric_cv) == set(metrics.average_metrics)
    for name, value in metrics.metric_cv.items():
        assert value is None or (math.isfinite(value) and value >= 0), (name, value)
    r_squared = [n for n in metrics.metric_cv if n in ("r_squared", "rsq")]
    assert r_squared, f"the backtest reported no R-squared: {sorted(metrics.metric_cv)}"
    for name in r_squared:
        assert metrics.metric_cv[name] is None


def test_cv_does_not_depend_on_the_units_of_the_series():
    from api.routes.backtest import fold_metric_cv

    folds = [8.0, 10.0, 12.0, 14.0]
    small = fold_metric_cv("rmse", folds)
    large = fold_metric_cv("rmse", [v * 1000 for v in folds])
    assert small == pytest.approx(float(np.std(folds)) / 11.0)
    assert large == pytest.approx(small)


def test_cv_is_null_where_the_ratio_is_not_defined():
    from api.routes.backtest import fold_metric_cv

    # R-squared: the fold mean can be near zero or negative.
    assert fold_metric_cv("r_squared", [0.4, 0.5, 0.6]) is None
    assert fold_metric_cv("rsq", [-16.0, 0.2, 0.3]) is None
    # A fold mean at or near zero.
    assert fold_metric_cv("me", [-1.0, 1.0]) is None
    assert fold_metric_cv("mae", [0.0, 0.0, 0.0]) is None
    assert fold_metric_cv("me", [1e-12, -2e-12, 3e-12]) is None
    # Fewer than two finite fold values.
    assert fold_metric_cv("rmse", [3.0]) is None
    assert fold_metric_cv("rmse", [3.0, float("nan")]) is None
    assert fold_metric_cv("rmse", []) is None


def test_cv_uses_the_absolute_mean_for_a_signed_metric():
    from api.routes.backtest import fold_metric_cv

    values = [-4.0, -6.0]
    assert fold_metric_cv("me", values) == pytest.approx(float(np.std(values)) / 5.0)
