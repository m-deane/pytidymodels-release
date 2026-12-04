"""GET /api/backtest/drift-analysis/{id}: the drift summary the Backtest sub-tab shows.

A real backtest on the GDIST synthetic as-of table (the fitted job and the
request body of ``acceptance_evo_notes_2026_11/test_compare_backtest_gdist.py``).
The summary must be the library's: ``BacktestResults.detect_performance_degradation``
for the recent-window comparison and ``analyze_vintage_drift`` for the per-vintage
series, with missing values left missing.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "acceptance_evo_notes_2026_11"))

import test_compare_backtest_gdist as gdist  # noqa: E402

fitted_job = gdist.fitted_job


def _run_backtest(fitted_job, monkeypatch, **request):
    from api.routes import backtest as backtest_routes
    from api.routes import data as data_routes
    from config import settings

    upload_dir, results_dir = fitted_job
    monkeypatch.setattr(settings, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(settings, "RESULTS_DIR", results_dir)
    data_routes._data_cache.pop(gdist.FILE_ID, None)
    run = asyncio.run(backtest_routes.run_backtest(gdist._tab_request(**request)))
    assert run.status == "completed", f"status={run.status} error={run.error}"
    return backtest_routes, run.backtest_id


@pytest.fixture
def backtest(fitted_job, monkeypatch):
    """Three-month folds: enough vintages for the three-vintage recent window."""
    return _run_backtest(fitted_job, monkeypatch, horizon=3, n_vintages=8)


def test_degradation_summary_is_the_library_result(backtest):
    routes, backtest_id = backtest
    drift = asyncio.run(routes.get_drift_analysis(backtest_id))
    expected = routes._get_backtest_results_obj(backtest_id).detect_performance_degradation(
        metric="rmse", threshold_pct=10.0, window=3
    )

    summary = drift.degradation
    assert summary is not None
    assert (summary["metric"], summary["threshold_pct"], summary["window"]) == ("rmse", 10.0, 3)
    assert summary["n_workflows_compared"] == expected["n_total"] >= 1
    assert summary["has_degradation"] == expected["has_degradation"]
    assert summary["trend"] == expected["trend"]
    assert summary["affected_workflows"] == expected["affected_workflows"]
    assert summary["degradation_pct"] == pytest.approx(expected["degradation_pct"])
    assert summary["recent_avg"] == pytest.approx(expected["recent_avg"])
    assert summary["historical_avg"] == pytest.approx(expected["historical_avg"])
    assert [d["wflow_id"] for d in summary["details"]] == [
        d["wflow_id"] for d in expected["details"]
    ]


def test_vintage_drift_rows_are_the_library_series_per_workflow(backtest):
    routes, backtest_id = backtest
    drift = asyncio.run(routes.get_drift_analysis(backtest_id))
    expected = routes._get_backtest_results_obj(backtest_id).analyze_vintage_drift(metric="rmse")

    assert len(drift.vintage_drift) == len(expected) >= 4
    for row, (_, lib) in zip(drift.vintage_drift, expected.iterrows()):
        assert row["wflow_id"] == str(lib["wflow_id"])
        assert row["vintage"] == str(lib["vintage_date"])
        assert row["metric_value"] == pytest.approx(lib["metric_value"])
        if pd.notna(lib["drift_pct"]):
            assert row["drift_pct"] == pytest.approx(lib["drift_pct"])
            assert row["significant"] == (abs(lib["drift_pct"]) > 10.0)
        else:
            assert row["drift_pct"] is None and row["significant"] is False
    assert "feature_drift" not in drift.model_dump()


def test_too_few_vintages_reports_no_comparison_instead_of_a_verdict(fitted_job, monkeypatch):
    """The tab's default request (12-month folds) gives two vintages on this table."""
    routes, backtest_id = _run_backtest(fitted_job, monkeypatch)
    drift = asyncio.run(routes.get_drift_analysis(backtest_id))
    assert len(drift.vintage_drift) == 2
    summary = drift.degradation
    assert summary["n_workflows_compared"] == 0
    assert summary["has_degradation"] is False and summary["trend"] == "unknown"
    assert summary["recent_avg"] is None and summary["historical_avg"] is None
    assert summary["degradation_pct"] is None


def test_a_missing_backtest_is_a_404(backtest):
    from fastapi import HTTPException

    routes, _ = backtest
    with pytest.raises(HTTPException) as refused:
        asyncio.run(routes.get_drift_analysis("3f9c1b2a-7d4e-4c5f-9a6b-0e1d2c3b4a5f"))
    assert refused.value.status_code == 404
