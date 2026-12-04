"""Integration tests for the /api/reconcile routes (GAP-01).

GAP-01: ``_extract_forecasts_df`` required a ``.pred`` column the executor
never writes (it writes date/actuals/fitted/forecast/...), and also checked
``nested_outputs``/``forecasts`` keys that are never produced, so every
/reconcile and /compare request 404'd on real saved results.

The fix pivots ``results['outputs']`` on the ``group`` column using the
``forecast`` (fallback ``fitted``) column. These tests exercise that with
executor-shaped output records.
"""

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

# Add backend to path
backend_dir = Path(__file__).parent.parent / "backend"
sys.path.insert(0, str(backend_dir))

from fastapi.testclient import TestClient  # noqa: E402

pytest.importorskip("py_reconcile")


def _make_outputs(groups, n=6, with_forecast=True):
    """Build executor-shaped observation-level output records.

    Columns mirror what workflow_executor writes: date / actuals / fitted /
    forecast / residuals / split / group. Notably there is NO ``.pred`` column.
    """
    rows = []
    for gi, grp in enumerate(groups):
        base = 100.0 * (gi + 1)
        for t in range(n):
            split = "train" if t < n - 2 else "test"
            fitted = base + t
            row = {
                "date": f"2024-01-{t + 1:02d}",
                "actuals": base + t + 0.5,
                "fitted": fitted,
                "residuals": 0.5,
                "split": split,
                "group": grp,
                "model": "linear_reg",
                "wflow_id": "linear_reg_sklearn",
                "model_id": "linear_reg_sklearn",
            }
            if with_forecast:
                # Out-of-sample forecast only on test rows; NaN elsewhere
                row["forecast"] = (base + t + 1.0) if split == "test" else None
            rows.append(row)
    return rows


SAMPLE_RESULTS = {
    "metadata": {"cv_type": "time_series_cv"},
    "outputs": _make_outputs(["A", "B"]),
    "coefficients": [],
    "stats": [],
}


@pytest.fixture
def client():
    from main import app
    return TestClient(app)


class TestReconcileRoute:
    """POST /api/reconcile/reconcile."""

    def test_reconcile_pivots_outputs_without_pred(self, client):
        """GAP-01: route succeeds using forecast/fitted (no .pred needed)."""
        with patch(
            "api.routes.reconcile._load_results", return_value=SAMPLE_RESULTS
        ):
            response = client.post(
                "/api/reconcile/reconcile",
                json={
                    "workflow_id": "job-123",
                    "hierarchy_spec": {"group_columns": ["group"], "total_name": "Total"},
                    "method": "bottom_up",
                },
            )

        assert response.status_code == 200, response.text
        body = response.json()
        assert body["method"] == "bottom_up"
        assert body["is_coherent"] is True
        # Bottom series A and B plus the Total aggregate.
        assert "Total" in body["reconciled_forecasts"]
        assert "A" in body["reconciled_forecasts"]
        assert "B" in body["reconciled_forecasts"]

    def test_reconcile_falls_back_to_fitted(self, client):
        """When no forecast column exists, fitted values drive the pivot."""
        results = {
            "metadata": {},
            "outputs": _make_outputs(["A", "B"], with_forecast=False),
        }
        with patch("api.routes.reconcile._load_results", return_value=results):
            response = client.post(
                "/api/reconcile/reconcile",
                json={
                    "workflow_id": "job-fitted",
                    "hierarchy_spec": {"group_columns": ["group"], "total_name": "Total"},
                    "method": "bottom_up",
                },
            )
        assert response.status_code == 200, response.text
        assert response.json()["is_coherent"] is True

    def test_reconcile_404_when_no_group_outputs(self, client):
        """Outputs without a group column still yield a clear 404."""
        results = {"metadata": {}, "outputs": [{"date": "2024-01-01", "fitted": 1.0}]}
        with patch("api.routes.reconcile._load_results", return_value=results):
            response = client.post(
                "/api/reconcile/reconcile",
                json={
                    "workflow_id": "job-nogroup",
                    "hierarchy_spec": {"group_columns": ["group"], "total_name": "Total"},
                    "method": "bottom_up",
                },
            )
        assert response.status_code == 404
        assert "No forecast data" in response.json()["detail"]


class TestCompareRoute:
    """POST /api/reconcile/compare."""

    def test_compare_methods_pivots_outputs(self, client):
        """GAP-01: /compare also works off forecast/fitted columns."""
        with patch(
            "api.routes.reconcile._load_results", return_value=SAMPLE_RESULTS
        ):
            response = client.post(
                "/api/reconcile/compare",
                json={
                    "workflow_id": "job-123",
                    "hierarchy_spec": {"group_columns": ["group"], "total_name": "Total"},
                    "methods": ["bottom_up", "mint_ols"],
                },
            )
        assert response.status_code == 200, response.text
        body = response.json()
        assert "bottom_up" in body["results"]
        # bottom_up is always coherent
        assert body["results"]["bottom_up"]["is_coherent"] is True
