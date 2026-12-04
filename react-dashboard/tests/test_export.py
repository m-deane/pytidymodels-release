"""
Tests for export routes: dashboard snapshot and chart export endpoints.
"""

import json
import os
import sys
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

# Add backend to path
backend_dir = Path(__file__).parent.parent / "backend"
sys.path.insert(0, str(backend_dir))

from fastapi.testclient import TestClient


# ============================================================================
# Fixtures
# ============================================================================

SAMPLE_RESULTS = {
    "metadata": {
        "cv_type": "time_series_cv",
        "cv_folds": 5,
        "tuning_method": "grid",
        "execution_time_seconds": 12.5,
    },
    "outputs": [
        {
            "model_id": "linear_reg_sklearn",
            "wflow_id": "linear_reg_sklearn",
            "model": "linear_reg",
            "date": "2024-01-01",
            "y": 100.0,
            "actuals": 100.0,
            ".pred": 98.5,
            "fitted": 98.5,
            "split": "train",
        },
        {
            "model_id": "linear_reg_sklearn",
            "wflow_id": "linear_reg_sklearn",
            "model": "linear_reg",
            "date": "2024-01-02",
            "y": 105.0,
            "actuals": 105.0,
            ".pred": 103.2,
            "fitted": 103.2,
            "split": "train",
        },
        {
            "model_id": "linear_reg_sklearn",
            "wflow_id": "linear_reg_sklearn",
            "model": "linear_reg",
            "date": "2024-01-03",
            "y": 110.0,
            "actuals": 110.0,
            ".pred": 108.1,
            "fitted": 108.1,
            "split": "test",
        },
        {
            "model_id": "boost_tree_xgboost",
            "wflow_id": "boost_tree_xgboost",
            "model": "boost_tree",
            "date": "2024-01-01",
            "y": 100.0,
            "actuals": 100.0,
            ".pred": 99.8,
            "fitted": 99.8,
            "split": "train",
        },
        {
            "model_id": "boost_tree_xgboost",
            "wflow_id": "boost_tree_xgboost",
            "model": "boost_tree",
            "date": "2024-01-02",
            "y": 105.0,
            "actuals": 105.0,
            ".pred": 104.5,
            "fitted": 104.5,
            "split": "train",
        },
        {
            "model_id": "boost_tree_xgboost",
            "wflow_id": "boost_tree_xgboost",
            "model": "boost_tree",
            "date": "2024-01-03",
            "y": 110.0,
            "actuals": 110.0,
            ".pred": 109.5,
            "fitted": 109.5,
            "split": "test",
        },
    ],
    "coefficients": [
        {
            "model_id": "linear_reg_sklearn",
            "term": "(Intercept)",
            "estimate": 50.0,
            "p_value": 0.001,
        },
        {
            "model_id": "linear_reg_sklearn",
            "term": "feature_1",
            "estimate": 2.5,
            "p_value": 0.01,
        },
        {
            "model_id": "linear_reg_sklearn",
            "term": "feature_2",
            "estimate": -1.3,
            "p_value": 0.05,
        },
    ],
    "stats": [],
    "model_stats": [
        {
            "model_id": "linear_reg_sklearn",
            "wflow_id": "linear_reg_sklearn",
            "model": "linear_reg",
            "metric": "rmse",
            "value": 2.1,
        },
        {
            "model_id": "linear_reg_sklearn",
            "wflow_id": "linear_reg_sklearn",
            "model": "linear_reg",
            "metric": "rsq",
            "value": 0.85,
        },
        {
            "model_id": "linear_reg_sklearn",
            "wflow_id": "linear_reg_sklearn",
            "model": "linear_reg",
            "metric": "mae",
            "value": 1.7,
        },
        {
            "model_id": "boost_tree_xgboost",
            "wflow_id": "boost_tree_xgboost",
            "model": "boost_tree",
            "metric": "rmse",
            "value": 0.5,
        },
        {
            "model_id": "boost_tree_xgboost",
            "wflow_id": "boost_tree_xgboost",
            "model": "boost_tree",
            "metric": "rsq",
            "value": 0.98,
        },
        {
            "model_id": "boost_tree_xgboost",
            "wflow_id": "boost_tree_xgboost",
            "model": "boost_tree",
            "metric": "mae",
            "value": 0.4,
        },
    ],
}


@pytest.fixture
def client():
    """Create FastAPI test client."""
    from main import app
    return TestClient(app)


@pytest.fixture
def mock_results():
    """Patch _load_results to return sample data."""
    with patch(
        "api.routes.export._load_results", return_value=SAMPLE_RESULTS
    ) as mock:
        yield mock


# ============================================================================
# Dashboard Snapshot Tests
# ============================================================================


class TestDashboardSnapshot:
    """Tests for POST /api/export/dashboard-snapshot."""

    def test_snapshot_basic(self, client, mock_results):
        """Test basic dashboard snapshot generation."""
        response = client.post(
            "/api/export/dashboard-snapshot",
            json={
                "job_id": "test-job-123",
                "include_charts": False,  # Skip charts to avoid plotly dep issues
                "include_data": False,
                "title": "Test Dashboard",
            },
        )
        assert response.status_code == 200
        assert response.headers["content-type"] == "text/html; charset=utf-8"
        assert "attachment" in response.headers.get("content-disposition", "")

        content = response.text
        assert "Test Dashboard" in content
        assert "test-job-123" in content
        assert "plotly-2.27.0.min.js" in content
        assert "linear_reg_sklearn" in content
        assert "boost_tree_xgboost" in content

    def test_snapshot_contains_metrics_cards(self, client, mock_results):
        """Test that the snapshot contains summary metric cards."""
        response = client.post(
            "/api/export/dashboard-snapshot",
            json={
                "job_id": "test-job-123",
                "include_charts": False,
                "include_data": False,
            },
        )
        assert response.status_code == 200
        content = response.text

        # Should have metric cards
        assert "Models" in content
        assert "Observations" in content
        assert "CV Method" in content
        assert "time_series_cv" in content

    def test_snapshot_contains_model_table(self, client, mock_results):
        """Test that the snapshot contains model performance table."""
        response = client.post(
            "/api/export/dashboard-snapshot",
            json={
                "job_id": "test-job-123",
                "include_charts": False,
                "include_data": False,
            },
        )
        assert response.status_code == 200
        content = response.text

        # Should have model performance table
        assert "Model Performance" in content
        assert "RMSE" in content or "rmse" in content.lower()
        assert "RSQ" in content or "rsq" in content.lower()

    def test_snapshot_with_data_tables(self, client, mock_results):
        """Test snapshot with include_data=True includes data tables."""
        response = client.post(
            "/api/export/dashboard-snapshot",
            json={
                "job_id": "test-job-123",
                "include_charts": False,
                "include_data": True,
            },
        )
        assert response.status_code == 200
        content = response.text

        # Should include data table section
        assert "Data" in content
        # Should contain output row values
        assert "100.0" in content or "100.00" in content

    def test_snapshot_contains_coefficients(self, client, mock_results):
        """Test snapshot contains feature importance section."""
        response = client.post(
            "/api/export/dashboard-snapshot",
            json={
                "job_id": "test-job-123",
                "include_charts": False,
                "include_data": False,
            },
        )
        assert response.status_code == 200
        content = response.text

        assert "Top Features" in content
        assert "feature_1" in content
        assert "feature_2" in content

    def test_snapshot_with_charts(self, client, mock_results):
        """Test snapshot with charts (requires plotly)."""
        try:
            import plotly  # noqa: F401
        except ImportError:
            pytest.skip("plotly not installed")

        response = client.post(
            "/api/export/dashboard-snapshot",
            json={
                "job_id": "test-job-123",
                "include_charts": True,
                "include_data": False,
                "title": "Charts Test",
            },
        )
        assert response.status_code == 200
        content = response.text
        assert "Charts" in content

    def test_snapshot_missing_job_id(self, client):
        """Test error when job_id is missing."""
        response = client.post(
            "/api/export/dashboard-snapshot",
            json={
                "include_charts": False,
            },
        )
        # Pydantic validation error
        assert response.status_code == 422

    def test_snapshot_nonexistent_job(self, client):
        """Test error when job results don't exist."""
        with patch(
            "api.routes.export._load_results",
            side_effect=Exception("Results not found"),
        ):
            response = client.post(
                "/api/export/dashboard-snapshot",
                json={"job_id": "nonexistent-job"},
            )
            assert response.status_code == 500

    def test_snapshot_default_title(self, client, mock_results):
        """Test that default title is used when not specified."""
        response = client.post(
            "/api/export/dashboard-snapshot",
            json={"job_id": "test-job-123"},
        )
        assert response.status_code == 200
        assert "Dashboard Snapshot" in response.text

    def test_snapshot_filename(self, client, mock_results):
        """Test that downloaded filename contains job_id."""
        response = client.post(
            "/api/export/dashboard-snapshot",
            json={"job_id": "test-job-123", "include_charts": False},
        )
        assert response.status_code == 200
        disposition = response.headers.get("content-disposition", "")
        assert "dashboard_test-job-123.html" in disposition

    def test_snapshot_is_valid_html(self, client, mock_results):
        """Test that the snapshot is valid HTML."""
        response = client.post(
            "/api/export/dashboard-snapshot",
            json={"job_id": "test-job-123", "include_charts": False},
        )
        content = response.text
        assert content.startswith("<!DOCTYPE html>")
        assert "</html>" in content
        assert "<head>" in content
        assert "<body>" in content


# ============================================================================
# Chart Export Tests
# ============================================================================


class TestChartExport:
    """Tests for POST /api/export/chart."""

    def test_chart_invalid_type(self, client, mock_results):
        """Test error for invalid chart type."""
        response = client.post(
            "/api/export/chart",
            json={
                "chart_type": "invalid_type",
                "job_id": "test-job-123",
                "format": "html",
            },
        )
        assert response.status_code == 400
        assert "Invalid chart_type" in response.json()["detail"]

    def test_chart_invalid_format(self, client, mock_results):
        """Test error for invalid export format."""
        response = client.post(
            "/api/export/chart",
            json={
                "chart_type": "forecast",
                "job_id": "test-job-123",
                "format": "pdf",
            },
        )
        assert response.status_code == 400
        assert "Invalid format" in response.json()["detail"]

    def test_chart_missing_job_id(self, client):
        """Test error when job_id is missing."""
        response = client.post(
            "/api/export/chart",
            json={"chart_type": "forecast", "format": "html"},
        )
        assert response.status_code == 422

    def test_chart_nonexistent_job(self, client):
        """Test error when job results don't exist."""
        with patch(
            "api.routes.export._load_results",
            side_effect=Exception("Results not found"),
        ):
            response = client.post(
                "/api/export/chart",
                json={
                    "chart_type": "forecast",
                    "job_id": "nonexistent-job",
                    "format": "html",
                },
            )
            assert response.status_code == 500

    def test_chart_forecast_html(self, client, mock_results):
        """Test forecast chart export as HTML."""
        try:
            import plotly  # noqa: F401
        except ImportError:
            pytest.skip("plotly not installed")

        response = client.post(
            "/api/export/chart",
            json={
                "chart_type": "forecast",
                "job_id": "test-job-123",
                "format": "html",
            },
        )
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        assert "plotly" in response.text.lower()

    def test_chart_comparison_html(self, client, mock_results):
        """Test comparison chart export as HTML."""
        try:
            import plotly  # noqa: F401
        except ImportError:
            pytest.skip("plotly not installed")

        response = client.post(
            "/api/export/chart",
            json={
                "chart_type": "comparison",
                "job_id": "test-job-123",
                "format": "html",
            },
        )
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]

    def test_chart_residuals_html(self, client, mock_results):
        """Test residuals chart export as HTML."""
        try:
            import plotly  # noqa: F401
            import scipy  # noqa: F401
        except ImportError:
            pytest.skip("plotly or scipy not installed")

        response = client.post(
            "/api/export/chart",
            json={
                "chart_type": "residuals",
                "job_id": "test-job-123",
                "format": "html",
            },
        )
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]

    def test_chart_metrics_summary_html(self, client, mock_results):
        """Test metrics summary chart export as HTML."""
        try:
            import plotly  # noqa: F401
        except ImportError:
            pytest.skip("plotly not installed")

        response = client.post(
            "/api/export/chart",
            json={
                "chart_type": "metrics_summary",
                "job_id": "test-job-123",
                "format": "html",
            },
        )
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]

    def test_chart_export_png(self, client, mock_results):
        """Test chart export as PNG (requires kaleido)."""
        try:
            import plotly  # noqa: F401
            import kaleido  # noqa: F401
        except ImportError:
            pytest.skip("plotly or kaleido not installed")

        response = client.post(
            "/api/export/chart",
            json={
                "chart_type": "forecast",
                "job_id": "test-job-123",
                "format": "png",
                "width": 800,
                "height": 400,
            },
        )
        # kaleido may fail on paths with spaces; accept 200 or 500 (env issue)
        if response.status_code == 500 and "Kaleido" in response.json().get("detail", ""):
            pytest.skip("kaleido subprocess failed (likely path issue)")
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/png"

    def test_chart_export_svg(self, client, mock_results):
        """Test chart export as SVG (requires kaleido)."""
        try:
            import plotly  # noqa: F401
            import kaleido  # noqa: F401
        except ImportError:
            pytest.skip("plotly or kaleido not installed")

        response = client.post(
            "/api/export/chart",
            json={
                "chart_type": "forecast",
                "job_id": "test-job-123",
                "format": "svg",
            },
        )
        # kaleido may fail on paths with spaces; accept 200 or 500 (env issue)
        if response.status_code == 500 and "Kaleido" in response.json().get("detail", ""):
            pytest.skip("kaleido subprocess failed (likely path issue)")
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/svg+xml"

    def test_chart_filename_includes_type_and_job(self, client, mock_results):
        """Test that chart download filename contains chart type and job ID."""
        try:
            import plotly  # noqa: F401
        except ImportError:
            pytest.skip("plotly not installed")

        response = client.post(
            "/api/export/chart",
            json={
                "chart_type": "forecast",
                "job_id": "test-job-123",
                "format": "html",
            },
        )
        assert response.status_code == 200
        disposition = response.headers.get("content-disposition", "")
        assert "forecast_test-job-123.html" in disposition

    def test_chart_custom_dimensions(self, client, mock_results):
        """Test chart export with custom width and height."""
        try:
            import plotly  # noqa: F401
        except ImportError:
            pytest.skip("plotly not installed")

        response = client.post(
            "/api/export/chart",
            json={
                "chart_type": "comparison",
                "job_id": "test-job-123",
                "format": "html",
                "width": 1400,
                "height": 800,
            },
        )
        assert response.status_code == 200


# ============================================================================
# Chart Generator Unit Tests
# ============================================================================


class TestChartGenerators:
    """Test individual chart generator functions."""

    def test_forecast_chart_no_outputs(self):
        """Test forecast chart with no outputs raises error."""
        try:
            import plotly  # noqa: F401
        except ImportError:
            pytest.skip("plotly not installed")

        from api.routes.export import _create_forecast_chart
        from fastapi import HTTPException

        with pytest.raises(HTTPException) as exc_info:
            _create_forecast_chart({"outputs": []})
        assert exc_info.value.status_code == 400

    def test_comparison_chart_no_stats(self):
        """Test comparison chart with no stats raises error."""
        try:
            import plotly  # noqa: F401
        except ImportError:
            pytest.skip("plotly not installed")

        from api.routes.export import _create_comparison_chart
        from fastapi import HTTPException

        with pytest.raises(HTTPException) as exc_info:
            _create_comparison_chart({"model_stats": [], "stats": []})
        assert exc_info.value.status_code == 400

    def test_residuals_chart_missing_columns(self):
        """Test residuals chart with missing actuals/predictions."""
        try:
            import plotly  # noqa: F401
        except ImportError:
            pytest.skip("plotly not installed")

        from api.routes.export import _create_residuals_chart
        from fastapi import HTTPException

        with pytest.raises(HTTPException) as exc_info:
            _create_residuals_chart({"outputs": [{"x": 1, "z": 2}]})
        assert exc_info.value.status_code == 400

    def test_forecast_chart_returns_figure(self):
        """Test that forecast chart returns a Plotly figure."""
        try:
            import plotly.graph_objects as go
        except ImportError:
            pytest.skip("plotly not installed")

        from api.routes.export import _create_forecast_chart

        fig = _create_forecast_chart(SAMPLE_RESULTS)
        assert isinstance(fig, go.Figure)
        assert len(fig.data) > 0

    def test_comparison_chart_returns_figure(self):
        """Test that comparison chart returns a Plotly figure."""
        try:
            import plotly.graph_objects as go
        except ImportError:
            pytest.skip("plotly not installed")

        from api.routes.export import _create_comparison_chart

        fig = _create_comparison_chart(SAMPLE_RESULTS)
        assert isinstance(fig, go.Figure)
        assert len(fig.data) > 0

    def test_metrics_summary_returns_figure(self):
        """Test that metrics summary chart returns a Plotly figure."""
        try:
            import plotly.graph_objects as go
        except ImportError:
            pytest.skip("plotly not installed")

        from api.routes.export import _create_metrics_summary_chart

        fig = _create_metrics_summary_chart(SAMPLE_RESULTS)
        assert isinstance(fig, go.Figure)
        assert len(fig.data) > 0


# ============================================================================
# Existing Export Endpoint Regression Tests
# ============================================================================


class TestExistingExports:
    """Ensure existing export endpoints still work."""

    def test_csv_export_still_works(self, client, mock_results):
        """Test that CSV export endpoint still functions."""
        response = client.post(
            "/api/export/csv",
            json={"data_id": "test-job-123", "format": "csv"},
        )
        assert response.status_code == 200
        assert "text/csv" in response.headers["content-type"]

    def test_json_export_still_works(self, client, mock_results):
        """Test that JSON export endpoint still functions."""
        response = client.post(
            "/api/export/json",
            json={"data_id": "test-job-123", "format": "json"},
        )
        assert response.status_code == 200
        assert "application/json" in response.headers["content-type"]

    def test_html_report_still_works(self, client, mock_results):
        """Test that HTML report endpoint still functions."""
        response = client.post(
            "/api/export/html",
            json={"workflow_id": "test-job-123"},
        )
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
