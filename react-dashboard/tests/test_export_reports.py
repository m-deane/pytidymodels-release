"""
End-to-end tests for the backend export *report* routes.

Agent D surface: BACKEND EXPORT ROUTES (use case 9 — exports) plus robustness to
the data shapes from use cases (3) grouped/nested, (4) tuning/CV-summary/rank-only,
(6) classification, and (7) missing/null fields & empty results.

These tests drive the REAL FastAPI route handlers via ``TestClient``:
    POST /api/export/{csv,json,html,pdf,pptx,dashboard-snapshot}

They do NOT monkeypatch the report-generator functions. Instead, realistic
result payloads are written to the genuine ``RESULTS_DIR`` so the real
``_load_results`` loader (including its normalization) runs end-to-end, exactly
as it would for an on-disk workflow result. Where an on-disk result already
exists it is loaded and exercised directly.

The payloads match the loader's output schema observed on disk:
  - outputs rows use ``actuals``/``fitted``/``forecast``/``residuals`` (regression)
    or ``.pred_class`` (classification), with ``date``/``group``/``model_id``.
  - coefficients use ``variable``/``coefficient`` (sklearn) OR ``term``/``estimate``.
  - model_stats are long-format: ``metric``/``value``/``split`` per row.
"""

import json
import sys
import uuid
from pathlib import Path

import pytest

# Add backend to path (mirrors test_export.py)
backend_dir = Path(__file__).parent.parent / "backend"
sys.path.insert(0, str(backend_dir))

from fastapi.testclient import TestClient  # noqa: E402

from config import settings  # noqa: E402
from api.routes import export as export_mod  # noqa: E402

# Plotly's default-template colourway leaks these hexes into a figure unless the
# export theme explicitly drops the template. Their PRESENCE in an export means
# the canonical emerald/slate theme was NOT applied (R2 regression sentinel).
DEFAULT_PLOTLY_COLORWAY_HEXES = (
    "636efa",  # plotly default blue
    "ef553b",  # plotly default red
    "00cc96",  # plotly default green
    "ab63fa",  # plotly default purple
)


# ============================================================================
# Result payloads matching the real on-disk loader schema
# ============================================================================

# (3) Grouped / per-group nested regression result — two groups, long-format
# model_stats, sklearn-style coefficients (variable/coefficient, NOT term/estimate).
GROUPED_RESULT = {
    "metadata": {
        "n_workflows": 2,
        "n_models": 1,
        "cv_type": "vfold_cv",
        "tuning_method": "none",
        "execution_time_seconds": 3.4,
    },
    "outputs": [
        {
            "date": "2024-01-01", "group": "north", "actuals": 100.0,
            "fitted": 98.5, "forecast": None, "residuals": 1.5,
            "split": "train", "model": "linear_reg",
            "wflow_id": "formula_1_linear_reg", "model_id": "formula_1_linear_reg | linear_reg",
        },
        {
            "date": "2024-01-02", "group": "north", "actuals": 110.0,
            "fitted": 108.0, "forecast": None, "residuals": 2.0,
            "split": "test", "model": "linear_reg",
            "wflow_id": "formula_1_linear_reg", "model_id": "formula_1_linear_reg | linear_reg",
        },
        {
            "date": "2024-01-01", "group": "south", "actuals": 50.0,
            "fitted": 49.0, "forecast": None, "residuals": 1.0,
            "split": "train", "model": "linear_reg",
            "wflow_id": "formula_1_linear_reg", "model_id": "formula_1_linear_reg | linear_reg",
        },
    ],
    "coefficients": [
        {
            "group": "north", "variable": "(Intercept)", "coefficient": 10.0,
            "std_error": 1.2, "p_value": 0.001, "model": "linear_reg",
            "wflow_id": "formula_1_linear_reg", "model_id": "formula_1_linear_reg | linear_reg",
        },
        {
            "group": "north", "variable": "x1", "coefficient": 2.5,
            "std_error": 0.3, "p_value": 0.02, "model": "linear_reg",
            "wflow_id": "formula_1_linear_reg", "model_id": "formula_1_linear_reg | linear_reg",
        },
    ],
    "stats": [],
    "model_stats": [
        {
            "wflow_id": "formula_1_linear_reg", "group": "north", "metric": "rmse",
            "value": 2.1, "split": "train", "model": "linear_reg",
            "model_id": "formula_1_linear_reg | linear_reg",
        },
        {
            "wflow_id": "formula_1_linear_reg", "group": "north", "metric": "rsq",
            "value": 0.88, "split": "train", "model": "linear_reg",
            "model_id": "formula_1_linear_reg | linear_reg",
        },
        {
            "wflow_id": "formula_1_linear_reg", "group": "south", "metric": "rmse",
            "value": 1.0, "split": "train", "model": "linear_reg",
            "model_id": "formula_1_linear_reg | linear_reg",
        },
    ],
}

# (4) Tuning / CV-summary / rank-only result — NO per-observation outputs and NO
# coefficients; model_stats carry only aggregate metrics. ``tuning_method`` is set
# so the loader's normalization labels these as CV.
RANK_ONLY_RESULT = {
    "metadata": {
        "cv_type": "time_series_cv",
        "cv_folds": 5,
        "tuning_method": "grid",
        # execution_time_seconds deliberately present but None (use case 7).
        "execution_time_seconds": None,
    },
    "outputs": [],
    "coefficients": [],
    "stats": [],
    "model_stats": [
        {"model_id": "boost_tree_xgboost", "wflow_id": "boost_tree_xgboost",
         "model": "boost_tree", "metric": "rmse", "value": 0.5},
        {"model_id": "boost_tree_xgboost", "wflow_id": "boost_tree_xgboost",
         "model": "boost_tree", "metric": "rsq", "value": 0.97},
        {"model_id": "linear_reg_sklearn", "wflow_id": "linear_reg_sklearn",
         "model": "linear_reg", "metric": "rmse", "value": 2.1},
        {"model_id": "linear_reg_sklearn", "wflow_id": "linear_reg_sklearn",
         "model": "linear_reg", "metric": "rsq", "value": 0.85},
    ],
}

# (6) Classification result — predictions are class labels under ``.pred_class``;
# no numeric prediction column, no residuals, no regression metrics.
CLASSIFICATION_RESULT = {
    "metadata": {"cv_type": "vfold_cv", "tuning_method": "none"},
    "outputs": [
        {"date": "2024-01-01", "actuals": "A", ".pred_class": "A",
         "fitted": "A", "split": "test", "model": "naive_bayes",
         "model_id": "naive_bayes", "wflow_id": "naive_bayes"},
        {"date": "2024-01-02", "actuals": "B", ".pred_class": "A",
         "fitted": "A", "split": "test", "model": "naive_bayes",
         "model_id": "naive_bayes", "wflow_id": "naive_bayes"},
        {"date": "2024-01-03", "actuals": "B", ".pred_class": "B",
         "fitted": "B", "split": "test", "model": "naive_bayes",
         "model_id": "naive_bayes", "wflow_id": "naive_bayes"},
    ],
    "coefficients": [],
    "stats": [],
    "model_stats": [
        {"model_id": "naive_bayes", "wflow_id": "naive_bayes",
         "model": "naive_bayes", "metric": "accuracy", "value": 0.67},
    ],
}

# (7a) Fully empty result — every table empty, empty metadata.
EMPTY_RESULT = {
    "metadata": {},
    "outputs": [],
    "coefficients": [],
    "stats": [],
    "model_stats": [],
}

# (7b) Sparse/null fields — coefficient with a null estimate, null std_error,
# and a numeric prediction column with some null values.
NULL_FIELDS_RESULT = {
    "metadata": {"cv_type": "vfold_cv", "tuning_method": "none",
                 "execution_time_seconds": None},
    "outputs": [
        {"date": "2024-01-01", "actuals": 10.0, "fitted": 9.5,
         "forecast": None, "residuals": 0.5, "split": "train",
         "model": "linear_reg", "model_id": "linear_reg", "wflow_id": "linear_reg"},
        {"date": "2024-01-02", "actuals": None, "fitted": None,
         "forecast": 12.0, "residuals": None, "split": "test",
         "model": "linear_reg", "model_id": "linear_reg", "wflow_id": "linear_reg"},
    ],
    "coefficients": [
        {"term": "(Intercept)", "estimate": 5.0, "std_error": None, "p_value": None,
         "model_id": "linear_reg"},
        # estimate is None — must not crash abs()/nlargest.
        {"term": "x_dropped", "estimate": None, "std_error": None, "p_value": None,
         "model_id": "linear_reg"},
        {"term": "x1", "estimate": 2.0, "std_error": 0.4, "p_value": 0.03,
         "model_id": "linear_reg"},
    ],
    "stats": [],
    "model_stats": [
        {"model_id": "linear_reg", "wflow_id": "linear_reg", "model": "linear_reg",
         "metric": "rmse", "value": None},
    ],
}

# (1)/(5) Single-model time-series forecast result — term/estimate coefficients,
# a date axis and a forecast split.
SINGLE_TS_RESULT = {
    "metadata": {"cv_type": "time_series_cv", "cv_folds": 3,
                 "tuning_method": "none", "execution_time_seconds": 8.2},
    "outputs": [
        {"date": "2024-01-01", "actuals": 100.0, "fitted": 98.0, "forecast": None,
         "residuals": 2.0, "split": "train", "model": "linear_reg",
         "model_id": "linear_reg", "wflow_id": "linear_reg"},
        {"date": "2024-01-02", "actuals": 105.0, "fitted": 104.0, "forecast": None,
         "residuals": 1.0, "split": "train", "model": "linear_reg",
         "model_id": "linear_reg", "wflow_id": "linear_reg"},
        {"date": "2024-01-03", "actuals": None, "fitted": None, "forecast": 110.0,
         "residuals": None, "split": "forecast", "model": "linear_reg",
         "model_id": "linear_reg", "wflow_id": "linear_reg"},
    ],
    "coefficients": [
        {"term": "(Intercept)", "estimate": 50.0, "p_value": 0.001, "model_id": "linear_reg"},
        {"term": "trend", "estimate": 5.0, "p_value": 0.01, "model_id": "linear_reg"},
    ],
    "stats": [],
    "model_stats": [
        {"model_id": "linear_reg", "wflow_id": "linear_reg", "model": "linear_reg",
         "metric": "rmse", "value": 1.5},
    ],
}


# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture(scope="module")
def client():
    """Real FastAPI app + test client (no patching of the app)."""
    from main import app
    return TestClient(app)


@pytest.fixture
def on_disk_result():
    """Write a result payload to the genuine RESULTS_DIR and return its job_id.

    The real ``_load_results`` reads ``{job_id}.json`` from RESULTS_DIR, so this
    exercises the true loader + route handler. Cleans up the file (and any
    PDF/PPTX artifacts produced under that job_id) afterward, and evicts the
    in-process results cache so each test starts clean.
    """
    created = []

    def _write(payload):
        job_id = f"export_rep_test_{uuid.uuid4().hex}"
        path = settings.RESULTS_DIR / f"{job_id}.json"
        with open(path, "w") as f:
            json.dump(payload, f)
        created.append(job_id)
        return job_id

    yield _write

    # Cleanup files and cache entries.
    try:
        from api.routes.results import _results_cache
    except Exception:  # pragma: no cover - defensive
        _results_cache = {}

    for job_id in created:
        _results_cache.pop(job_id, None)
        for suffix in (".json", ".pdf.json", ".pptx.json"):
            p = settings.RESULTS_DIR / f"report_{job_id}{suffix}"
            if p.exists():
                p.unlink()
        p = settings.RESULTS_DIR / f"{job_id}.json"
        if p.exists():
            p.unlink()


# ============================================================================
# HTML report endpoint  (POST /api/export/html)
# ============================================================================


class TestHtmlReportEndpoint:
    """POST /api/export/html drives _generate_dashboard_snapshot via the real loader."""

    def test_html_grouped_complete_document(self, client, on_disk_result):
        """(3) Grouped result: 200, text/html, complete HTML doc with sections."""
        job_id = on_disk_result(GROUPED_RESULT)
        resp = client.post("/api/export/html", json={"workflow_id": job_id})
        assert resp.status_code == 200
        assert "text/html" in resp.headers["content-type"]
        body = resp.text
        assert body.startswith("<!DOCTYPE html>")
        assert "</html>" in body
        # Section / structural headers present. The HTML endpoint routes through
        # the dashboard-snapshot generator, whose load-bearing section for a
        # grouped/multi-model result is the Model Performance table.
        assert "Model Performance" in body
        # Metric headers surfaced (long-format model_stats aggregated to columns).
        assert "RMSE" in body
        # Content disposition attachment with job-scoped filename.
        assert f"report_{job_id}.html" in resp.headers.get("content-disposition", "")

    def test_html_term_estimate_coefficients_render_features(self, client, on_disk_result):
        """term/estimate-shaped coefficients DO render a Top Features section in HTML."""
        job_id = on_disk_result(SINGLE_TS_RESULT)
        resp = client.post("/api/export/html", json={"workflow_id": job_id})
        assert resp.status_code == 200
        body = resp.text
        assert "Top Features" in body
        assert "trend" in body

    def test_html_rank_only_no_500(self, client, on_disk_result):
        """(4) Rank-only/CV-summary (no outputs/coefficients) must not 500."""
        job_id = on_disk_result(RANK_ONLY_RESULT)
        resp = client.post("/api/export/html", json={"workflow_id": job_id})
        assert resp.status_code == 200
        assert "Model Performance" in resp.text

    def test_html_classification_no_500(self, client, on_disk_result):
        """(6) Classification (label predictions, no numeric pred) must not 500."""
        job_id = on_disk_result(CLASSIFICATION_RESULT)
        resp = client.post("/api/export/html", json={"workflow_id": job_id})
        assert resp.status_code == 200
        assert resp.text.startswith("<!DOCTYPE html>")

    def test_html_empty_result_no_500(self, client, on_disk_result):
        """(7) Completely empty result still returns a well-formed HTML doc."""
        job_id = on_disk_result(EMPTY_RESULT)
        resp = client.post("/api/export/html", json={"workflow_id": job_id})
        assert resp.status_code == 200
        body = resp.text
        assert body.startswith("<!DOCTYPE html>")
        assert "</html>" in body

    def test_html_null_fields_no_500(self, client, on_disk_result):
        """(7) Null estimate / null execution_time / null prediction rows must not 500."""
        job_id = on_disk_result(NULL_FIELDS_RESULT)
        resp = client.post("/api/export/html", json={"workflow_id": job_id})
        assert resp.status_code == 200
        # Null execution time renders as 0.0s rather than crashing the :.1f format.
        assert "0.0s" in resp.text

    def test_html_nonexistent_job_returns_500(self, client):
        """Unknown job id surfaces as an error (loader raises, handler maps it)."""
        resp = client.post(
            "/api/export/html",
            json={"workflow_id": "definitely_not_a_real_job_id_zzz"},
        )
        assert resp.status_code in (404, 500)


# ============================================================================
# Dashboard snapshot endpoint  (POST /api/export/dashboard-snapshot)
# ============================================================================


class TestDashboardSnapshotEndpoint:
    """POST /api/export/dashboard-snapshot — embeds Plotly, tolerates all shapes."""

    def test_snapshot_grouped_embeds_plotly(self, client, on_disk_result):
        """(3) Grouped: 200, embeds Plotly script, contains metric cards + table."""
        job_id = on_disk_result(GROUPED_RESULT)
        resp = client.post(
            "/api/export/dashboard-snapshot",
            json={"job_id": job_id, "include_charts": True, "include_data": True},
        )
        assert resp.status_code == 200
        assert "text/html" in resp.headers["content-type"]
        body = resp.text
        assert "plotly-2.27.0.min.js" in body
        assert "Models" in body and "Observations" in body
        assert "Model Performance" in body

    def test_snapshot_classification_charts_no_raise(self, client, on_disk_result):
        """(6) Classification with charts on: chart generators that can't build are
        skipped (not raised), so the endpoint still returns 200."""
        job_id = on_disk_result(CLASSIFICATION_RESULT)
        resp = client.post(
            "/api/export/dashboard-snapshot",
            json={"job_id": job_id, "include_charts": True, "include_data": False},
        )
        assert resp.status_code == 200
        assert resp.text.startswith("<!DOCTYPE html>")

    def test_snapshot_empty_with_charts_no_500(self, client, on_disk_result):
        """(7) Empty result with charts requested: all charts skip cleanly, 200."""
        job_id = on_disk_result(EMPTY_RESULT)
        resp = client.post(
            "/api/export/dashboard-snapshot",
            json={"job_id": job_id, "include_charts": True, "include_data": True},
        )
        assert resp.status_code == 200
        assert "</html>" in resp.text

    def test_snapshot_null_exec_time_renders(self, client, on_disk_result):
        """(7) Null execution_time_seconds renders 0.0s instead of 500ing."""
        job_id = on_disk_result(NULL_FIELDS_RESULT)
        resp = client.post(
            "/api/export/dashboard-snapshot",
            json={"job_id": job_id, "include_charts": False},
        )
        assert resp.status_code == 200
        assert "0.0s" in resp.text

    def test_snapshot_ts_forecast_split(self, client, on_disk_result):
        """(5) Time-series forecast result with a forecast split renders fine."""
        job_id = on_disk_result(SINGLE_TS_RESULT)
        resp = client.post(
            "/api/export/dashboard-snapshot",
            json={"job_id": job_id, "include_charts": True, "include_data": True},
        )
        assert resp.status_code == 200
        body = resp.text
        assert "trend" in body  # term/estimate coefficient surfaced in Top Features


# ============================================================================
# PDF / PPTX structured-JSON endpoints
# ============================================================================


class TestPdfPptxEndpoints:
    """POST /api/export/{pdf,pptx} — return ExportResult JSON or 501 if dep absent."""

    def _assert_export_result_or_501(self, resp):
        # reportlab / python-pptx may be absent -> 501 is the documented behavior.
        if resp.status_code == 501:
            assert "not yet implemented" in resp.json()["detail"].lower()
            return None
        assert resp.status_code == 200
        body = resp.json()
        assert "filename" in body and "content_type" in body
        assert "size" in body and "download_url" in body
        assert body["size"] > 0
        return body

    def test_pdf_grouped(self, client, on_disk_result):
        """(3) Grouped result PDF export returns structured JSON (or 501)."""
        job_id = on_disk_result(GROUPED_RESULT)
        resp = client.post("/api/export/pdf", json={"workflow_id": job_id})
        self._assert_export_result_or_501(resp)

    def test_pdf_rank_only(self, client, on_disk_result):
        """(4) Rank-only PDF export: sparse data still well-formed (or 501)."""
        job_id = on_disk_result(RANK_ONLY_RESULT)
        resp = client.post("/api/export/pdf", json={"workflow_id": job_id})
        self._assert_export_result_or_501(resp)

    def test_pdf_null_fields(self, client, on_disk_result):
        """(7) Null estimate / null exec time PDF export must not 500 (or 501)."""
        job_id = on_disk_result(NULL_FIELDS_RESULT)
        resp = client.post("/api/export/pdf", json={"workflow_id": job_id})
        self._assert_export_result_or_501(resp)

    def test_pptx_classification(self, client, on_disk_result):
        """(6) Classification PPTX export returns structured JSON (or 501)."""
        job_id = on_disk_result(CLASSIFICATION_RESULT)
        resp = client.post("/api/export/pptx", json={"workflow_id": job_id})
        self._assert_export_result_or_501(resp)

    def test_pptx_empty(self, client, on_disk_result):
        """(7) Empty result PPTX export still well-formed (or 501)."""
        job_id = on_disk_result(EMPTY_RESULT)
        resp = client.post("/api/export/pptx", json={"workflow_id": job_id})
        self._assert_export_result_or_501(resp)

    def test_pdf_written_json_is_parseable(self, client, on_disk_result):
        """When reportlab IS installed, the written .pdf.json is valid structured JSON."""
        job_id = on_disk_result(GROUPED_RESULT)
        resp = client.post("/api/export/pdf", json={"workflow_id": job_id})
        body = self._assert_export_result_or_501(resp)
        if body is None:
            pytest.skip("reportlab not installed (501)")
        out_path = settings.RESULTS_DIR / body["filename"]
        assert out_path.exists()
        with open(out_path) as f:
            data = json.load(f)
        assert "sections" in data and isinstance(data["sections"], list)
        section_types = {s["type"] for s in data["sections"]}
        assert "summary" in section_types


# ============================================================================
# CSV / JSON table exports of result tables  (POST /api/export/{csv,json})
# ============================================================================


class TestCsvJsonTableExports:
    """CSV/JSON export of outputs/coefficients/model_stats tables, incl. empty frames."""

    def test_csv_outputs_grouped(self, client, on_disk_result):
        """(3) CSV export of grouped outputs table."""
        job_id = on_disk_result(GROUPED_RESULT)
        resp = client.post(
            "/api/export/csv",
            json={"data_id": job_id, "format": "csv", "options": {"table": "outputs"}},
        )
        assert resp.status_code == 200
        assert "text/csv" in resp.headers["content-type"]
        assert "north" in resp.text  # group value present

    def test_csv_coefficients_table(self, client, on_disk_result):
        """CSV export of the coefficients table."""
        job_id = on_disk_result(GROUPED_RESULT)
        resp = client.post(
            "/api/export/csv",
            json={"data_id": job_id, "format": "csv", "options": {"table": "coefficients"}},
        )
        assert resp.status_code == 200
        assert "variable" in resp.text or "x1" in resp.text

    def test_csv_empty_outputs_frame(self, client, on_disk_result):
        """(7) CSV export when outputs is empty returns 200 (empty frame, no crash)."""
        job_id = on_disk_result(RANK_ONLY_RESULT)  # outputs == []
        resp = client.post(
            "/api/export/csv",
            json={"data_id": job_id, "format": "csv", "options": {"table": "outputs"}},
        )
        assert resp.status_code == 200
        assert "text/csv" in resp.headers["content-type"]

    def test_csv_unknown_table_400(self, client, on_disk_result):
        """An unrecognised table name is a 400 (not a 500)."""
        job_id = on_disk_result(GROUPED_RESULT)
        resp = client.post(
            "/api/export/csv",
            json={"data_id": job_id, "format": "csv", "options": {"table": "bogus"}},
        )
        assert resp.status_code == 400

    def test_json_model_stats_table(self, client, on_disk_result):
        """(4) JSON export of the model_stats table (rank-only)."""
        job_id = on_disk_result(RANK_ONLY_RESULT)
        resp = client.post(
            "/api/export/json",
            json={"data_id": job_id, "format": "json", "options": {"table": "model_stats"}},
        )
        assert resp.status_code == 200
        assert "application/json" in resp.headers["content-type"]
        payload = json.loads(resp.text)
        assert isinstance(payload, list) and len(payload) >= 1
        assert payload[0]["metric"] in {"rmse", "rsq"}

    def test_json_empty_coefficients_frame(self, client, on_disk_result):
        """(7) JSON export of an empty coefficients table returns 200, '[]'."""
        job_id = on_disk_result(CLASSIFICATION_RESULT)  # coefficients == []
        resp = client.post(
            "/api/export/json",
            json={"data_id": job_id, "format": "json", "options": {"table": "coefficients"}},
        )
        assert resp.status_code == 200
        payload = json.loads(resp.text)
        assert payload == []


# ============================================================================
# Use real on-disk results if any are present (no construction at all)
# ============================================================================


class TestRealOnDiskResults:
    """Exercise the handlers against genuine result files already in RESULTS_DIR."""

    def _find_populated_result(self):
        """Return a job_id of a genuine on-disk result that has at least model_stats.

        Prefers a fully-populated result (model_stats AND outputs) but falls back
        to a model_stats-only result so the real handler is still exercised against
        a real file when only sparse results are on disk.
        """
        import os
        import glob

        full = []
        stats_only = []
        for p in glob.glob(str(settings.RESULTS_DIR / "*.json")):
            name = os.path.basename(p)
            if name.startswith("report_") or name.startswith("export_rep_test_"):
                continue
            try:
                size = os.path.getsize(p)
                if size > 3_000_000:
                    continue
                with open(p) as f:
                    d = json.load(f)
            except Exception:
                continue
            if not d.get("model_stats"):
                continue
            job_id = name[: -len(".json")]
            if d.get("outputs"):
                full.append(job_id)
            else:
                stats_only.append(job_id)
        if full:
            return full[0]
        return stats_only[0] if stats_only else None

    def test_real_result_html_and_snapshot(self, client):
        """If a populated on-disk result exists, both HTML + snapshot return 200."""
        job_id = self._find_populated_result()
        if job_id is None:
            pytest.skip("no populated on-disk result available")

        html_resp = client.post("/api/export/html", json={"workflow_id": job_id})
        assert html_resp.status_code == 200
        assert html_resp.text.startswith("<!DOCTYPE html>")

        snap_resp = client.post(
            "/api/export/dashboard-snapshot",
            json={"job_id": job_id, "include_charts": False},
        )
        assert snap_resp.status_code == 200
        body = snap_resp.text
        assert body.startswith("<!DOCTYPE html>")
        assert "</html>" in body and "<body>" in body


# ============================================================================
# R2 — Server HTML/snapshot export THEME PARITY
# ============================================================================
#
# These tests assert that the server-rendered export carries the canonical
# emerald/slate redesign theme (py_visualize emerald_dark + roadmap §2.1) and
# does NOT leak Plotly's raw default template. They are deliberately colour-
# assertive: a regression that reintroduces `template="plotly_dark"` or drops
# the explicit theme would reintroduce the default `#636efa`-family colourway
# and these tests would fail.


def _assert_no_default_plotly_template(body: str):
    """Fail if the export leaks Plotly's default template colourway."""
    low = body.lower()
    for hexv in DEFAULT_PLOTLY_COLORWAY_HEXES:
        assert hexv not in low, f"raw default Plotly colour #{hexv} leaked into export"
    # The dark Plotly template name must never appear (it was the old approach).
    assert "plotly_dark" not in low


class TestExportThemeHelpers:
    """Unit-level guarantees on the export theme helpers (no HTTP)."""

    def test_resolve_theme_defaults_to_dark(self):
        assert export_mod._resolve_export_theme(None) is export_mod.EXPORT_THEME_DARK
        assert export_mod._resolve_export_theme("dark") is export_mod.EXPORT_THEME_DARK
        # Unknown name falls back to dark (must never raise -> never 500s).
        assert export_mod._resolve_export_theme("nonsense") is export_mod.EXPORT_THEME_DARK

    def test_resolve_theme_light(self):
        assert export_mod._resolve_export_theme("light") is export_mod.EXPORT_THEME_LIGHT
        assert export_mod._resolve_export_theme("LIGHT") is export_mod.EXPORT_THEME_LIGHT

    def test_series_colorway_is_okabe_ito(self):
        # Canonical first colour is Okabe-Ito blue, NOT the Plotly default blue.
        assert export_mod.EXPORT_SERIES_COLORWAY[0].lower() == "#0072b2"
        assert "#636efa" not in [c.lower() for c in export_mod.EXPORT_SERIES_COLORWAY]

    def test_apply_theme_sets_template_none_and_dark_palette(self):
        import plotly.graph_objects as go

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[1, 2, 3], y=[1, 2, 3], mode="lines"))
        export_mod._apply_export_theme(fig, title="t", width=400, height=300)
        lay = fig.layout
        # Default Plotly template is explicitly dropped.
        assert lay.template.layout.colorway is None
        # Emerald/slate dark surfaces + Okabe-Ito colourway are applied.
        assert lay.paper_bgcolor == export_mod.EXPORT_THEME_DARK["paper"]
        assert lay.plot_bgcolor == export_mod.EXPORT_THEME_DARK["background"]
        assert lay.font.color == export_mod.EXPORT_THEME_DARK["text"]
        assert tuple(lay.colorway) == tuple(export_mod.EXPORT_SERIES_COLORWAY)
        assert lay.xaxis.gridcolor == export_mod.EXPORT_THEME_DARK["grid"]

    def test_apply_theme_light_palette(self):
        import plotly.graph_objects as go

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[1, 2], y=[1, 2], mode="lines"))
        export_mod._apply_export_theme(fig, title="t", width=400, height=300, theme="light")
        lay = fig.layout
        assert lay.paper_bgcolor == export_mod.EXPORT_THEME_LIGHT["paper"]  # #f8fafc
        assert lay.plot_bgcolor == export_mod.EXPORT_THEME_LIGHT["background"]  # #ffffff
        assert lay.font.color == export_mod.EXPORT_THEME_LIGHT["text"]  # slate-800
        # Series colourway is theme-independent (contrast-safe on both).
        assert tuple(lay.colorway) == tuple(export_mod.EXPORT_SERIES_COLORWAY)

    def test_rendered_figure_html_has_no_default_colorway(self):
        """A themed figure rendered to HTML must not embed Plotly's default colours."""
        import plotly.io as pio

        fig = export_mod._create_forecast_chart(SINGLE_TS_RESULT, width=600, height=400)
        html = pio.to_html(fig, full_html=False, include_plotlyjs=False)
        _assert_no_default_plotly_template(html)
        # The Okabe-Ito fitted-series colour IS present (theme applied).
        assert "0072b2" in html.lower()


class TestDashboardSnapshotThemeParity:
    """POST /api/export/dashboard-snapshot carries the themed colours per theme."""

    def test_snapshot_dark_theme_colours(self, client, on_disk_result):
        job_id = on_disk_result(SINGLE_TS_RESULT)
        resp = client.post(
            "/api/export/dashboard-snapshot",
            json={"job_id": job_id, "include_charts": True, "theme": "dark"},
        )
        assert resp.status_code == 200
        body = resp.text
        low = body.lower()
        # Slate-900 page background + slate-800 surface (canonical dark tokens).
        assert "#0f172a" in low  # --background dark
        assert "#1e293b" in low  # --surface dark
        # data-theme attribute carries the selected theme.
        assert 'data-theme="dark"' in low
        # Emerald header (AA-safe emerald-700) present.
        assert "047857" in low
        # No raw default Plotly template leaked into the embedded charts.
        _assert_no_default_plotly_template(body)
        # Okabe-Ito series colour present (charts themed, not default blue).
        assert "0072b2" in low

    def test_snapshot_light_theme_colours(self, client, on_disk_result):
        job_id = on_disk_result(SINGLE_TS_RESULT)
        resp = client.post(
            "/api/export/dashboard-snapshot",
            json={"job_id": job_id, "include_charts": True, "theme": "light"},
        )
        assert resp.status_code == 200
        body = resp.text
        low = body.lower()
        # Light page background (slate-50) + white surface (canonical light tokens).
        assert "#f8fafc" in low  # --background light
        assert 'data-theme="light"' in low
        # Emerald rendered as the AA-safe TEXT shade (emerald-700) on light, never
        # white-on-emerald-500. The canonical hard rule forbids emerald-500 as text.
        assert "047857" in low
        # The body page background is the LIGHT token, not the dark slate-900.
        # (#0f172a may still legitimately appear as slate-900 *text* on the light
        # page, so we assert on the specific body background declaration instead.)
        assert "background: #f8fafc;" in low
        assert "background: #0f172a;" not in low
        _assert_no_default_plotly_template(body)

    def test_snapshot_default_theme_is_dark(self, client, on_disk_result):
        """Omitting theme yields the canonical dark export."""
        job_id = on_disk_result(SINGLE_TS_RESULT)
        resp = client.post(
            "/api/export/dashboard-snapshot",
            json={"job_id": job_id, "include_charts": False},
        )
        assert resp.status_code == 200
        assert 'data-theme="dark"' in resp.text.lower()
        assert "#0f172a" in resp.text.lower()

    def test_snapshot_bad_theme_falls_back_to_dark(self, client, on_disk_result):
        """An unrecognised theme must not 500 — it falls back to dark."""
        job_id = on_disk_result(SINGLE_TS_RESULT)
        resp = client.post(
            "/api/export/dashboard-snapshot",
            json={"job_id": job_id, "include_charts": False, "theme": "chartreuse"},
        )
        assert resp.status_code == 200
        assert 'data-theme="dark"' in resp.text.lower()


class TestHtmlReportThemeParity:
    """POST /api/export/html carries the themed colours and no default template."""

    def test_html_report_dark_no_default_template(self, client, on_disk_result):
        job_id = on_disk_result(SINGLE_TS_RESULT)
        resp = client.post("/api/export/html", json={"workflow_id": job_id})
        assert resp.status_code == 200
        body = resp.text
        _assert_no_default_plotly_template(body)
        assert "#0f172a" in body.lower()  # canonical dark page background

    def test_html_report_light_theme(self, client, on_disk_result):
        job_id = on_disk_result(SINGLE_TS_RESULT)
        resp = client.post(
            "/api/export/html",
            json={"workflow_id": job_id, "theme": "light"},
        )
        assert resp.status_code == 200
        body = resp.text
        low = body.lower()
        assert 'data-theme="light"' in low
        assert "#f8fafc" in low  # light page background
        _assert_no_default_plotly_template(body)


class TestChartExportThemeParity:
    """POST /api/export/chart honours the theme and never leaks the default template."""

    def test_chart_html_dark(self, client, on_disk_result):
        job_id = on_disk_result(SINGLE_TS_RESULT)
        resp = client.post(
            "/api/export/chart",
            json={"chart_type": "forecast", "job_id": job_id, "format": "html"},
        )
        assert resp.status_code == 200
        body = resp.text
        _assert_no_default_plotly_template(body)
        # Dark paper background embedded in the figure JSON.
        assert "0f172a" in body.lower()
        assert "0072b2" in body.lower()  # Okabe-Ito series colour

    def test_chart_html_light(self, client, on_disk_result):
        job_id = on_disk_result(SINGLE_TS_RESULT)
        resp = client.post(
            "/api/export/chart",
            json={"chart_type": "forecast", "job_id": job_id,
                  "format": "html", "theme": "light"},
        )
        assert resp.status_code == 200
        body = resp.text
        _assert_no_default_plotly_template(body)
        # Light paper background (white surface / slate-50 page) embedded.
        assert "f8fafc" in body.lower() or "ffffff" in body.lower()
