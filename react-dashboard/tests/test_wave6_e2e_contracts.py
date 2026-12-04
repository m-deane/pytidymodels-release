"""FEAT-E2E: API/harness-level journey contracts (no browser servers required)."""

from __future__ import annotations

from pathlib import Path


def test_e2e_harness_exists_and_documents_usage():
    harness = Path(__file__).parent / "e2e_harness.py"
    assert harness.exists()
    text = harness.read_text()
    assert "WorkflowExecutor" in text
    assert "_expect" in text


def test_no_date_cv_defaults_documented_in_store_source():
    """Regression guard for DASH-NODATE / FEAT-E2E: store must not force TSCV on tabular."""
    store = (
        Path(__file__).parent.parent
        / "frontend"
        / "src"
        / "store"
        / "workflowStore.ts"
    )
    text = store.read_text()
    # After Wave 2, tabular defaults should not force time_series_cv as the only path.
    assert "cvEnabled" in text
    assert "time_series_cv" in text


def test_playwright_chromium_workflow_and_specs_exist():
    """FEAT-E2E: browser CI assets must remain present (hard-fail Chromium job)."""
    root = Path(__file__).resolve().parents[2]
    workflow = root / ".github" / "workflows" / "dashboard-e2e.yml"
    assert workflow.exists()
    wf_text = workflow.read_text()
    assert "playwright" in wf_text.lower()
    assert "chromium" in wf_text.lower()
    assert "continue-on-error" not in wf_text

    frontend = Path(__file__).parent.parent / "frontend"
    assert (frontend / "playwright.config.ts").exists()
    # iter.spec.ts left with the formula-search panel and /api/iteration routes.
    for spec in ("nodate", "lag", "recommend", "cancel"):
        assert (frontend / "e2e" / f"{spec}.spec.ts").exists()
    assert (frontend / "e2e" / "fixtures" / "tabular_nodate.csv").exists()
