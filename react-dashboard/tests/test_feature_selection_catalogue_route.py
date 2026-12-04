"""R13: the catalogue route parses the review markdown, not a second list."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

BACKEND = Path(__file__).resolve().parents[1] / "backend"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND))

from api.routes import recipes as recipes_route  # noqa: E402


def _markdown_step_count() -> int:
    text = (ROOT / "docs" / "reviews" / "feature-selection-catalogue.md").read_text(encoding="utf-8")
    start = text.index("<!-- catalogue-rows:start -->")
    end = text.index("<!-- catalogue-rows:end -->")
    return sum(1 for line in text[start:end].splitlines() if line.startswith("| `step_"))


def test_catalogue_route_matches_the_markdown_rows(monkeypatch):
    monkeypatch.delenv("FEATURE_SELECTION_CATALOGUE_PATH", raising=False)
    app = FastAPI()
    app.include_router(recipes_route.router, prefix="/api/recipes")
    response = TestClient(app).get("/api/recipes/feature-selection-catalogue")
    assert response.status_code == 200, response.text
    rows = response.json()
    assert len(rows) == _markdown_step_count()
    assert len(rows) > 0
    zv = next(row for row in rows if row["step"] == "step_zv")
    assert zv["group"] == "Unsupervised filters"
    assert zv["class_name"] == "StepZv"
    assert zv["needs_outcome"] is False
    assert zv["studio"] == "yes"
    assert all(row["step"].startswith("step_") for row in rows)


def test_catalogue_route_reports_a_missing_file(monkeypatch, tmp_path):
    monkeypatch.setenv(
        "FEATURE_SELECTION_CATALOGUE_PATH",
        str(tmp_path / "missing.md"),
    )
    app = FastAPI()
    app.include_router(recipes_route.router, prefix="/api/recipes")
    response = TestClient(app).get("/api/recipes/feature-selection-catalogue")
    assert response.status_code == 503, response.text
    detail = response.json()["detail"]
    assert "FEATURE_SELECTION_CATALOGUE_PATH" in detail
    assert "feature-selection-catalogue.md" in detail


def test_catalogue_route_rejects_a_file_without_markers(monkeypatch, tmp_path):
    bad = tmp_path / "bad.md"
    bad.write_text("not a catalogue\n", encoding="utf-8")
    monkeypatch.setenv("FEATURE_SELECTION_CATALOGUE_PATH", str(bad))
    app = FastAPI()
    app.include_router(recipes_route.router, prefix="/api/recipes")
    response = TestClient(app).get("/api/recipes/feature-selection-catalogue")
    assert response.status_code == 500, response.text
    assert "markers" in response.json()["detail"]
