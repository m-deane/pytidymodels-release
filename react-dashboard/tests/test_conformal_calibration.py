"""Enh 4 backend tests — calibration slice + warnings array on /conformal/compare."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from main import app  # type: ignore  # noqa: E402
from config import settings  # type: ignore  # noqa: E402


client = TestClient(app)


def _write_job_with_conformal(job_id: str, n_rows: int = 40, methods=("split",)) -> Path:
    """Write a tiny results.json into RESULTS_DIR so the route can load it."""
    settings.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = settings.RESULTS_DIR / f"{job_id}.json"

    conformal_preds = []
    for method in methods:
        for i in range(n_rows):
            conformal_preds.append(
                {
                    "method": method,
                    "model_id": "test_model",
                    "wflow_id": "test_model",
                    "prediction": float(i),
                    "lower": float(i) - 1.0,
                    "upper": float(i) + 1.0,
                    "actual": float(i),
                }
            )

    results = {
        "metadata": {"workflowName": "conformal-calibration-test"},
        "conformal_predictions": conformal_preds,
        "stats": [],
        "outputs": [],
    }
    with open(path, "w") as fh:
        json.dump(results, fh)
    return path


def _cleanup_job(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass


def test_compare_returns_warnings_field_by_default():
    """Enh 4: even on a clean request the response includes a `warnings`
    field (empty list) so the frontend can safely iterate."""
    job_id = "enh4_clean"
    path = _write_job_with_conformal(job_id, n_rows=40, methods=("split",))
    try:
        r = client.post(
            "/api/conformal/compare",
            json={
                "workflow_id": job_id,
                "methods": ["split"],
                "alpha": 0.05,
            },
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert "warnings" in body, body
        assert isinstance(body["warnings"], list)
        assert body["warnings"] == []
    finally:
        _cleanup_job(path)


def test_compare_warns_on_too_small_calibration_slice():
    """Enh 4: a last_20 slice against a tiny dataset should warn instead of
    silently producing a meaningless interval estimate."""
    job_id = "enh4_tiny"
    # 20 rows → last_20 = 4 rows, below the 10-row floor.
    path = _write_job_with_conformal(job_id, n_rows=20, methods=("split",))
    try:
        r = client.post(
            "/api/conformal/compare",
            json={
                "workflow_id": job_id,
                "methods": ["split"],
                "alpha": 0.05,
                "calibration_slice": "last_20",
            },
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["warnings"], "Expected a warning for sub-10-row calibration slice"
        assert any("calibration" in w.lower() for w in body["warnings"])
    finally:
        _cleanup_job(path)


def test_compare_warns_on_unknown_strategy():
    """Enh 4: an unknown strategy value must fall back + warn, not 500."""
    job_id = "enh4_bad_strategy"
    path = _write_job_with_conformal(job_id, n_rows=40, methods=("split",))
    try:
        r = client.post(
            "/api/conformal/compare",
            json={
                "workflow_id": job_id,
                "methods": ["split"],
                "alpha": 0.05,
                "calibration_slice": "unknown_strategy",
            },
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert any("calibration_slice" in w for w in body["warnings"]), body
    finally:
        _cleanup_job(path)


def test_compare_warns_on_bad_custom_bounds():
    """Enh 4: custom mode without start/end or with reversed bounds warns
    + falls back to the upstream calibration (backwards compatible)."""
    job_id = "enh4_bad_custom"
    path = _write_job_with_conformal(job_id, n_rows=40, methods=("split",))
    try:
        # Reversed bounds (start >= end).
        r = client.post(
            "/api/conformal/compare",
            json={
                "workflow_id": job_id,
                "methods": ["split"],
                "alpha": 0.05,
                "calibration_slice": "custom",
                "calibration_start": 0.9,
                "calibration_end": 0.1,
            },
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["warnings"], body
    finally:
        _cleanup_job(path)


@pytest.mark.parametrize("strategy", ["last_20", "first_20"])
def test_compare_accepts_valid_strategies(strategy: str):
    """Enh 4: known strategies produce a clean response with coverage numbers."""
    job_id = f"enh4_{strategy}"
    # Large enough that last_20/first_20 don't trip the 10-row floor.
    path = _write_job_with_conformal(job_id, n_rows=100, methods=("split",))
    try:
        r = client.post(
            "/api/conformal/compare",
            json={
                "workflow_id": job_id,
                "methods": ["split"],
                "alpha": 0.05,
                "calibration_slice": strategy,
            },
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert "warnings" in body
        # Strategy is applied cleanly — no calibration-size warning.
        assert not any("falling back" in w.lower() for w in body["warnings"]), body
        assert body["methods"] == ["split"]
        assert "split" in body["results"]
    finally:
        _cleanup_job(path)
