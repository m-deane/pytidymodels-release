"""POST /api/results/import-bundle reads bundles only from its allowed directories.

``bundle_path`` used to be opened wherever it pointed, so a caller could
publish any directory's CSVs as a job and learn which directories exist. It
now has to resolve inside ``RESULTS_DIR`` or the operator's
``RESULT_BUNDLE_DIR``. The same route also refuses to replace a stored result
unless ``overwrite`` is sent. Bundles here are written by the real
``save_result_bundle``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

from fastapi.testclient import TestClient  # noqa: E402

import api.routes.results as results_mod  # noqa: E402
from config import settings  # noqa: E402
from py_parsnip.result_bundle import save_result_bundle  # noqa: E402


def _write_bundle(path: Path, marker: float) -> Path:
    outputs = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-01", "2024-01-02"]),
            "actuals": [marker, marker + 1.0],
            "fitted": [marker + 0.5, marker + 0.5],
            "split": ["train", "train"],
            "model": ["linear_reg", "linear_reg"],
        }
    )
    coefficients = pd.DataFrame({"variable": ["x1"], "coefficient": [2.5]})
    stats = pd.DataFrame({"metric": ["rmse"], "value": [0.5], "split": ["train"]})
    return save_result_bundle(outputs, coefficients, stats, path)


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    monkeypatch.setattr(settings, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(settings, "RESULT_BUNDLE_DIR", None)
    results_mod._results_cache.clear()
    yield {"results": results_dir, "tmp": tmp_path}
    results_mod._results_cache.clear()


@pytest.fixture
def client(dirs):
    from main import app

    return TestClient(app)


def _post(client, **body):
    return client.post("/api/results/import-bundle", json=body)


def _actuals(client, job_id: str) -> list:
    return [row["actuals"] for row in client.get(f"/api/results/{job_id}").json()["outputs"]]


def test_a_directory_outside_the_results_directory_is_refused(client, dirs):
    outside = _write_bundle(dirs["tmp"] / "other_project" / "run", 41.0)

    response = _post(client, job_id="grab1", bundle_path=str(outside))
    assert response.status_code == 400, response.text
    assert not (dirs["results"] / "grab1.json").exists()
    assert client.get("/api/results/grab1").status_code == 404

    # The refusal does not say whether the directory exists.
    missing = _post(client, job_id="grab2", bundle_path=str(dirs["tmp"] / "no_such_dir"))
    assert missing.status_code == 400
    assert missing.json()["detail"] == response.json()["detail"]
    assert str(outside) not in response.text


def test_a_path_that_climbs_out_of_the_results_directory_is_refused(client, dirs):
    _write_bundle(dirs["tmp"] / "sibling", 41.0)
    for path in (str(dirs["results"] / ".." / "sibling"), "../sibling"):
        response = _post(client, job_id="climb", bundle_path=path)
        assert response.status_code == 400, response.text
    assert not (dirs["results"] / "climb.json").exists()


def test_a_symlink_out_of_the_results_directory_is_refused(client, dirs):
    outside = _write_bundle(dirs["tmp"] / "linked_target", 41.0)
    (dirs["results"] / "link").symlink_to(outside, target_is_directory=True)
    response = _post(client, job_id="via-link", bundle_path=str(dirs["results"] / "link"))
    assert response.status_code == 400, response.text
    assert not (dirs["results"] / "via-link.json").exists()


def test_a_bundle_inside_the_results_directory_is_imported(client, dirs):
    _write_bundle(dirs["results"] / "bundles" / "run1", 7.0)

    absolute = _post(
        client, job_id="inside-abs", bundle_path=str(dirs["results"] / "bundles" / "run1")
    )
    assert absolute.status_code == 200, absolute.text
    assert _actuals(client, "inside-abs") == [7.0, 8.0]

    relative = _post(client, job_id="inside-rel", bundle_path="bundles/run1")
    assert relative.status_code == 200, relative.text
    assert _actuals(client, "inside-rel") == [7.0, 8.0]

    absent = _post(client, job_id="inside-absent", bundle_path="bundles/run2")
    assert absent.status_code == 400
    assert "not found" in absent.json()["detail"]


def test_the_configured_bundle_directory_is_allowed_and_nothing_else(client, dirs, monkeypatch):
    bundle_dir = dirs["tmp"] / "bundle_drop"
    _write_bundle(bundle_dir / "run9", 9.0)
    elsewhere = _write_bundle(dirs["tmp"] / "elsewhere" / "run", 13.0)

    assert (
        _post(client, job_id="drop-before", bundle_path=str(bundle_dir / "run9")).status_code == 400
    )
    monkeypatch.setattr(settings, "RESULT_BUNDLE_DIR", bundle_dir)

    absolute = _post(client, job_id="drop-abs", bundle_path=str(bundle_dir / "run9"))
    assert absolute.status_code == 200, absolute.text
    assert _actuals(client, "drop-abs") == [9.0, 10.0]
    relative = _post(client, job_id="drop-rel", bundle_path="run9")
    assert relative.status_code == 200, relative.text
    assert _actuals(client, "drop-rel") == [9.0, 10.0]

    assert _post(client, job_id="drop-else", bundle_path=str(elsewhere)).status_code == 400


def test_an_existing_job_is_not_replaced_without_overwrite(client, dirs):
    _write_bundle(dirs["results"] / "bundles" / "first", 1.0)
    _write_bundle(dirs["results"] / "bundles" / "second", 100.0)
    assert _post(client, job_id="job-a", bundle_path="bundles/first").status_code == 200
    stored = (dirs["results"] / "job-a.json").read_text()

    refused = _post(client, job_id="job-a", bundle_path="bundles/second")
    assert refused.status_code == 409, refused.text
    assert (dirs["results"] / "job-a.json").read_text() == stored

    inline = _post(client, job_id="job-a", outputs=[{"date": "2024-01-01", "actuals": 5.0}])
    assert inline.status_code == 409, inline.text
    assert (dirs["results"] / "job-a.json").read_text() == stored
    assert _actuals(client, "job-a") == [1.0, 2.0]

    replaced = _post(client, job_id="job-a", bundle_path="bundles/second", overwrite=True)
    assert replaced.status_code == 200, replaced.text
    assert _actuals(client, "job-a") == [100.0, 101.0]


def test_a_run_result_written_by_another_route_is_protected_too(client, dirs):
    run = {"outputs": [{"date": "2024-01-01", "actuals": 3.0}], "stats": [], "coefficients": []}
    (dirs["results"] / "real-run.json").write_text(json.dumps(run))
    response = _post(client, job_id="real-run", outputs=[{"date": "2024-01-01", "actuals": 99.0}])
    assert response.status_code == 409
    assert json.loads((dirs["results"] / "real-run.json").read_text()) == run
