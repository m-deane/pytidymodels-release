"""Import the dashboard the way the HuggingFace image does.

``react-dashboard/deploy/Dockerfile`` copies the backend flat into ``/app``.
``/app/services/feature_selection_catalogue.py`` has only three parents, so a
fixed ``parents[3]`` raises ``IndexError`` at import and uvicorn never binds.

A directory under ``/tmp`` still has a fourth parent (``/``), so this test
builds the copy at the filesystem root. That is the layout that used to crash.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1] / "backend"
REPO = Path(__file__).resolve().parents[2]
CATALOGUE = REPO / "docs" / "reviews" / "feature-selection-catalogue.md"
sys.path.insert(0, str(BACKEND))

from services.feature_selection_catalogue import (  # noqa: E402
    load_feature_selection_catalogue,
    resolve_catalogue_path,
)

_PROBE = r"""
import json
import sys
from pathlib import Path

import main
from fastapi.testclient import TestClient

client = TestClient(main.app)
health = client.get("/health")
root = client.get("/")
catalogue = client.get("/api/recipes/feature-selection-catalogue")
body = catalogue.json()
payload = {
    "health": health.status_code,
    "root": root.status_code,
    "status": catalogue.status_code,
    "detail": body.get("detail") if isinstance(body, dict) else "",
    "rows": len(body) if isinstance(body, list) else None,
}
Path(sys.argv[1]).write_text(json.dumps(payload), encoding="utf-8")
"""


def _remove_flat(flat: Path) -> None:
    subprocess.run(["sudo", "-n", "rm", "-rf", str(flat)], check=False)


def _probe(flat: Path, result: Path) -> dict:
    env = os.environ.copy()
    env.pop("FEATURE_SELECTION_CATALOGUE_PATH", None)
    parts = [str(flat), str(REPO)]
    prior = env.get("PYTHONPATH", "")
    if prior:
        parts.append(prior)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE, str(result)],
        cwd=flat,
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
    )
    if proc.returncode != 0 or not result.is_file():
        raise AssertionError(
            "flat-layout import failed (exit {0})\nstdout:\n{1}\nstderr:\n{2}".format(
                proc.returncode, proc.stdout, proc.stderr
            )
        )
    return json.loads(result.read_text(encoding="utf-8"))


@pytest.fixture
def flat_app():
    flat = Path("/c{0}".format(uuid.uuid4().hex[:12]))
    created = False
    try:
        probe = subprocess.run(["sudo", "-n", "true"], capture_output=True, text=True)
        if probe.returncode != 0:
            pytest.fail(
                "flat-layout test needs passwordless sudo to create a one-segment "
                "directory at the filesystem root (the /app depth that IndexErrors)"
            )
        subprocess.run(["sudo", "-n", "mkdir", "-p", str(flat)], check=True)
        created = True
        subprocess.run(
            [
                "sudo",
                "-n",
                "chown",
                "{0}:{1}".format(os.getuid(), os.getgid()),
                str(flat),
            ],
            check=True,
        )
        shutil.copytree(
            BACKEND,
            flat,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns(
                "results",
                "uploads",
                "__pycache__",
                ".pytest_cache",
                "*.pyc",
            ),
        )
        module = flat / "services" / "feature_selection_catalogue.py"
        with pytest.raises(IndexError):
            module.resolve().parents[3]
        yield flat
    finally:
        if created:
            _remove_flat(flat)


def test_resolver_uses_the_repo_review_without_an_override(monkeypatch):
    monkeypatch.delenv("FEATURE_SELECTION_CATALOGUE_PATH", raising=False)
    found = resolve_catalogue_path()
    assert found == CATALOGUE
    rows = load_feature_selection_catalogue()
    assert rows
    assert rows[0]["step"].startswith("step_")


def test_env_override_does_not_fall_through_when_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("FEATURE_SELECTION_CATALOGUE_PATH", str(tmp_path / "missing.md"))
    assert resolve_catalogue_path() is None
    with pytest.raises(FileNotFoundError, match="FEATURE_SELECTION_CATALOGUE_PATH"):
        load_feature_selection_catalogue()


def test_env_override_reads_the_given_file(monkeypatch, tmp_path):
    target = tmp_path / "custom.md"
    target.write_text(CATALOGUE.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setenv("FEATURE_SELECTION_CATALOGUE_PATH", str(target))
    rows = load_feature_selection_catalogue()
    assert len(rows) > 0
    assert all(row["step"].startswith("step_") for row in rows)


def test_blank_env_override_falls_through_to_the_walk(monkeypatch):
    monkeypatch.setenv("FEATURE_SELECTION_CATALOGUE_PATH", "   ")
    assert resolve_catalogue_path() == CATALOGUE


def test_flat_layout_serves_catalogue_copied_beside_the_backend(flat_app, tmp_path):
    dest = flat_app / "docs" / "reviews"
    dest.mkdir(parents=True)
    shutil.copy(CATALOGUE, dest / "feature-selection-catalogue.md")
    payload = _probe(flat_app, tmp_path / "with.json")
    assert payload["health"] == 200
    assert payload["root"] == 200
    assert payload["status"] == 200
    assert payload["rows"] > 0


def test_flat_layout_imports_when_the_catalogue_is_missing(flat_app, tmp_path):
    payload = _probe(flat_app, tmp_path / "without.json")
    assert payload["health"] == 200
    assert payload["root"] == 200
    assert payload["status"] == 503
    assert "FEATURE_SELECTION_CATALOGUE_PATH" in payload["detail"]
    assert payload["rows"] is None
