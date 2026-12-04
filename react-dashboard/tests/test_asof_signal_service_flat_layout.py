"""Import the as-of signal service the way the HuggingFace image does.

``react-dashboard/deploy/Dockerfile`` copies the backend flat into ``/app``.
``/app/services/asof_signal_service.py`` has only three parents, so a fixed
``parents[3]`` raises ``IndexError`` at import and uvicorn never binds.

A directory under ``/tmp`` still has a fourth parent (``/``), so this test
builds the copy at the filesystem root. That is the layout that used to crash.
A missing generator is HTTP 503; the process still starts.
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
GENERATOR = REPO / "_md" / "__data" / "generate_gdist_fvm_synthetic.py"
sys.path.insert(0, str(BACKEND))

from services.asof_signal_service import (  # noqa: E402
    GENERATOR_MISSING,
    GeneratorUnavailable,
    load_generator,
    resolve_generator_path,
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
options = client.get("/api/signals/asof/options")
options_body = options.json()
payload = {
    "health": health.status_code,
    "root": root.status_code,
    "options": options.status_code,
    "generator_available": options_body.get("generator_available")
    if isinstance(options_body, dict)
    else None,
}
if sys.argv[2] == "missing":
    run = client.post(
        "/api/signals/asof/run",
        json={"data_source": "generated", "variants": ["planted"], "n_samples": 900},
    )
    run_body = run.json()
    payload["run"] = run.status_code
    payload["detail"] = run_body.get("detail") if isinstance(run_body, dict) else ""
    payload["job_id"] = run_body.get("job_id") if isinstance(run_body, dict) else None
Path(sys.argv[1]).write_text(json.dumps(payload), encoding="utf-8")
"""


def _remove_flat(flat: Path) -> None:
    subprocess.run(["sudo", "-n", "rm", "-rf", str(flat)], check=False)


def _probe(flat: Path, result: Path, mode: str) -> dict:
    env = os.environ.copy()
    env.pop("ASOF_SIGNAL_GENERATOR_PATH", None)
    parts = [str(flat), str(REPO)]
    prior = env.get("PYTHONPATH", "")
    if prior:
        parts.append(prior)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE, str(result), mode],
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
    flat = Path("/s{0}".format(uuid.uuid4().hex[:12]))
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
        module = flat / "services" / "asof_signal_service.py"
        with pytest.raises(IndexError):
            module.resolve().parents[3]
        yield flat
    finally:
        if created:
            _remove_flat(flat)


def test_resolver_uses_the_repo_script_without_an_override(monkeypatch):
    monkeypatch.delenv("ASOF_SIGNAL_GENERATOR_PATH", raising=False)
    found = resolve_generator_path()
    assert found == GENERATOR
    assert load_generator().generate_synthetic_data is not None


def test_env_override_does_not_fall_through_when_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("ASOF_SIGNAL_GENERATOR_PATH", str(tmp_path / "missing.py"))
    assert resolve_generator_path() is None
    with pytest.raises(GeneratorUnavailable, match="ASOF_SIGNAL_GENERATOR_PATH"):
        load_generator()


def test_env_override_reads_the_given_file(monkeypatch, tmp_path):
    target = tmp_path / "custom_generator.py"
    target.write_text(GENERATOR.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setenv("ASOF_SIGNAL_GENERATOR_PATH", str(target))
    assert resolve_generator_path() == target


def test_blank_env_override_falls_through_to_the_walk(monkeypatch):
    monkeypatch.setenv("ASOF_SIGNAL_GENERATOR_PATH", "   ")
    assert resolve_generator_path() == GENERATOR


def test_flat_layout_serves_generator_copied_beside_the_backend(flat_app, tmp_path):
    dest = flat_app / "_md" / "__data"
    dest.mkdir(parents=True)
    shutil.copy(GENERATOR, dest / "generate_gdist_fvm_synthetic.py")
    payload = _probe(flat_app, tmp_path / "with.json", "present")
    assert payload["health"] == 200
    assert payload["root"] == 200
    assert payload["options"] == 200
    assert payload["generator_available"] is True


def test_flat_layout_imports_when_the_generator_is_missing(flat_app, tmp_path):
    payload = _probe(flat_app, tmp_path / "without.json", "missing")
    assert payload["health"] == 200
    assert payload["root"] == 200
    assert payload["options"] == 200
    assert payload["generator_available"] is False
    assert payload["run"] == 503
    assert "ASOF_SIGNAL_GENERATOR_PATH" in payload["detail"]
    assert payload["detail"] == GENERATOR_MISSING
    assert payload["job_id"] is None
