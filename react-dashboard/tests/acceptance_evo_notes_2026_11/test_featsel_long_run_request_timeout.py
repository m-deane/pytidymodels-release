"""F3: removing the per-method timeout must not leave a hidden whole-run cap.

``main.app`` wraps every HTTP request in ``TimeoutMiddleware``
(``settings.REQUEST_TIMEOUT``, 300 s by default) and answers 504 when a request
runs longer. ``POST /api/feature-selection/run`` is synchronous, so a run whose
methods take longer than ``REQUEST_TIMEOUT`` in total is cut off with 504 and
every method result is lost, even with the per-method timeout gone.

The probe starts the real app in a fresh interpreter with ``REQUEST_TIMEOUT=5``
and runs ``step_select_stability`` (several seconds longer than that on the
real ``preem`` sample) through the public route.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[2] / "backend"

_PROBE = r"""
import json
import sys
import tempfile
from pathlib import Path

from config import settings

settings.UPLOAD_DIR = Path(tempfile.mkdtemp())

import main
from fastapi.testclient import TestClient

client = TestClient(main.app)
loaded = client.post("/api/data/sample-datasets/preem/load")
body = {
    "file_id": loaded.json()["file_id"],
    "outcome": "target",
    "date_column": "date",
    "methods": [{"step": "step_select_stability", "params": {}}],
}
response = client.post("/api/feature-selection/run", json=body)
payload = {"status_code": response.status_code, "body": response.json()}
Path(sys.argv[1]).write_text(json.dumps(payload), encoding="utf-8")
"""


def test_run_longer_than_request_timeout_returns_results(tmp_path):
    out = tmp_path / "probe.json"
    env = dict(os.environ, REQUEST_TIMEOUT="5", PYTHONPATH=str(BACKEND))
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE, str(out)],
        cwd=str(BACKEND),
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["status_code"] == 200, payload["body"]
    result = payload["body"]["results"][0]
    assert result["status"] == "ok", result
    assert result["elapsed_seconds"] > 5
