"""The Signals script emitted by the frontend reproduces the backend's divergences."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIR = REPO_ROOT / "react-dashboard" / "frontend"
CLI = FRONTEND_DIR / "scripts" / "codegen_signals_cli.ts"
sys.path.insert(0, str(REPO_ROOT / "react-dashboard" / "tests"))
sys.path.insert(0, str(REPO_ROOT / "react-dashboard" / "backend"))

pytestmark = pytest.mark.skipif(
    shutil.which("npx") is None or sys.version_info < (3, 10),
    reason="needs node/npx and Python 3.10+",
)


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    from signals_fixture import build

    cache = os.environ.get("SIGNALS_FIXTURE_DIR")
    return build(Path(cache) if cache else tmp_path_factory.mktemp("signals_codegen"))


@pytest.mark.parametrize(
    "model,product_type",
    [
        ("linear_reg", "spread"),
        ("rand_forest", "spread"),
        ("linear_reg", "outright"),
        ("linear_reg", "margin"),
    ],
)
def test_emitted_script_matches_backend_divergences(tables, tmp_path, model, product_type):
    from services import signals_service as svc
    from signals_fixture import DRIVERS, TARGET

    ds = svc.build_dataset(
        pd.read_csv(tables["fundamentals"]),
        pd.read_csv(tables["forwards"]),
        pd.read_csv(tables["settlements"]),
        TARGET,
        DRIVERS,
        product_type,
    )
    dates = [f"{d:%Y-%m-%d}" for d in svc.list_vintages(ds)[-24:]]
    panel, route = svc.run_signals(ds, dates, model)
    expected = panel.to_dataframe()["divergence"].to_numpy(dtype=float)

    config = {
        "fundamentalsPath": str(tables["fundamentals"]),
        "forwardsPath": str(tables["forwards"]),
        "settlementsPath": str(tables["settlements"]),
        "target": TARGET,
        "drivers": DRIVERS,
        "productType": product_type,
        "model": model,
        "forecastDates": dates,
    }
    config_file = tmp_path / "config.json"
    config_file.write_text(json.dumps(config))
    bin_dir = FRONTEND_DIR / "node_modules" / ".bin"
    esbuild = bin_dir / ("esbuild.cmd" if os.name == "nt" else "esbuild")
    if not esbuild.exists():
        esbuild = bin_dir / "esbuild"
    if esbuild.exists():  # offline: bundle the CLI, then run it with node
        bundle = tmp_path / "cli.cjs"
        subprocess.run(
            [
                str(esbuild),
                str(CLI),
                "--bundle",
                "--platform=node",
                "--format=cjs",
                f"--outfile={bundle}",
                "--log-level=error",
            ],
            cwd=FRONTEND_DIR,
            check=True,
        )
        command = ["node", str(bundle), str(config_file)]
    else:
        command = ["npx", "--yes", "tsx", str(CLI), str(config_file)]
    emitted = subprocess.run(
        command, cwd=FRONTEND_DIR, capture_output=True, text=True, check=True
    ).stdout
    script = tmp_path / "signals_script.py"
    script.write_text(emitted)
    out = tmp_path / "out.json"
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    subprocess.run(
        [sys.executable, str(script), str(out)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["direction"] == route["assessment"]["direction"]
    assert payload["confidence"] == route["assessment"]["confidence"]
    actual = np.array(payload["divergence"], dtype=float)
    assert actual.shape == expected.shape
    rel = np.max(np.abs(actual - expected) / np.maximum(np.abs(expected), 1e-12))
    assert rel <= 1e-9
