"""Enh 1: Code-snippet round-trip CI test.

For representative workflow configs, invoke the frontend code-gen via
``npx tsx`` with a JSON config, execute the emitted Python snippet against
a tiny fixture CSV, and assert the script runs end-to-end (exit 0) and
that the stats DataFrame has both train and test rows.

This guards against regressions where the LiveCodePreview snippet compiles
fine but fails to execute, or drifts away from the executor's real results.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any, Dict

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIR = REPO_ROOT / "react-dashboard" / "frontend"
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
TOY_CSV = FIXTURES_DIR / "toy_regression.csv"
CODEGEN_CLI = FRONTEND_DIR / "scripts" / "codegen_cli.ts"


# ---------------------------------------------------------------------------
# Config factories
# ---------------------------------------------------------------------------


def _base_config(
    model_type: str,
    engine: str,
    csv_path: Path,
    model_params: Any = None,
) -> Dict[str, Any]:
    """Minimal generateFullScript() config for a standard single-model workflow."""
    return {
        "dataConfig": {
            "outcomeColumn": "y",
            "dateColumn": "date",
            "groupColumn": "",
            # Use a random split so the emitted CV block imports vfold_cv
            # and the snippet is fully self-contained.
            "splitType": "random",
            "trainTestSplit": 0.8,
            "fileName": str(csv_path),
            "filePath": str(csv_path),
            "columns": ["date", "y", "x1", "x2", "x3"],
            "columnsLoaded": True,
            "columnRoles": {
                "date": "date",
                "y": "outcome",
                "x1": "predictor",
                "x2": "predictor",
                "x3": "predictor",
            },
        },
        "recipes": [
            {
                "id": "r1",
                "name": "baseline",
                "formula": "y ~ x1 + x2 + x3",
                "steps": [],
            }
        ],
        "models": [
            {
                "id": "m1",
                "name": model_type,
                "type": model_type,
                "engine": engine,
                "mode": "regression",
                "enabled": True,
                "params": model_params or [],
            }
        ],
        "workflowSetConfig": {
            "name": "codegen_round_trip",
            "mode": "individual",
            "fitMode": "standard",
            "cvFolds": 3,
            "cvRepeats": 1,
            "tuningMethod": "none",
            "tuningGridSize": 3,
            "tuningMaxIterations": 10,
            "maxModelFits": 100,
            "maxGridSize": 50,
            "metrics": ["rmse", "mae", "rsq"],
            "primaryMetric": "rmse",
            "parallelWorkers": 1,
            "randomSeed": 42,
            "perGroupPrep": False,
            "prePrepRecipes": False,
            "raceBurnIn": 4,
            "raceConfidence": 0.05,
            "raceMinMargin": 0.05,
            "simAnnealRestart": True,
            "simAnnealCooling": 0.9,
            "geneticPopulationSize": 50,
            "geneticCrossoverRate": 0.8,
            "geneticMutationRate": 0.1,
            "geneticEliteCount": 2,
            "geneticSelection": "tournament",
            "geneticCrossover": "uniform",
            "enforceMaxGridSize": True,
            "verbose": False,
            "suppressWarnings": True,
            "showProgress": False,
            "minGroupSize": 30,
            "flattenFolds": False,
        },
        "timeSeriesSplitConfig": {
            "initial": 18,
            "assess": 3,
            "skip": 0,
            "slices": 1,
            "cumulative": False,
            "trainTestSplit": 0.8,
            "cvEnabled": False,
        },
        "fileName": str(csv_path),
        "includeOptional": False,
    }


# ---------------------------------------------------------------------------
# Skip conditions
# ---------------------------------------------------------------------------


def _have_npx() -> bool:
    return shutil.which("npx") is not None and shutil.which("node") is not None


def _have_frontend_deps() -> bool:
    return (
        (FRONTEND_DIR / "node_modules" / "tsx").exists()
        or (FRONTEND_DIR / "node_modules" / ".bin" / "tsx").exists()
        or shutil.which("tsx") is not None
    )


pytestmark = pytest.mark.skipif(
    not _have_npx(),
    reason="node/npx not available; cannot drive the frontend code-gen CLI.",
)


# ---------------------------------------------------------------------------
# Core helper
# ---------------------------------------------------------------------------


def _run_codegen(config: Dict[str, Any], tmp_path: Path) -> str:
    """Write ``config`` to disk, invoke the tsx CLI, and return the emitted Python."""
    config_file = tmp_path / "config.json"
    config_file.write_text(json.dumps(config), encoding="utf-8")

    env = os.environ.copy()
    env["NODE_OPTIONS"] = env.get("NODE_OPTIONS", "") + " --no-warnings"

    proc = subprocess.run(
        ["npx", "--yes", "tsx", str(CODEGEN_CLI), str(config_file)],
        cwd=str(FRONTEND_DIR),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        # On Windows, `npx` resolves to npx.cmd via PATH, and CreateProcess
        # cannot exec a .cmd file directly without going through the shell
        # (raises WinError 2 otherwise). shell=False is fine on POSIX where
        # npx is a real executable/shebang script.
        shell=(os.name == "nt"),
    )
    assert proc.returncode == 0, (
        f"codegen CLI failed: rc={proc.returncode}\n"
        f"stdout:\n{proc.stdout}\n"
        f"stderr:\n{proc.stderr}"
    )
    return proc.stdout


# ---------------------------------------------------------------------------
# Round-trip assertions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "model_type,engine",
    [
        ("linear_reg", "sklearn"),
        ("rand_forest", "sklearn"),
    ],
    ids=["linear_reg", "rand_forest"],
)
def test_codegen_round_trip_executes(tmp_path: Path, model_type: str, engine: str) -> None:
    """Generated Python snippet must execute against a tiny fixture.

    We patch the data-loading block's path to the fixture CSV and run the
    emitted script in a subprocess against the shared venv. A successful
    round trip means exit 0 and a non-empty stats dump.
    """
    config = _base_config(model_type, engine, TOY_CSV)
    script = _run_codegen(config, tmp_path)

    # Sanity: snippet must include the executor-parity markers we require.
    assert "final_stats" in script, script
    assert "train_stats" in script, script
    assert "test_stats" in script, script

    # Redirect the emitted read_csv to our fixture, regardless of what path
    # the generator chose. This keeps the test hermetic.
    # The generator emits e.g.  data = pd.read_csv('...').
    import re

    # repl must be a callable, not an f-string: on Windows TOY_CSV's raw path
    # contains backslashes (e.g. ...\py-tidymodels2\py-tidymodels2\...), and
    # re.sub interprets backslash sequences in a *string* repl as backreferences
    # (\1, \g<name>, ...) -- "\p" isn't a valid one, raising re.error: bad
    # escape \p. A callable repl's return value is substituted verbatim, with
    # no escape processing.
    csv_repl = f"pd.read_csv(r'{TOY_CSV}')"
    patched = re.sub(
        r"pd\.read_csv\([^)]*\)",
        lambda _match: csv_repl,
        script,
    )

    # Append a tiny harness that prints the final_stats DataFrame so we can
    # inspect split coverage from Python.
    harness = textwrap.dedent("""
        # --- Round-trip harness ---
        import sys
        if 'final_stats' not in globals():
            print('MISSING final_stats', file=sys.stderr)
            sys.exit(3)
        try:
            splits = set(final_stats.get('split', []).unique().tolist())  # type: ignore[attr-defined]
        except AttributeError:
            splits = set()
        print('SPLITS=' + ','.join(sorted(str(s) for s in splits)))
        print('ROWS=' + str(len(final_stats)))
        """)

    snippet = patched + "\n" + harness
    script_file = tmp_path / "snippet.py"
    script_file.write_text(snippet, encoding="utf-8")

    # Execute the emitted snippet against the shared venv.
    env = os.environ.copy()
    # Quiet any noisy warnings we already suppress in config.
    env["PYTHONWARNINGS"] = "ignore"

    proc = subprocess.run(
        [sys.executable, str(script_file)],
        capture_output=True,
        text=True,
        timeout=180,
        cwd=str(tmp_path),
        env=env,
    )
    assert proc.returncode == 0, (
        f"Generated snippet failed to execute.\n"
        f"stdout:\n{proc.stdout}\n"
        f"stderr:\n{proc.stderr}\n"
        f"snippet:\n{snippet[:4000]}"
    )

    # Stats must include both splits so the executor/codegen metrics match.
    # (Metadata rows like "formula" carry an empty split string and are fine.)
    splits_line = next(
        (ln for ln in proc.stdout.splitlines() if ln.startswith("SPLITS=")),
        "",
    )
    assert splits_line, f"Missing SPLITS= line.\nstdout:\n{proc.stdout}"
    splits_present = set(splits_line.removeprefix("SPLITS=").split(","))
    assert "train" in splits_present, splits_line
    assert "test" in splits_present, splits_line

    assert "ROWS=" in proc.stdout and "ROWS=0" not in proc.stdout, proc.stdout
