"""Package surface: AssessmentResult / SignalAssessor exported; a bare import stays light."""

import os
import subprocess
import sys
from pathlib import Path

import py_signals
from py_signals.assessment import signal_assessor as sa
from py_signals import tidymodels as tm

ROOT = str(Path(__file__).resolve().parents[2])


def test_assessment_classes_are_exported():
    assert {"AssessmentResult", "SignalAssessor"} <= set(py_signals.__all__)
    assert py_signals.AssessmentResult is sa.AssessmentResult
    assert py_signals.SignalAssessor is sa.SignalAssessor


def test_every_name_in_all_resolves():
    for mod in (py_signals, tm):
        missing = [n for n in mod.__all__ if not hasattr(mod, n)]
        assert not missing, f"{mod.__name__}.__all__ names that do not exist: {missing}"


def test_tidymodels_exports_the_new_names():
    assert {"signals_from_workflow_set", "SignalResultSet", "entry_exit_pairs"} <= set(tm.__all__)


def test_bare_import_loads_no_yardstick_module():
    code = "import sys, py_signals; print(sorted(m for m in sys.modules if m.startswith('py_yardstick')))"
    env = {**os.environ, "PYTHONPATH": ROOT}
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
    )
    assert out.returncode == 0, out.stderr[-300:]
    assert out.stdout.strip() == "[]"
