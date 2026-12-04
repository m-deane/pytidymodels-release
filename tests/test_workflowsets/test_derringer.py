"""LIB-GOD-WFSET slice 2: Derringer ramp lives in derringer.py.

``workflowset.py`` re-exports ``_derringer_desirability`` and binds
``WorkflowSetResults._derringer_desirability`` as a staticmethod wrapper
so dashboard parity tests and in-tree lookups stay valid.

``WorkflowSetResults.desirability()`` / ``pareto()`` stay the public API.
End-to-end coverage stays in ``test_desirability_pareto.py``. These tests
lock the extracted helper itself and do not require a fitted WorkflowSet.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Import the extracted helper without requiring the full py_workflowsets
# package graph (workflowset -> workflows -> parsnip -> hardhat -> ...).
# CI / a full install still hit the package path first.
try:
    from py_workflowsets.derringer import (
        _derringer_desirability as _derringer_desirability_mod,
    )
except ImportError:
    _derringer_path = Path(__file__).resolve().parents[2] / "py_workflowsets" / "derringer.py"
    _spec = importlib.util.spec_from_file_location("py_workflowsets.derringer", _derringer_path)
    _derringer_file_mod = importlib.util.module_from_spec(_spec)
    assert _spec.loader is not None
    _spec.loader.exec_module(_derringer_file_mod)
    _derringer_desirability_mod = _derringer_file_mod._derringer_desirability

_derringer_desirability = _derringer_desirability_mod


def _import_workflowset_reexports():
    """Load workflowset re-exports; skip when the full stack is not installed."""
    try:
        import py_workflowsets.workflowset as workflowset_mod
        from py_workflowsets.workflowset import (
            WorkflowSetResults,
            _derringer_desirability as exported,
        )
    except ImportError as exc:
        pytest.skip(f"workflowset import requires the full stack: {exc}")
    return workflowset_mod, WorkflowSetResults, exported


# --------------------------------------------------------------------------- #
# LIB-GOD-WFSET slice 2: helper lives in derringer.py, re-exported by workflowset
# --------------------------------------------------------------------------- #
class TestDerringerModuleReexport:
    def test_workflowset_reexports_and_wraps_helper(self):
        """Source-level lock: facade re-exports the helper; the class wraps it."""
        root = Path(__file__).resolve().parents[2]
        src = (root / "py_workflowsets" / "workflowset.py").read_text(encoding="utf-8")
        assert "from .derringer import" in src
        assert "_derringer_desirability" in src
        class_src = (root / "py_workflowsets" / "workflow_set_results.py").read_text(
            encoding="utf-8"
        )
        assert "_derringer_desirability = staticmethod(_derringer_desirability)" in class_src

    def test_function_is_same_object(self):
        _mod, _cls, exported = _import_workflowset_reexports()
        assert exported is _derringer_desirability_mod

    def test_name_remains_on_workflowset_module(self):
        workflowset_mod, _cls, _exported = _import_workflowset_reexports()
        assert hasattr(workflowset_mod, "_derringer_desirability")
        assert workflowset_mod._derringer_desirability is _derringer_desirability_mod

    def test_staticmethod_wrapper_is_same_function(self):
        _mod, WorkflowSetResults, _exported = _import_workflowset_reexports()
        assert WorkflowSetResults._derringer_desirability is _derringer_desirability_mod


# --------------------------------------------------------------------------- #
# _derringer_desirability — minimize / maximize ramps
# --------------------------------------------------------------------------- #
class TestDerringerDesirability:
    def test_minimize_plateaus_and_midpoint(self):
        x = pd.Series([0.0, 5.0, 10.0, 15.0])
        d = _derringer_desirability(x, "minimize", low=5.0, high=15.0, exponent=1.0)
        assert list(d.values) == pytest.approx([1.0, 1.0, 0.5, 0.0])

    def test_maximize_plateaus_and_midpoint(self):
        x = pd.Series([0.0, 5.0, 10.0, 15.0])
        d = _derringer_desirability(x, "maximize", low=5.0, high=15.0, exponent=1.0)
        assert list(d.values) == pytest.approx([0.0, 0.0, 0.5, 1.0])

    def test_exponent_shapes_the_ramp(self):
        x = pd.Series([0.5])
        linear = _derringer_desirability(x, "maximize", 0.0, 1.0, 1.0).iloc[0]
        squared = _derringer_desirability(x, "maximize", 0.0, 1.0, 2.0).iloc[0]
        root = _derringer_desirability(x, "maximize", 0.0, 1.0, 0.5).iloc[0]
        assert linear == pytest.approx(0.5)
        assert squared == pytest.approx(0.25)
        assert root == pytest.approx(np.sqrt(0.5))

    def test_nan_maps_to_zero(self):
        x = pd.Series([np.nan, 0.5, np.nan])
        d = _derringer_desirability(x, "maximize", 0.0, 1.0, 1.0)
        assert list(d.values) == pytest.approx([0.0, 0.5, 0.0])

    def test_preserves_index_and_clips_to_unit_interval(self):
        idx = pd.Index(["a", "b", "c"])
        x = pd.Series([-10.0, 0.5, 99.0], index=idx)
        d = _derringer_desirability(x, "maximize", 0.0, 1.0, 1.0)
        assert list(d.index) == ["a", "b", "c"]
        assert (d >= 0.0).all()
        assert (d <= 1.0).all()
        assert d.loc["a"] == 0.0
        assert d.loc["c"] == 1.0

    def test_unknown_goal_uses_maximize_branch(self):
        """Non-minimize goals follow the maximize ramp (legacy staticmethod)."""
        x = pd.Series([0.0, 0.5, 1.0])
        got = _derringer_desirability(x, "not-minimize", 0.0, 1.0, 1.0)
        want = _derringer_desirability(x, "maximize", 0.0, 1.0, 1.0)
        pd.testing.assert_series_equal(got, want)
