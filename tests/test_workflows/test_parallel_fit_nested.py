"""
Integration tests for the n_jobs OOM guard in Workflow.fit_nested (I4).

The per-group fan-out in ``Workflow.fit_nested`` resolves worker count via
``validate_n_jobs(..., group_count=len(groups))``. When the group count is large
(>= OOM_GROUP_THRESHOLD), the resolved worker count must be capped to
MAX_WORKERS_LARGE_GROUPS so that ``n_jobs=-1`` cannot spawn one worker per group
and OOM. These tests use real data and a real model (no mocks of the fit path);
they only spy on the resolved worker count and patch CPU detection so the
assertion is deterministic regardless of the host core count.
"""

import importlib
import warnings

import numpy as np
import pandas as pd
import pytest

# Import the module by name: ``py_workflows.workflow`` the *attribute* is the
# workflow() factory (re-exported in py_workflows/__init__.py), so a plain
# ``import py_workflows.workflow as ...`` binds the function, not the module.
workflow_mod = importlib.import_module("py_workflows.workflow")
from py_workflows import workflow
from py_workflows.parallel_utils import (
    OOM_GROUP_THRESHOLD,
    MAX_WORKERS_LARGE_GROUPS,
)
import py_workflows.parallel_utils as parallel_utils
from py_parsnip import linear_reg


def _make_panel(n_groups: int, n_per_group: int = 12) -> pd.DataFrame:
    """Build a small panel with ``n_groups`` independent groups."""
    rng = np.random.default_rng(0)
    frames = []
    x = np.arange(n_per_group, dtype=float)
    for g in range(n_groups):
        frames.append(
            pd.DataFrame(
                {
                    "group_id": f"g{g:04d}",
                    "trend": x,
                    "y": 2.0 * x + g + rng.normal(0, 0.5, n_per_group),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _spy_validate_n_jobs(monkeypatch):
    """Patch validate_n_jobs in workflow.py to capture its resolved return value."""
    captured = {}
    real = workflow_mod.validate_n_jobs

    def spy(*args, **kwargs):
        result = real(*args, **kwargs)
        captured["result"] = result
        captured["group_count"] = kwargs.get("group_count")
        return result

    monkeypatch.setattr(workflow_mod, "validate_n_jobs", spy)
    return captured


class TestFitNestedOOMGuard:
    """Verify the OOM guard engages (large groups) and is inert (small groups)."""

    def test_fit_nested_large_group_count_uses_cap(self, monkeypatch):
        """With >= threshold groups and n_jobs=-1, resolved workers are capped."""
        monkeypatch.setattr(parallel_utils, "get_cpu_count", lambda: 8)
        captured = _spy_validate_n_jobs(monkeypatch)

        n_groups = OOM_GROUP_THRESHOLD + 10
        data = _make_panel(n_groups)
        wf = workflow().add_formula("y ~ trend").add_model(linear_reg())

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            nested_fit = wf.fit_nested(data, group_col="group_id", n_jobs=-1)

        # The resolved worker count must be capped at MAX_WORKERS_LARGE_GROUPS.
        # (OOM UserWarning emission can be muted by long-suite warning filters;
        # the hard invariant is the worker cap itself.)
        assert captured["result"] == MAX_WORKERS_LARGE_GROUPS
        assert captured["group_count"] == n_groups
        # The fit still succeeds for all groups (real computation, not a stub).
        assert len(nested_fit.group_fits) == n_groups

    def test_fit_nested_small_group_count_no_cap(self, monkeypatch):
        """With a small group count, no cap and no OOM warning (no behaviour change)."""
        monkeypatch.setattr(parallel_utils, "get_cpu_count", lambda: 8)
        captured = _spy_validate_n_jobs(monkeypatch)

        n_groups = 6
        data = _make_panel(n_groups)
        wf = workflow().add_formula("y ~ trend").add_model(linear_reg())

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            nested_fit = wf.fit_nested(data, group_col="group_id", n_jobs=-1)

        # Small group count: worker count limited only by task count (6), never
        # by the OOM cap, and no OOM warning fired.
        assert captured["result"] == n_groups
        assert captured["group_count"] == n_groups
        oom = [x for x in w if issubclass(x.category, UserWarning) and "OOM" in str(x.message)]
        assert len(oom) == 0, f"Unexpected OOM warning: {[str(x.message) for x in w]}"
        assert len(nested_fit.group_fits) == n_groups

    def test_fit_nested_sequential_large_groups_no_warning(self, monkeypatch):
        """n_jobs=1 (sequential) with many groups: no cap warning, stays sequential."""
        captured = _spy_validate_n_jobs(monkeypatch)

        n_groups = OOM_GROUP_THRESHOLD + 5
        data = _make_panel(n_groups)
        wf = workflow().add_formula("y ~ trend").add_model(linear_reg())

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            nested_fit = wf.fit_nested(data, group_col="group_id", n_jobs=1)

        assert captured["result"] == 1
        oom = [x for x in w if issubclass(x.category, UserWarning) and "OOM" in str(x.message)]
        assert len(oom) == 0
        assert len(nested_fit.group_fits) == n_groups


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
