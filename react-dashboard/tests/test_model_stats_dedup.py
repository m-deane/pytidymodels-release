"""Tests for quick win #8 — eliminating the model_stats / stats duplication.

The executor (``services/workflow_executor.py``) builds a result dict that
historically emitted BOTH ``stats`` and ``model_stats``. In several code paths
``model_stats`` is created by aliasing ``model_stats = stats`` so the two lists
are literally the SAME object; the saved JSON then carried a byte-identical
duplicate that was re-parsed on every results request.

The fix is a SERIALIZATION-only optimization:

* ``WorkflowExecutor.save_results`` detects the aliased case with an IDENTITY
  check (``results["model_stats"] is results["stats"]``) and writes
  ``model_stats: null`` to disk for that case only. It shallow-copies the dict so
  the caller's IN-MEMORY result (consumed by ``_execute_workflow``) still holds
  the real list — the dedup never leaks ``None`` to in-memory consumers.
* In ``api/routes/results.py`` (and ``api/routes/story.py``) the loaders
  re-inflate the alias as early as possible, so every downstream endpoint and all
  existing normalization logic see ``model_stats`` exactly as before.

Divergent cases (CV merge / tuned path reassign both to fresh, non-identical
lists) are never deduped.

These tests exercise the REAL ``save_results`` write path and the REAL
``_load_results`` read path, plus the critical invariant that the in-memory dict
handed to ``save_results`` is not mutated.
"""

import json
import sys
from pathlib import Path

import pytest

backend_dir = Path(__file__).parent.parent / "backend"
sys.path.insert(0, str(backend_dir))

import api.routes.results as results_mod  # noqa: E402
from api.routes.results import _load_results  # noqa: E402
from config import settings  # noqa: E402
from services.workflow_executor import WorkflowExecutor  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _SaveStub:
    """Minimal stand-in: ``save_results`` only reads ``self.results_dir``."""

    def __init__(self, results_dir: Path):
        self.results_dir = results_dir


def _save(results_dir: Path, results: dict, job_id: str) -> Path:
    """Invoke the REAL save_results against a lightweight stub self."""
    return WorkflowExecutor.save_results(_SaveStub(results_dir), results, job_id)


def _read_raw(path: Path) -> dict:
    with open(path, "r") as f:
        return json.load(f)


def _sample_stats():
    return [
        {
            "model_id": "wfA ~ x | linear_reg",
            "wflow_id": "wfA ~ x",
            "model": "linear_reg",
            "metric": "rmse",
            "value": 1.23,
            "split": "test",
        },
        {
            "model_id": "wfA ~ x | linear_reg",
            "wflow_id": "wfA ~ x",
            "model": "linear_reg",
            "metric": "rsq",
            "value": 0.91,
            "split": "test",
        },
    ]


@pytest.fixture
def isolated_results_dir(tmp_path, monkeypatch):
    results_dir = tmp_path / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "RESULTS_DIR", results_dir)
    results_mod._results_cache.clear()
    yield results_dir
    results_mod._results_cache.clear()


def _write_result(job_id: str, payload: dict) -> None:
    with open(settings.RESULTS_DIR / f"{job_id}.json", "w") as f:
        json.dump(payload, f)


# ---------------------------------------------------------------------------
# Case 1: identical (aliased) -> deduped on disk, in-memory dict untouched
# ---------------------------------------------------------------------------


def test_save_results_dedups_aliased_model_stats_on_disk(isolated_results_dir):
    """When model_stats IS stats, the saved JSON carries model_stats: null."""
    stats = _sample_stats()
    result = {
        "status": "completed",
        "stats": stats,
        "model_stats": stats,  # the exact aliasing the executor does
    }

    path = _save(isolated_results_dir, result, "dedup_identical")

    raw = _read_raw(path)
    assert raw["model_stats"] is None, "aliased model_stats must be nulled on disk"
    assert raw["stats"] == stats, "stats is written in full exactly once"


def test_save_results_does_not_mutate_in_memory_dict(isolated_results_dir):
    """REGRESSION: the in-memory dict passed to save_results keeps the real list.

    ``_execute_workflow`` reads ``results["model_stats"]`` from the SAME dict it
    hands to save_results and iterates it; if the dedup mutated that dict to None
    the count loop would crash. The dedup must be serialization-only (shallow
    copy), so the caller's dict is unchanged.
    """
    stats = _sample_stats()
    result = {
        "status": "completed",
        "stats": stats,
        "model_stats": stats,
    }

    _save(isolated_results_dir, result, "dedup_no_mutate")

    assert result["model_stats"] is stats, "caller dict must be untouched (still the list)"
    # And it is still iterable / countable exactly as _execute_workflow expects.
    assert len(result["model_stats"]) == 2


def test_save_results_round_trip_restores_alias(isolated_results_dir):
    """save (deduped) -> _load_results re-inflates model_stats to equal stats."""
    stats = _sample_stats()
    result = {
        "status": "completed",
        "stats": stats,
        "model_stats": stats,
        "metadata": {"tuning_method": "none"},
    }

    _save(isolated_results_dir, result, "dedup_round_trip")
    results_mod._results_cache.clear()

    loaded = _load_results("dedup_round_trip")

    assert loaded["model_stats"] is not None
    assert loaded["model_stats"] == stats
    assert loaded["stats"] == stats


# ---------------------------------------------------------------------------
# Case 2: divergent -> never deduped, on disk or on load
# ---------------------------------------------------------------------------


def _divergent_model_stats(stats):
    """Simulate the CV-merge path: a distinct list with extra cv rows."""
    cv_rows = [
        {
            "model_id": "wfA ~ x | linear_reg",
            "wflow_id": "wfA ~ x",
            "model": "linear_reg",
            "metric": "rmse",
            "value": 1.30,
            "split": "cv",
        }
    ]
    return list(stats) + cv_rows


def test_save_results_preserves_divergent_model_stats_on_disk(isolated_results_dir):
    """A model_stats that is a DIFFERENT object is written verbatim (not nulled)."""
    stats = _sample_stats()
    model_stats = _divergent_model_stats(stats)
    result = {
        "status": "completed",
        "stats": stats,
        "model_stats": model_stats,
    }

    path = _save(isolated_results_dir, result, "dedup_divergent")

    raw = _read_raw(path)
    assert raw["model_stats"] == model_stats
    assert raw["model_stats"] != raw["stats"]


def test_load_results_leaves_divergent_model_stats_unchanged(isolated_results_dir):
    """A real model_stats list on disk is not overwritten by the reconstruction."""
    stats = _sample_stats()
    model_stats = _divergent_model_stats(stats)

    _write_result(
        "dedup_divergent_load",
        {
            "status": "completed",
            "stats": stats,
            "model_stats": model_stats,
            "metadata": {"tuning_method": "none"},
        },
    )

    loaded = _load_results("dedup_divergent_load")

    # model_stats preserved verbatim (the reconstruction guard no-ops because the
    # value is not None). The existing CV backfill may extend stats, but it must
    # NOT mutate model_stats away from what was saved.
    assert loaded["model_stats"] == model_stats


def test_reconstruction_noop_when_model_stats_present(isolated_results_dir):
    """If model_stats is already populated, the alias guard does nothing."""
    stats = _sample_stats()
    other = [dict(s) for s in stats]  # equal value, different identity

    _write_result(
        "dedup_present",
        {
            "status": "completed",
            "stats": stats,
            "model_stats": other,
            "metadata": {"tuning_method": "none"},
        },
    )

    loaded = _load_results("dedup_present")
    assert loaded["model_stats"] == other
