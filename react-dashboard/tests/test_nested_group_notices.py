"""Nested runs name every group they leave out, once, even when runs overlap.

The executor used to capture fit_nested's skip warnings with
``warnings.catch_warnings(record=True)`` inside a server thread. That state is
process-global, so runs started together swapped or lost each other's
warnings, each workflow re-emitted the same warning (stored twice for two
models), and a group with no training rows was never named at all. The
notices now come back as data on each nested fit.
"""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "react-dashboard" / "backend"))

from services.executor.tune_dispatch import _record_nested_notices  # noqa: E402
from services.workflow_executor import WorkflowExecutor  # noqa: E402

LINEAR = {"name": "Linear", "model_type": "linear_reg", "engine": "sklearn", "params": {}}
TREE = {
    "name": "Tree",
    "model_type": "decision_tree",
    "engine": "sklearn",
    "params": {"tree_depth": 3},
}


def _panel(path: Path) -> Path:
    """BIG_A and BIG_B span 2020; SMALL has 15 early rows; LATE starts after the cut."""
    rng = np.random.default_rng(7)
    frames = []
    spans = {
        "BIG_A": pd.date_range("2020-01-01", periods=100, freq="D"),
        "BIG_B": pd.date_range("2020-01-01", periods=100, freq="D"),
        "SMALL": pd.date_range("2020-01-01", periods=15, freq="D"),
        "LATE": pd.date_range("2020-03-25", periods=8, freq="D"),
    }
    for group, dates in spans.items():
        x = rng.normal(0, 1, len(dates))
        frames.append(
            pd.DataFrame(
                {"date": dates, "series": group, "x": x, "y": 2.0 * x + rng.normal(0, 0.1, len(x))}
            )
        )
    data = pd.concat(frames, ignore_index=True).sort_values("date", kind="stable")
    data.to_csv(path, index=False)
    return path


def _config() -> dict:
    return {
        "column_roles": {"target": "y", "date": "date", "group": "series", "predictors": ["x"]},
        "split_config": {"type": "initial_time_split", "prop": 0.8},
        "recipes": [
            {
                "name": "base",
                "formula": "y ~ x",
                "steps": [{"type": "step_normalize", "params": {}}],
            }
        ],
        "models": [LINEAR, TREE],
        "workflow_set": {
            "mode": "cross",
            "fit_mode": "nested",
            "per_group_prep": True,
            "min_group_size": 30,
        },
        "tuning": {"method": "none"},
        "cv": {"type": "vfold_cv", "v": 2, "enabled": False},
        "metrics": {"primary": "rmse", "all": ["rmse"]},
        "execution": {"n_jobs": 1, "generate_shap": False, "random_seed": 1},
    }


def _run(path: Path) -> list:
    executor = WorkflowExecutor(data_path=str(path), config=_config(), results_dir=path.parent)
    result = executor.execute()
    return result["workflow_errors"]


def _naming(errors: list, group: str) -> list:
    return [e for e in errors if f"Group '{group}'" in e["error"]]


@pytest.fixture(scope="module")
def data_path(tmp_path_factory) -> Path:
    return _panel(tmp_path_factory.mktemp("notices") / "panel.csv")


def test_each_left_out_group_is_named_once(data_path):
    errors = _run(data_path)
    small = _naming(errors, "SMALL")
    assert len(small) == 1, errors
    assert small[0]["kind"] == "warning" and "Skipping this group" in small[0]["error"]
    late = _naming(errors, "LATE")
    assert len(late) == 1, errors
    assert late[0]["kind"] == "warning"
    assert "no rows in the training data" in late[0]["error"]
    assert not _naming(errors, "BIG_A") and not _naming(errors, "BIG_B")


def test_runs_started_together_each_keep_their_notices(data_path):
    with ThreadPoolExecutor(max_workers=3) as pool:
        runs = list(pool.map(lambda _: _run(data_path), range(3)))
    for errors in runs:
        assert len(_naming(errors, "SMALL")) == 1, errors
        assert len(_naming(errors, "LATE")) == 1, errors


class _Fit:
    def __init__(self, notices):
        self.notices = notices


def test_a_notice_is_added_once_across_workflows_and_passes():
    skip = {"kind": "skipped_undersized", "group": "S", "message": "Group 'S' ... Skipping"}
    fail = {"kind": "group_failure", "group": "F", "message": "Group 'F' failed"}
    results = [
        {"wflow_id": "a", "nested_fit": _Fit([skip, fail])},
        {"wflow_id": "b", "nested_fit": _Fit([skip, fail])},
        {"wflow_id": "c", "nested_fit": None},
    ]
    errors: list = []
    _record_nested_notices(errors, results)
    _record_nested_notices(errors, results)  # the tuned refit pass
    assert errors == [
        {"wflow_id": "_nested", "error": skip["message"], "kind": "warning"},
        {"wflow_id": "a", "error": fail["message"], "kind": "warning"},
        {"wflow_id": "b", "error": fail["message"], "kind": "warning"},
    ]
