"""Round-2 regressions.

B1: the UI always sends threshold (default 0.5) next to top_n; the executor must
not forward both to StepFilterRocAuc (which raises on more than one selector).
B2: the cv dict shape the frontend now sends for the advanced split types reaches
_create_cv_splits and builds the matching py_rsample object with those params.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from py_rsample.purged_cv import PurgedCV  # noqa: E402
from py_rsample.sliding import SlidingResamples  # noqa: E402

from services.workflow_executor import WorkflowExecutor  # noqa: E402


def _executor(tmp_path, cv=None):
    rng = np.random.default_rng(0)
    n = 120
    df = pd.DataFrame(
        {
            "x1": rng.normal(0, 1, n),
            "x2": rng.normal(0, 1, n),
            "y": rng.normal(0, 1, n).cumsum() + 50,
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
        }
    )
    path = tmp_path / "d.csv"
    df.to_csv(path, index=False)
    cfg = {
        "column_roles": {"target": "y", "date": "date"},
        "execution": {"strict_recipe_steps": True},
    }
    if cv is not None:
        cfg["cv"] = cv
    return WorkflowExecutor(data_path=str(path), config=cfg, results_dir=tmp_path)


@pytest.mark.parametrize(
    "params,expected",
    [
        ({"threshold": 0.5, "top_n": 2}, {"top_n": 2, "threshold": None}),
        ({"threshold": "", "top_n": 2}, {"top_n": 2, "threshold": None}),
        ({"threshold": 0.5, "top_p": 0.5}, {"top_p": 0.5, "threshold": None}),
        ({"threshold": 0.7}, {"threshold": 0.7, "top_n": None}),
        ({"threshold": 0.5}, {"threshold": 0.5, "top_n": None}),
    ],
    ids=["ui_default_plus_top_n", "cleared_threshold_top_n", "top_p", "threshold_only", "default_only"],
)
def test_roc_auc_selectors_are_exclusive(tmp_path, params, expected):
    ex = _executor(tmp_path)
    cfg = {"name": "r", "steps": [{"type": "step_filter_roc_auc", "params": params, "columns": {}}]}
    step = ex._create_recipe(cfg).steps[0]
    for attr, val in expected.items():
        assert getattr(step, attr) == val, attr


def test_purged_cv_request_shape_reaches_create_cv_splits(tmp_path):
    # Exactly the keys the frontend serializer emits for purged_cv.
    cv = {"type": "purged_cv", "enabled": True, "include_cv_metrics": False,
          "v": 4, "purge": 3, "embargo": 2, "drop_na_target": True}
    splits = _executor(tmp_path, cv)._create_cv_splits()
    assert isinstance(splits, PurgedCV)
    assert len(list(splits)) == 4


def test_sliding_period_request_shape_reaches_create_cv_splits(tmp_path):
    cv = {"type": "sliding_period", "enabled": True, "include_cv_metrics": False,
          "period": "month", "every": 1, "lookback": 1, "assess_start": 1,
          "assess_stop": 1, "step": 1, "skip": 0, "complete": True, "drop_na_target": True}
    splits = _executor(tmp_path, cv)._create_cv_splits()
    assert isinstance(splits, SlidingResamples)
    assert len(list(splits)) > 0


def test_per_group_routes_advanced_types(tmp_path):
    # Advanced CV types used to raise per group; they now split each group's
    # own rows (full coverage per type lives in test_per_group_advanced_cv.py).
    ex = _executor(tmp_path, {"type": "purged_cv"})
    df = ex.data.copy()
    df["g"] = "a"
    splits = ex._create_per_group_cv_splits(df, "g")
    assert splits is not None
