"""Nested/global fits with a group column and the five advanced CV types.

purged_cv, combinatorial_purged_cv, walk_forward_cv, sliding_index and
sliding_period used to raise "Unknown per-group CV type" the moment a group
column was set with fit_mode nested/global. Each now builds one split set per
group (nested) or falls back to the whole-dataset split (global, whose
evaluator needs full-panel positional indices).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from services.workflow_executor import WorkflowExecutor  # noqa: E402

N_PER_GROUP = 60
GROUPS = ["north", "south", "east"]

CV_CONFIGS = {
    "purged_cv": {"type": "purged_cv", "v": 3, "purge": 1, "embargo": 1},
    "combinatorial_purged_cv": {
        "type": "combinatorial_purged_cv",
        "n_groups": 5,
        "k_test": 2,
        "horizon": 1,
        "embargo": 1,
    },
    "walk_forward_cv": {
        "type": "walk_forward_cv",
        "rebalance": "monthly",
        "embargo": 0,
        "retrain_every": 1,
        "min_train": 3,
    },
    "sliding_index": {
        "type": "sliding_index",
        "lookback": 20,
        "assess_start": 1,
        "assess_stop": 5,
        "step": 5,
    },
    "sliding_period": {
        "type": "sliding_period",
        "period": "month",
        "lookback": 0,
        "assess_start": 1,
        "assess_stop": 1,
    },
}


def _staggered_frame() -> pd.DataFrame:
    """Staggered-groups shape (date, region, sales, price), enough rows per group."""
    rng = np.random.default_rng(3)
    frames = []
    for i, region in enumerate(GROUPS):
        start = pd.Timestamp("2020-01-01") + pd.DateOffset(months=i * 2)
        dates = pd.date_range(start, periods=N_PER_GROUP, freq="D")
        price = rng.uniform(1, 5, N_PER_GROUP)
        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "region": region,
                    "sales": 10 + 2 * price + rng.normal(0, 0.3, N_PER_GROUP),
                    "price": price,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _executor(tmp_path, cv_cfg, fit_mode="nested"):
    path = tmp_path / "data.csv"
    _staggered_frame().to_csv(path, index=False)
    config = {
        "column_roles": {
            "target": "sales",
            "date": "date",
            "group": "region",
            "predictors": ["price"],
        },
        "recipes": [{"name": "formula", "formula": "sales ~ price", "steps": []}],
        "models": [{"name": "lr", "model_type": "linear_reg", "engine": "sklearn", "params": {}}],
        "workflow_set": {"mode": "cross", "fit_mode": fit_mode, "per_group_prep": False},
        "tuning": {"method": "fit_resamples"},
        "cv": dict(cv_cfg, include_cv_metrics=True),
        "metrics": {"primary": "rmse", "all": ["rmse", "mae"]},
        "execution": {"n_jobs": 1, "generate_shap": False},
    }
    return WorkflowExecutor(data_path=str(path), config=config, results_dir=tmp_path)


@pytest.mark.parametrize("cv_type", list(CV_CONFIGS))
def test_per_group_splits_built_for_each_group(tmp_path, cv_type):
    ex = _executor(tmp_path, CV_CONFIGS[cv_type])
    per_group = ex._create_per_group_cv_splits(ex.data, "region")
    assert set(per_group) == set(GROUPS)
    for group, cv in per_group.items():
        assert len(cv) >= 1, f"{cv_type}: no splits for {group}"
        for split in cv:
            rows = pd.concat([split.training(), split.testing()])
            # every row of every split belongs to this group only
            assert set(rows["region"]) == {group}


def test_per_group_sliding_index_honours_params(tmp_path):
    ex = _executor(tmp_path, CV_CONFIGS["sliding_index"])
    per_group = ex._create_per_group_cv_splits(ex.data, "region")
    for cv in per_group.values():
        for split in cv:
            assert len(split.training()) == 21  # lookback=20 + the anchor row
            assert 1 <= len(split.testing()) <= 5


def test_per_group_purged_cv_honours_drop_na_target(tmp_path):
    ex = _executor(tmp_path, dict(CV_CONFIGS["purged_cv"], drop_na_target=False))
    ex.data.loc[ex.data.index[:3], "sales"] = np.nan
    per_group = ex._create_per_group_cv_splits(ex.data, "region")
    total = sum(len(s.training()) + len(s.testing()) for s in per_group["north"])
    # NaN-target rows kept: nothing is dropped from the group's frame
    kept = ex.data[ex.data["region"] == "north"]
    assert any(
        s.training()["sales"].isna().any() or s.testing()["sales"].isna().any()
        for s in per_group["north"]
    ), total
    assert len(kept) == N_PER_GROUP


@pytest.mark.parametrize("cv_type", list(CV_CONFIGS))
def test_nested_fit_with_advanced_cv_produces_cv_metrics(tmp_path, cv_type):
    ex = _executor(tmp_path, CV_CONFIGS[cv_type], fit_mode="nested")
    results = ex.execute()
    assert results.get("status") == "completed", results.get("workflow_errors")
    cv_rows = [r for r in (results.get("stats") or []) if str(r.get("split", "")).lower() == "cv"]
    assert cv_rows, f"{cv_type}: expected split=='cv' rows in nested mode"


@pytest.mark.parametrize("cv_type", list(CV_CONFIGS))
def test_global_fit_with_advanced_cv_runs(tmp_path, cv_type):
    ex = _executor(tmp_path, CV_CONFIGS[cv_type], fit_mode="global")
    results = ex.execute()
    assert results.get("status") == "completed", results.get("workflow_errors")
    cv_rows = [r for r in (results.get("stats") or []) if str(r.get("split", "")).lower() == "cv"]
    assert cv_rows, f"{cv_type}: expected split=='cv' rows in global mode"
